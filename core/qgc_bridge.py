"""
内置无冲突 QGroundControl 选船桥接器:
  - 监听 4 艘船 MAVROS 发往本机的 UDP 端口 (14560=usv0, 14561=usv1, 14562=usv2, 14563=usv3)
  - 保持四船 SYSID_THISMAV=1 与 MAVROS 零风险不冲突，在上位机一键切换将哪一艘船的
    MAVLink 双向透传给本机 QGroundControl 默认端口 (127.0.0.1:14550)
"""
import select
import socket
import threading
import time
from typing import Any, Dict, Optional, Tuple


class QgcBridge:
    PORT_MAP = {
        "usv0": 14560,
        "usv1": 14561,
        "usv2": 14562,
        "usv3": 14563,
    }

    def __init__(self, qgc_host: str = "127.0.0.1", qgc_port: int = 14550):
        self.qgc_addr = (qgc_host, int(qgc_port))
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.active_boat: str = "none"  # none | usv0 | usv1 | usv2 | usv3
        self._last_rx: Dict[str, float] = {}
        self._rx_count: Dict[str, int] = {k: 0 for k in self.PORT_MAP}
        self._peers: Dict[str, Tuple[str, int]] = {}
        self._socks: Dict[str, socket.socket] = {}
        self._qgc_sock: Optional[socket.socket] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        try:
            self._qgc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._qgc_sock.bind(("127.0.0.1", 0))
            self._qgc_sock.setblocking(False)
            for bid, port in self.PORT_MAP.items():
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self._socks[bid] = s
                s.bind(("0.0.0.0", port))
                s.setblocking(False)
        except OSError:
            self.stop()
            return
        self._thread = threading.Thread(target=self._loop, name="QgcBridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=1.5)
        for s in list(self._socks.values()):
            try:
                s.close()
            except OSError:
                pass
        self._socks.clear()
        if self._qgc_sock:
            try:
                self._qgc_sock.close()
            except OSError:
                pass
            self._qgc_sock = None

    def set_active_boat(self, boat_id: str) -> Dict[str, Any]:
        bid = str(boat_id or "none").strip()
        if bid not in ("none", "usv0", "usv1", "usv2", "usv3"):
            bid = "none"
        with self._lock:
            self.active_boat = bid
        return self.status()

    def status(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            links = {}
            for bid, port in self.PORT_MAP.items():
                age = now - self._last_rx.get(bid, 0.0)
                links[bid] = {
                    "port": port,
                    "receiving": age < 4.0 and self._rx_count.get(bid, 0) > 0,
                    "packets": self._rx_count.get(bid, 0),
                }
            return {
                "available": bool(self._qgc_sock),
                "active_boat": self.active_boat,
                "qgc_target": f"{self.qgc_addr[0]}:{self.qgc_addr[1]}",
                "links": links,
            }

    def _loop(self) -> None:
        sock_to_bid = {s: bid for bid, s in self._socks.items()}
        while not self._stop_evt.is_set():
            all_s = list(self._socks.values())
            if self._qgc_sock:
                all_s.append(self._qgc_sock)
            if not all_s:
                time.sleep(0.2)
                continue
            try:
                readable, _, _ = select.select(all_s, [], [], 0.25)
            except (OSError, ValueError):
                continue
            now = time.time()
            for s in readable:
                try:
                    data, addr = s.recvfrom(65535)
                except OSError:
                    continue
                if s is self._qgc_sock:
                    with self._lock:
                        cur = self.active_boat
                        peer = self._peers.get(cur)
                        bsock = self._socks.get(cur)
                    if bsock and peer and 0 <= now - self._last_rx.get(cur, 0) < 4:
                        try:
                            bsock.sendto(data, peer)
                        except OSError:
                            pass
                else:
                    bid = sock_to_bid.get(s)
                    if not bid:
                        continue
                    with self._lock:
                        self._peers[bid] = addr
                        self._last_rx[bid] = now
                        self._rx_count[bid] = self._rx_count.get(bid, 0) + 1
                        forward = (self.active_boat == bid)
                    if forward and self._qgc_sock:
                        try:
                            self._qgc_sock.sendto(data, self.qgc_addr)
                        except OSError:
                            pass
