#!/usr/bin/env python3
"""
QGroundControl 多船 MAVLink UDP 汇聚转发器。
可将多艘实船分别发往本地不同端口 (如 14560 / 14561 / 14562 / 14563) 的 MAVLink UDP 流量，
汇聚转发给本机 QGroundControl 默认监听端口 127.0.0.1:14550（并支持反向回传 QGC 指令）。

用法:
  ./.venv/bin/python tools/qgc_mavlink_mux.py --ports 14560 14561 14562 14563 --qgc 127.0.0.1:14550
"""
import argparse
import select
import socket
from typing import Dict, Tuple


def main() -> None:
    parser = argparse.ArgumentParser(description="多船 MAVLink UDP 汇聚转发至 QGroundControl")
    parser.add_argument("--ports", nargs="+", type=int, default=[14560, 14561, 14562, 14563])
    parser.add_argument("--qgc", default="127.0.0.1:14550")
    args = parser.parse_args()

    qgc_host, qgc_port_s = args.qgc.split(":")
    qgc_addr = (qgc_host, int(qgc_port_s))

    qgc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    qgc_sock.bind(("0.0.0.0", 0))

    boat_socks: Dict[socket.socket, int] = {}
    last_peer: Dict[int, Tuple[str, int]] = {}
    for p in args.ports:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", p))
        boat_socks[s] = p

    print(f"QGC MAVLink 汇聚器已启动: 监听端口 {args.ports} -> 转发至 QGC {qgc_addr[0]}:{qgc_addr[1]}")
    all_socks = [qgc_sock] + list(boat_socks.keys())
    try:
        while True:
            readable, _, _ = select.select(all_socks, [], [], 0.5)
            for s in readable:
                data, addr = s.recvfrom(65535)
                if s is qgc_sock:
                    # 将 QGC 下发包广播给已知各船回传端口
                    for bs, port in boat_socks.items():
                        peer = last_peer.get(port)
                        if peer:
                            try:
                                bs.sendto(data, peer)
                            except OSError:
                                pass
                else:
                    port = boat_socks[s]
                    last_peer[port] = addr
                    try:
                        qgc_sock.sendto(data, qgc_addr)
                    except OSError:
                        pass
    except KeyboardInterrupt:
        print("\nQGC MAVLink 汇聚器已停止")
    finally:
        for s in all_socks:
            s.close()


if __name__ == "__main__":
    main()
