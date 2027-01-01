"""Offline load test, independent of field code. Requires the run.sh sandbox."""

from __future__ import annotations

import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
CAMERAS = ("observer", "chase", "global")


def box(dim: str, color: str, collide: bool = True) -> str:
    geometry = f"<geometry><box><size>{dim}</size></box></geometry>"
    collision = f'<collision name="contact">{geometry}</collision>' if collide else ""
    return (
        collision
        + f'<visual name="object">{geometry}<material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material></visual>'
    )


def camera(name: str, pose: str) -> str:
    return f"""<sensor name="{name}" type="camera"><pose>{pose}</pose>
    <always_on>true</always_on><update_rate>25</update_rate><camera>
    <horizontal_fov>1.34</horizontal_fov><image><width>1280</width><height>720</height><format>R8G8B8</format></image>
    <clip><near>.1</near><far>80</far></clip></camera>
    <plugin name="camera_ros" filename="libgazebo_ros_camera.so"><cameraName>{name}</cameraName>
    <imageTopicName>image_raw</imageTopicName><cameraInfoTopicName>camera_info</cameraInfoTopicName>
    <frameName>{name}_optical</frameName></plugin></sensor>"""


def lane_y(i: int, n: int) -> float:
    return (i - (n - 1) / 2) * 1.25


def world(n: int, case: str) -> str:
    """Create the tank from primitives with no online Gazebo models."""
    s = f"""<sdf version="1.6"><world name="tank"><gravity>0 0 -9.81</gravity>
    <physics type="ode"><max_step_size>0.002</max_step_size><real_time_update_rate>{500 if case == "cam" else 0}</real_time_update_rate></physics>
    <scene><ambient>.7 .7 .7 1</ambient><background>.5 .7 .98 1</background><shadows>false</shadows></scene>
    <light type="directional" name="sun"><pose>0 0 10 0 0 0</pose><diffuse>.7 .7 .7 1</diffuse><direction>0.2 -0.1 -1</direction></light>
    <plugin name="tank" filename="libOfflineTank.so"><count>{n}</count></plugin>"""
    traffic = case in ("passing", "collision", "cam")
    for i in range(n):
        opposing = traffic and i == n - 1
        lane = lane_y(i - 1 if opposing and case == "collision" else i, n)
        x0 = 6.0 if opposing else 0.0
        yaw0 = math.pi + 0.15 if opposing else 0.15
        color = "1 .15 .05" if opposing else (".95 .75 .14" if i == 0 else ".8 .88 .92")
        chase = (
            camera("chase", "-2.6 0 1.6 0 .40 0")
            if i == (n - 1) // 2 and case == "cam"
            else ""
        )
        s += f"""<model name="h{i}"><pose>{x0} {lane} 0 0 0 {yaw0}</pose><link name="hull">
        <inertial><mass>8</mass><inertia><ixx>.08</ixx><iyy>.35</iyy><izz>.39</izz></inertia></inertial>
        {box(".70 .30 .16", color)}{chase}
        </link></model>"""
    banks = [
        (3, 0, -0.04, "18 10 .02", ".02 .24 .43"),
        (3, -3.8, 0, "18 .4 .4", ".25 .5 .15"),
        (3, 3.8, 0, "18 .4 .4", ".25 .5 .15"),
    ]
    if case == "wall":
        banks.append((2.5, 0, 0, ".2 7 .45", ".70 .1 .03"))
    for i, (x, y, z, dim, color) in enumerate(banks):
        s += f'<model name="env{i}"><static>true</static><pose>{x} {y} {z} 0 0 0</pose><link name="solid">{box(dim, color, i != 0)}</link></model>'
    if case == "cam":
        for name, pose in [
            ("observer", "3 0 10 0 1.570796327 0"),
            ("global", "-3 -5 5 0 .58 .68"),
        ]:
            s += f'<model name="{name}"><static>true</static><pose>{pose}</pose><link name="mount">{camera(name, "0 0 0 0 0 0")}</link></model>'
    return s + "</world></sdf>"


def control(m: dict[str, float], lane: float, direction: int) -> dict[str, float]:
    """Toy lane keeper. Only the quantized, causally delivered observation enters."""
    surge = 0.43 + 0.7 * (0.75 - m["sog_mps"])
    error = math.atan2(lane - m["north_m"], 1.5 * direction) - m["yaw_rad"]
    steer = 0.9 * math.atan2(math.sin(error), math.cos(error))
    return {
        "id": m["id"],
        "tick": m["tick"],
        "port": surge - steer,
        "starboard": surge + steer,
    }


def stop_child(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=7)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise


def run(n: int, case: str, repeat: int = 1) -> dict:
    """One isolated process. Stop at the first contact or the end of 8 s."""
    name = f"{n}-{case}-{repeat}"
    p = Path(name + ".world").resolve()
    p.write_text(world(n, case))
    trace = Path(name + ".log").resolve()
    flags = ["--lockstep", "-s", "libgazebo_ros_api_plugin.so"] if case == "cam" else []
    endpoint = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    with endpoint as sock, open(name + ".err", "w") as out:
        sock.bind(("127.0.0.1", 37421))
        sock.settimeout(0.1)
        t0 = time.monotonic()
        proc = subprocess.Popen(
            [
                "gzserver",
                "--verbose",
                "--iters",
                "5000",
                "--seed",
                "13",
                *flags,
                str(p),
            ],
            stdout=out,
            stderr=out,
            env=dict(os.environ, OFFLINE_TRACE=str(trace)),
        )
        try:
            while proc.poll() is None:
                if time.monotonic() - t0 > 75:
                    raise TimeoutError(name)
                try:
                    data, addr = sock.recvfrom(2048)
                except socket.timeout:
                    if trace.is_file() and "END " in trace.read_text():
                        # The plugin pauses at the terminal step. Disconnect
                        # ROS image consumers before interrupting gzserver.
                        if case == "cam":
                            Path("capture.done").touch()
                            wait_ready(
                                lambda: all(
                                    Path(name + ".closed").is_file() for name in CAMERAS
                                ),
                                timeout_s=8,
                            )
                        break
                    continue
                if addr[0] != "127.0.0.1":
                    raise ValueError("non-local packet")
                m = json.loads(data)
                if case == "bias" and m["id"] == 0 and m["tick"] >= 1000:
                    m["sog_mps"] += 0.35
                # Each controller gets only its own observation, target lane and direction.
                i = m["id"]
                opposing = case in ("passing", "collision", "cam") and i == n - 1
                lane = lane_y(i - 1 if opposing and case == "collision" else i, n)
                reply = control(m, lane, -1 if opposing else 1)
                sock.sendto(json.dumps(reply, allow_nan=False).encode(), addr)
        finally:
            stop_child(proc)
    if proc.returncode != 0 or not trace.is_file():
        raise RuntimeError(f"{name} failed. Inspect {name}.err")
    rows = trace.read_text().splitlines()
    if not rows or not rows[-1].startswith("END "):
        raise RuntimeError(f"incomplete trace in {name}")
    _, steps, exchanges, seconds, *positions = rows[-1].split()
    contact = next((r for r in rows if r.startswith("CONTACT ")), None)
    expected = [(t, i) for t in range(0, int(steps), 50) for i in range(n)]
    samples = [r.split() for r in rows if r.startswith("S ")]
    assert [(int(r[1]), int(r[2])) for r in samples] == expected and len(
        samples
    ) == int(exchanges)
    assert all(math.isfinite(float(x)) for r in samples for x in r[3:])
    assert len(positions) == n and all(math.isfinite(float(x)) for x in positions)
    if case == "wall":
        assert contact and "env3::solid::contact" in contact and 0 < int(steps) < 4000
    elif case == "collision":
        assert contact and 0 < int(steps) < 4000
        assert all(f"h{i}::hull::contact" in contact for i in (n - 2, n - 1))
    else:
        assert not contact and int(steps) == 4000
        if case in ("passing", "cam"):
            assert float(positions[-1]) < 1.5
            assert all(float(x) > 4.5 for x in positions[:-1])
    print(name, rows[-1], contact or "")
    return {
        "name": name,
        "steps": int(steps),
        "exchanges": int(exchanges),
        "compute_s": float(seconds),
        "wall_s": round(time.monotonic() - t0, 4),
        "final_e_m": list(map(float, positions)),
        "contact": contact,
    }


def physics() -> dict:
    results = {}
    for n in (3, 5):
        free = [run(n, "free", r) for r in range(1, 6)]
        bias = run(n, "bias")
        wall = run(n, "wall")
        passing = run(n + 1, "passing")
        collision = run(n + 1, "collision")
        ref = free[0]["final_e_m"]
        assert bias["final_e_m"][0] < ref[0] - 0.5
        assert all(abs(x - y) < 1e-5 for x, y in zip(bias["final_e_m"][1:], ref[1:]))
        latencies = sorted(
            float(line.split()[-1])
            for row in free
            for line in Path(row["name"] + ".log").read_text().splitlines()
            if line.startswith("S ")
        )

        def observed_pairs(row: dict) -> dict:
            return {
                int(cols[1]): [float(cols[7]), float(cols[8])]
                for line in Path(row["name"] + ".log").read_text().splitlines()
                if line.startswith("S ") and (cols := line.split())[2] == "0"
            }

        a, b = observed_pairs(free[0]), observed_pairs(bias)
        changed = min(k for k in a if a[k] != b[k])
        assert changed == 1000
        median_s = statistics.median(row["compute_s"] for row in free)
        results[str(n)] = {
            "free": free,
            "bias": bias,
            "wall": wall,
            "passing": passing,
            "collision": collision,
            "median_wall_s": statistics.median(row["wall_s"] for row in free),
            "first_bias_effect": {
                "step": changed,
                "baseline_port_starboard": a[changed],
                "bias_port_starboard": b[changed],
            },
            "median_compute_s": median_s,
            "median_rtf": 8.0 / median_s,
            "roundtrip_us": {
                str(k): latencies[math.ceil(k * len(latencies) / 100) - 1]
                for k in (95, 99, 100)
            },
        }
    return results


def wait_ready(test: Callable[[], bool], timeout_s: float = 12.0) -> None:
    limit = time.monotonic() + timeout_s
    while time.monotonic() < limit:
        if test():
            return
        time.sleep(0.05)
    raise TimeoutError("ROS master or camera recorder startup failed")


def camera_run() -> dict:
    def core_ready() -> bool:
        try:
            with socket.create_connection(("127.0.0.1", 31943), 0.1):
                return True
        except OSError:
            return False

    with open("roscore.log", "w") as output:
        master = subprocess.Popen(
            ["roscore", "-p", "31943"], stdout=output, stderr=output
        )
        children = []
        try:
            wait_ready(core_ready)
            for name in CAMERAS:
                children.append(
                    subprocess.Popen(
                        [sys.executable, "-B", str(HERE / "capture.py"), name]
                    )
                )
            wait_ready(lambda: all(Path(name + ".ready").exists() for name in CAMERAS))
            result = run(6, "cam")
            Path("capture.done").touch()
            for child in children:
                if child.wait(timeout=10) != 0:
                    raise RuntimeError("camera capture failed")
        finally:
            Path("capture.done").touch()
            for child in children:
                if child.poll() is None:
                    try:
                        child.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        stop_child(child)
            stop_child(master)
    stamps = {}
    for name in CAMERAS:
        data = [
            line.split() for line in Path(name + ".frames").read_text().splitlines()
        ]
        times = [int(row[1]) for row in data]
        assert times and len({row[2] for row in data}) > 1
        assert all(b > a for a, b in zip(times, times[1:]))
        stamps[name] = set(times)
        decoded = subprocess.check_output(
            [
                os.environ["OFFLINE_FFMPEG"],
                "-v",
                "error",
                "-xerror",
                "-i",
                name + ".mp4",
                "-progress",
                "pipe:1",
                "-f",
                "null",
                "-",
            ],
            text=True,
        )
        frames = [
            int(line[6:]) for line in decoded.splitlines() if line.startswith("frame=")
        ][-1]
        assert frames == len(data)
        result[name] = {
            "frames": frames,
            "n_rgb_checksums": len({row[2] for row in data}),
            "first_ns": times[0],
            "last_ns": times[-1],
            "gaps": sum(b - a != 40000000 for a, b in zip(times, times[1:])),
        }
    common = sorted(set.intersection(*stamps.values()))
    assert len(common) >= 2
    result["common"] = {
        "frames": len(common),
        "first_ns": common[0],
        "last_ns": common[-1],
        "gaps": sum(b - a != 40000000 for a, b in zip(common, common[1:])),
    }
    print(result)
    return result


if __name__ == "__main__":
    if [name for _, name in socket.if_nameindex()] != ["lo"] or not Path(
        "compile.txt"
    ).is_file():
        raise SystemExit("Use bash run.sh in a private loopback-only namespace")
    profile = sys.argv[1]
    report = {
        "mode": profile,
        "compile_s": float(Path("compile.txt").read_text()),
        "results": physics() if profile == "physics" else camera_run(),
    }
    Path("metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
