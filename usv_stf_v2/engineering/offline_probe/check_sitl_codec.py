"""Offline ABI and serializer check for two staged Rover 4.4.0 source files.

No firmware, middleware or network services are run. The exact source hashes are
checked before compiling the original parser with plain vector storage.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

EXPECTED = {
    "SIM_JSON.h": "c4684ae81b7f5a76bc3b9b03e771e48f4b3ba4e9e612835010391a558eb773aa",
    "SIM_JSON.cpp": "e077d084992d068f2e8fde9c96cbf6f5b8617dc2e9c4d7667e1e5066ebfc0b73",
}

PREAMBLE = """
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
struct Vector3f {float x,y,z;};
struct Vector3d {double x,y,z;};
struct Quaternion {float q1,q2,q3,q4;};
struct JSON {
uint32_t parse_sensors(const char *json);
"""

DRIVER = r"""
int main() {
    static_assert(sizeof(JSON::servo_packet) == 40);
    static_assert(offsetof(JSON::servo_packet, pwm) == 8);
    std::string line;
    while (std::getline(std::cin, line)) {
        JSON f{};
        auto mask = f.parse_sensors(line.c_str());
        printf("mask=0x%02x t=%.4f gyro_z=%.3f a_z=%.3f pos_y=%.3f yaw=%.3f vel_y=%.3f\n",
               mask, f.state.timestamp_s, f.state.imu.gyro.z, f.state.imu.accel_body.z,
               f.state.position.y, f.state.attitude.z, f.state.velocity.y);
    }
}
"""


def source_text(folder: Path, filename: str) -> str:
    blob = (folder / filename).read_bytes()
    if hashlib.sha256(blob).hexdigest() != EXPECTED[filename]:
        raise ValueError(f"Unexpected Rover 4.4.0 input file {filename}")
    return blob.decode()


def harness(folder: Path) -> str:
    header = source_text(folder, "SIM_JSON.h")
    source = source_text(folder, "SIM_JSON.cpp")
    packet = header[
        header.index("    struct servo_packet") : header.index(
            "    // default connection_info_.ip_address"
        )
    ]
    table = header[
        header.index("    enum data_type") : header.index(
            "    uint32_t last_received_bitmask;"
        )
    ]
    parser = source[
        source.index("uint32_t JSON::parse_sensors") : source.index(
            "/*\n    Receive new sensor data from simulator"
        )
    ]
    return PREAMBLE + packet + table + "};\n" + parser + DRIVER


def main() -> None:
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("Expected a folder containing SIM_JSON.h and SIM_JSON.cpp")
    interfaces = [
        s.split(":")[0].strip()
        for s in Path("/proc/net/dev").read_text().splitlines()[2:]
    ]
    if interfaces != ["lo"]:
        raise SystemExit("Use unshare -Urn with an isolated network namespace")
    message = {
        "timestamp": 0.002,
        "imu": {"gyro": [0, 0, 0.25], "accel_body": [0, 0, -9.81]},
        "position": [0, 1.2, 0],
        "attitude": [0, 0, 1.57],
        "velocity": [0, 0.5, 0],
    }
    code = harness(Path(sys.argv[1]))
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as td:
        exe = str(Path(td) / "parser")
        subprocess.run(
            [
                "/usr/bin/g++",
                "-O2",
                "-Wall",
                "-Wextra",
                "-std=c++17",
                "-x",
                "c++",
                "-",
                "-o",
                exe,
            ],
            env={**os.environ, "TMPDIR": td, "HOME": td},
            input=code,
            text=True,
            check=True,
            timeout=20,
        )
        compact = json.dumps(message, separators=(",", ":"), allow_nan=False)
        spaced = json.dumps(message, allow_nan=False)
        result = subprocess.check_output(
            [exe], input=compact + "\n" + spaced + "\n", text=True, timeout=5
        )
        lines = result.splitlines()
        assert (
            lines[0]
            == "mask=0x5f t=0.0020 gyro_z=0.250 a_z=-9.810 pos_y=1.200 yaw=1.570 vel_y=0.500"
        )
        assert "Failed to parse Vector3f for imu/gyro" in lines[1]
        assert lines[2].startswith("mask=0x03 ")
        print("40-byte packet and PWM byte offset 8 verified")
        print("Compact fixture followed by default spaced fixture")
        print(result, end="")


if __name__ == "__main__":
    main()
