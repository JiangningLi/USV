#!/usr/bin/env python3
"""Offline Day-1 identification from field recorder CSVs. No network or commands.

Collect a stationary fix log, then a speed staircase (0.3/0.5/0.7/0.9 m/s),
turns and a commanded zero with a recorded coast to rest. Repeat the same run
as the following boat at 0.35, 0.45 and 0.55 m transverse wake offsets.

Example:
  python tools/v6_day1_identify.py --boat usv1 --static static.csv --run step.csv \
      --wake-035 w35.csv --wake-045 w45.csv --wake-055 w55.csv --output day1.json

T [s], d0 [transport delay in s, unrelated to triangle edge D0], gamma
[dimensionless] fit a first-order speed response. E [m], Delta_chi and B_beta
[deg/s] are empirical maxima. Do not infer field guarantees from sample maxima.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

STEPS = (0.3, 0.5, 0.7, 0.9)
OFFSETS = ("035", "045", "055")


def read_log(path: Path, boat: str, static: bool = False) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get(boat+"_connected", "1") != "0"
                and r.get(boat+"_e") and (static or r.get(boat+"_command_speed_mps"))]
    if len(rows) < 10:
        raise ValueError(f"{path}: need at least 10 valid {boat} observations")
    keys = ["e", "n"] if static else [
        "e", "n", "ref_e", "ref_n", "spd", "yaw", "yaw_rate_dps",
        "vx_mps", "vy_mps", "command_speed_mps", "command_yaw_rad", "command_ts",
    ]
    try:
        data = {k: np.asarray([float(r[f"{boat}_{k}"]) for r in rows]) for k in keys}
        if not static:
            clock = "wall_ts" if data["command_ts"][0] > 1e6 else "sim_time_s"
            data["t"] = np.asarray([float(r[clock]) for r in rows])
            if np.any(np.diff(data["t"]) <= 0) or np.any(np.diff(data["command_ts"]) < 0):
                raise ValueError("log must have increasing observations and ordered commands")
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path}: missing or invalid recorder fields for {boat}: {exc}") from exc
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError(f"{path}: nonfinite observation")
    return data


def fit_speed(data: dict[str, np.ndarray]) -> dict[str, float]:
    """Fit delayed zero-order-held commands to measured speed using exact exponentials."""
    t, speeds = data["t"], data["spd"]
    u, ts = data["command_speed_mps"], data["command_ts"]
    changes = np.r_[True, np.diff(u) != 0.]
    ts, u = ts[changes], u[changes]
    # Simulate a grid of T in parallel. Solve the linear gain by least squares.
    tau = np.arange(0.05, 3.01, 0.05)
    best = float("inf")
    result = {}
    for delay in np.arange(0., 2.01, 0.05):
        response = np.zeros((len(t), len(tau)))
        idx = 0
        for k in range(1, len(t)):
            start = t[k-1]
            v = response[k-1]
            while idx < len(ts) and ts[idx]+delay <= t[k]:
                switch = max(start, ts[idx]+delay)
                prev = u[idx-1] if idx else 0.
                v = prev+(v-prev)*np.exp((start-switch)/tau)
                start = switch
                idx += 1
            prev = u[idx-1] if idx else 0.
            response[k] = prev+(v-prev)*np.exp((start-t[k])/tau)
        measured = speeds[:, None]-speeds[0]*np.exp((t[0]-t[:, None])/tau)
        gain = (response*measured).sum(axis=0) / np.maximum((response**2).sum(axis=0), 1e-12)
        mse = np.mean((response*gain-measured)**2, axis=0)
        i = int(mse.argmin())
        if mse[i] < best:
            best = float(mse[i])
            result = dict(T=float(tau[i]), d0=float(delay), gamma=float(gain[i]), rmse_mps=best**0.5)
    return result


def motion_stats(data: dict[str, np.ndarray]) -> dict[str, Any]:
    """Estimate rates only across consecutive moving observations."""
    dt = np.diff(data["t"])
    speed = data["spd"]
    moving = (speed[:-1] >= 0.2) & (speed[1:] >= 0.2) & (dt <= 0.3)
    if not moving.any():
        raise ValueError("no contiguous course samples above the speed floor")
    course = np.arctan2(data["vy_mps"], data["vx_mps"])
    def peak_rate(angle: np.ndarray) -> float:
        return float(np.max(np.abs(np.degrees(np.diff(np.unwrap(angle))/dt)[moving])))
    err = np.hypot(data["e"]-data["ref_e"], data["n"]-data["ref_n"])
    return dict(E=float(err.max()), tracking_rms_m=float(np.sqrt(np.mean(err**2))),
                Delta_chi=peak_rate(course-data["command_yaw_rad"]),
                B_beta=peak_rate(course-data["yaw"]),
                body_yaw_peak_dps=float(np.max(np.abs(data["yaw_rate_dps"]))),
                speed_std_mps=float(np.std(speed[1:][moving])), samples=int(len(speed)))


def identify(boat: str, static: Path, run: Path, wakes: dict[str, Path]) -> dict[str, Any]:
    station = read_log(static, boat, static=True)
    radial = np.hypot(station["e"]-np.median(station["e"]), station["n"]-np.median(station["n"]))
    data = read_log(run, boat)
    speed, command = data["spd"], data["command_speed_mps"]
    steps = {}
    for step in STEPS:
        select = np.abs(command-step) < 0.025
        if select.sum() < 3:
            raise ValueError(f"missing {step} m/s command plateau")
        steps[str(step)] = dict(n=int(select.sum()), mean_speed_mps=float(speed[select].mean()))
    stops = []
    for i in np.flatnonzero((command[:-1] > 0.2) & (command[1:] <= 0.02)):
        for j in range(i+1, len(speed)):
            if command[j] > 0.02:
                break
            if speed[j] < 0.06:
                distances = np.hypot(data["e"][i:j+1]-data["e"][i], data["n"][i:j+1]-data["n"][i])
                stops.append(dict(speed_mps=float(speed[i]), distance_m=float(distances.max()),
                                  duration_s=float(data["t"][j]-data["t"][i])))
                break
    if not stops:
        raise ValueError("record the zero command through measured stop (<0.06 m/s)")
    wake = {str(int(k)/100): motion_stats(read_log(wakes[k], boat)) for k in OFFSETS}
    stats = motion_stats(data)
    fit = fit_speed(data)
    return dict(boat=boat, units=dict(T="s", d0="s", gamma="1", E="m", Delta_chi="deg/s", B_beta="deg/s"),
                static_gnss=dict(n=len(radial), radial_p95_m=float(np.percentile(radial, 95)),
                                 radial_peak_m=float(radial.max())),
                steps=steps, braking=stops, wake_by_offset_m=wake, single_hull=stats, **fit,
                **{k: max(x[k] for x in [stats, *wake.values()]) for k in ("E", "Delta_chi", "B_beta")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--boat", choices=[f"usv{i}" for i in range(4)], required=True)
    parser.add_argument("--static", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    for offset in OFFSETS:
        parser.add_argument("--wake-"+offset, required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = identify(args.boat, args.static, args.run, {k: getattr(args, "wake_"+k) for k in OFFSETS})
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    raw = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(raw+"\n", encoding="utf-8")
    else:
        print(raw)


if __name__ == "__main__":
    main()
