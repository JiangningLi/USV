#!/usr/bin/env python3
"""Single-Hull Speed & Autopilot Lag Calibration Utility for 4-USV Real Field Trials.

Reads any `records/*.csv` recorded during single-boat reciprocal straight-line / step-speed
commissioning runs and fits per-hull:
  - steady speed gain (actual / ref speed),
  - effective first-order lag tau_s and discrete transport delay d_ticks,
  - held-out velocity residual RMSE (GO gate: <= 0.05 m/s per hull).

Usage:
  ./.venv/bin/python tools/calibrate_single_hull.py records/<run>.csv --boat usv0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def calibrate_hull_from_csv(csv_path: Path, boat_id: str) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 20:
        raise ValueError(f"Too few rows ({len(rows)}) in {csv_path}")

    ts, pe, pn, re, rn = [], [], [], [], []
    for r in rows:
        if r.get("state") != "RUNNING":
            continue
        if not (r.get(f"{boat_id}_e") and r.get(f"{boat_id}_ref_e")):
            continue
        ts.append(float(r["sim_time_s"]))
        pe.append(float(r[f"{boat_id}_e"]))
        pn.append(float(r[f"{boat_id}_n"]))
        re.append(float(r[f"{boat_id}_ref_e"]))
        rn.append(float(r[f"{boat_id}_ref_n"]))

    if len(ts) < 15:
        raise ValueError(f"Insufficient RUNNING samples ({len(ts)}) for {boat_id}")

    t = np.asarray(ts, dtype=np.float64)
    dt = np.diff(t)
    dt = np.where(dt > 1e-4, dt, 0.1)
    ve = np.diff(pe) / dt
    vn = np.diff(pn) / dt
    vre = np.diff(re) / dt
    vrn = np.diff(rn) / dt
    v_meas = np.column_stack((ve, vn))
    v_ref = np.column_stack((vre, vrn))

    # Split 60% fit / 40% held-out validation
    n = len(dt)
    split = max(8, int(0.6 * n))

    best_fit = 1e9
    best: dict[str, Any] = {}
    for delay in (0, 1, 2, 3):
        for tau in (0.20, 0.30, 0.40, 0.45, 0.55, 0.70, 0.90):
            for gain in (0.85, 0.92, 0.96, 1.00, 1.04, 1.10):
                pred = np.zeros_like(v_meas)
                cur = v_meas[0].copy()
                for k in range(n):
                    src = v_ref[max(0, k - delay)] * gain
                    a = 1.0 - math.exp(-float(dt[k]) / tau)
                    cur = cur + a * (src - cur)
                    pred[k] = cur
                err_fit = v_meas[:split] - pred[:split]
                rmse_fit = float(np.sqrt(np.mean(np.sum(err_fit * err_fit, axis=1))))
                if rmse_fit < best_fit:
                    best_fit = rmse_fit
                    err_val = v_meas[split:] - pred[split:]
                    rmse_val = float(np.sqrt(np.mean(np.sum(err_val * err_val, axis=1))))
                    best = {
                        "boat_id": boat_id,
                        "n_samples": int(n),
                        "gain": gain,
                        "tau_s": tau,
                        "delay_steps": delay,
                        "delay_s": round(delay * float(np.median(dt)), 3),
                        "rmse_fit_mps": round(rmse_fit, 4),
                        "rmse_val_mps": round(rmse_val, 4),
                        "go_gate_pass": bool(rmse_val <= 0.05),
                    }
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate single-hull speed lag & delay from GCS CSV log.")
    ap.add_argument("csv_path", type=Path)
    ap.add_argument("--boat", default="usv0", choices=["usv0", "usv1", "usv2", "usv3"])
    args = ap.parse_args()
    res = calibrate_hull_from_csv(args.csv_path, args.boat)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
