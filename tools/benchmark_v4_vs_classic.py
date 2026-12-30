#!/usr/bin/env python3
"""Head-to-head A/B Benchmark: Classic (Feedforward + APF) vs. v4_online (Three-Pillar MPC + KKT).

Runs identically in the 6-DOF Fossen + Gerstner wave simulator across S1/S2/S3 in TRUE
`online_avoid` mode (no preplanned cheat) under calm, current, and wave disturbances.
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import sys
import time
from typing import Any, Dict, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.fleet_link import SimFleetLink
from core.formation_controller import FormationController
from core.geofence import GeofenceManager
from core.mission_loader import MissionManager
from main import load_config

CASES = [
    ("Form_Current", "data/field_trial_5x25m/csv/formation_only_no_intruder/formation_3usv_50hz.csv", None, -0.18, 0.14),
    ("S1_Online_Calm", "data/field_trial_5x25m/csv/S1_head_on/combined_3plus1_avoided_50hz.csv", None, 0.0, 0.0),
    ("S1_Online_CurWave", "data/field_trial_5x25m/csv/S1_head_on/combined_3plus1_avoided_50hz.csv", "light", -0.15, 0.12),
    ("S2_Online_Cur", "data/field_trial_5x25m/csv/S2_starboard_oblique/combined_3plus1_avoided_50hz.csv", None, -0.15, 0.10),
    ("S3_Online_Cur", "data/field_trial_5x25m/csv/S3_head_on_weave/combined_3plus1_avoided_50hz.csv", None, -0.12, -0.10),
]


def run_case(
    cfg: Dict[str, Any], rel_csv: str, sea_preset: Optional[str], cur_e: float,
    cur_n: float, controller_mode: str,
) -> Dict[str, Any]:
    """Run one online encounter with a fixed 20 Hz plant and 10 or 20 Hz commands."""
    hz = float(cfg["controller"]["control_hz"])
    if hz not in (10, 20):
        raise ValueError("benchmark control_hz must be 10 or 20")
    dt = 1.0 / hz
    mission = MissionManager(float(cfg["origin"]["lat"]), float(cfg["origin"]["lon"]))
    mission.load_waypoints_csv_file(os.path.join(ROOT, rel_csv), mode="auto")
    mission.update_transform({"tracking_mode": "online_avoid"})
    geofence = GeofenceManager(default_margin_m=0.5)
    geofence.set_from_polygon([(0.0, -2.5), (25.0, -2.5), (25.0, 2.5), (0.0, 2.5)], margin_m=0.5, source="bench")
    fleet = SimFleetLink(copy.deepcopy(cfg))
    if sea_preset:
        fleet.set_hydro_env({"preset": sea_preset})
    fleet.set_disturbances({
        "current_e_mps": cur_e,
        "current_n_mps": cur_n,
        "gps_noise_m": 0.02,
        "comm_delay_ms": 0.0,
        "packet_loss_pct": 0.0,
    })
    ctrl = FormationController(cfg, fleet, mission, geofence, recorder=None)
    ctrl.update_params({"controller_mode": controller_mode})

    starts = mission.get_start_positions()
    pos = {bid: (p["x"], p["y"], p["yaw"]) for bid, p in starts.items()}
    if mission.intruder_track:
        p0 = mission.intruder_track[0]
        pos["usv3"] = (p0["x"], p0["y"], p0["yaw"])
    fleet.sim_teleport(pos)
    ok, reason = ctrl.start_mission(auto_record=False)
    assert ok, reason

    solve_ms, loop_ms = [], []
    max_steps = int(mission.duration_s / dt) + 12
    for _ in range(max_steps):
        if ctrl.state != "RUNNING":
            break
        start = time.perf_counter()
        ctrl.step_sync(dt)
        elapsed = (time.perf_counter() - start) * 1000
        # The terminal HOLD dispatch does not invoke the online solver.
        if ctrl.state == "RUNNING":
            loop_ms.append(elapsed)
            solve_ms.append(float(ctrl.v4_engine.last_solve_ms))
        for _ in range(int(20 / hz)):
            fleet.step_once(0.05)

    m = ctrl.metrics
    return {
        "state": ctrl.state,
        "rmse": float(m["run_rmse_m"]),
        "min_peer": float(m["run_min_inter_usv_m"]),
        "min_obs": float(m["run_min_obstacle_clearance_m"]),
        "min_wall": float(m["run_min_wall_clearance_m"]),
        "viol": int(ctrl.v4_engine.safety_filter.curvature_violations),
        "loop_p50_ms": float(np.median(loop_ms)) if loop_ms else 0.0,
        "loop_p95_ms": float(np.percentile(loop_ms, 95)) if loop_ms else 0.0,
        "p50_ms": float(np.median(solve_ms)) if solve_ms else 0.0,
        "p95_ms": float(np.percentile(solve_ms, 95)) if solve_ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1218, help="replay identical GPS noise for both modes")
    parser.add_argument("--control-hz", type=int, choices=(10, 20), default=10)
    args = parser.parse_args()
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    cfg["controller"]["control_hz"] = args.control_hz
    print(f"Seed {args.seed} | Control {args.control_hz} Hz | Physics 20 Hz | Latencies P50/P95 in ms")
    print("Scenario          | Mode      | State     |  RMSE | MinPeer | MinObs | MinWall | Viol |  v4 solve   |  step_sync")
    print("-" * 113)
    for name, rel_csv, sea, ce, cn in CASES:
        for mode in ("classic", "v4_online"):
            random.seed(args.seed)
            r = run_case(cfg, rel_csv, sea, ce, cn, mode)
            obs = f"{r['min_obs']:.3f}" if r["min_obs"] < 100 else "--"
            solve = f"{r['p50_ms']:.3f}/{r['p95_ms']:.3f}" if mode == "v4_online" else "--"
            print(
                f"{name:<17} | {mode:<9} | {r['state']:<9} | {r['rmse']:5.3f} | "
                f"{r['min_peer']:7.3f} | {obs:>6} | {r['min_wall']:7.3f} | {r['viol']:4d} | "
                f"{solve:>11} | {r['loop_p50_ms']:.3f}/{r['loop_p95_ms']:.3f}"
            )


if __name__ == "__main__":
    main()
