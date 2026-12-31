#!/usr/bin/env python3
"""Reproducible 10 Hz field-controller A/B with 50 Hz swept physical audits.

Results use simulator truth, including two seconds of coast after HOLD. A timed
legacy COMPLETED state does not imply that the terminal tests passed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.v6_online import END_X, IDS, INNER, NOMINAL, SCENARIOS, closest_approach, physical_shape
from main import (FormationController, GeofenceManager, MissionManager, SimFleetLink,
                  load_config, load_experiment_fence)

MODES = ("classic", "v4_online", "rigid", "isotropic", "coupled_shear")


def setup_case(case: str, mode: str, seed: int = 1218) -> FormationController:
    if mode not in MODES:
        raise ValueError(mode)
    cfg = load_config(ROOT / "config_v6_field.yaml")
    if mode in ("classic", "v4_online"):
        cfg["controller"]["controller_mode"] = mode
    else:
        cfg["controller"]["v6"]["variant"] = mode
    cfg["sim"]["seed"] = seed
    mission = MissionManager(cfg["origin"]["lat"], cfg["origin"]["lon"])
    mission.load_v6_scenario(case)
    fence = GeofenceManager()
    load_experiment_fence(cfg, fence, "")
    if not mission.intruder_track:
        # Remove the inactive hull from the water in the three-boat control run.
        del cfg["fleet"]["usv3"]
    fleet = SimFleetLink(cfg)
    fleet.sim_teleport(mission.simulation_poses())
    return FormationController(cfg, fleet, mission, fence)


def run_case(case: str, mode: str, seed: int = 1218) -> dict[str, Any]:
    ctrl = setup_case(case, mode, seed)
    fleet = ctrl.fleet
    assert isinstance(fleet, SimFleetLink)
    ok, reason = ctrl.start_mission(auto_record=False)
    if not ok:
        raise RuntimeError(reason)
    boats = [fleet._boats[b] for b in ctrl.participants()]
    limits = ctrl.v6_engine.limits
    peer = traffic = wall = brake = math.inf
    vmax = yaw = recovered = max_fold = 0.
    loop, solves = [], []
    backups = reversals = 0
    min_barriers = {key: math.inf for key in ("peer_m", "intruder_m", "fence_m", "brake_m")}
    hold_time = None
    terminal = False
    previous = [(b.phys.e, b.phys.n) for b in boats]
    for _ in range(480):
        if ctrl.state == "RUNNING":
            tic = time.perf_counter()
            ctrl.step_sync(0.1)
            loop.append((time.perf_counter()-tic)*1000)
            if ctrl.controller_mode == "v6_online":
                solves.append(ctrl.v6_engine.last_solve_ms)
                d = ctrl.v6_engine.telemetry
                max_fold = max(max_fold, d.get("theta", 0.))
                backups += int(d["backup_active"])
                for key in min_barriers:
                    if key in d:
                        min_barriers[key] = min(min_barriers[key], d[key])
            elif mode == "v4_online" and ctrl.state == "RUNNING":
                solves.append(ctrl.v4_engine.last_solve_ms)
            for b in boats[:3]:
                if b.cmd_type == "goto" and b.target_speed > 0.02 and b.phys.e > 19 and b.target_e < b.phys.e:
                    reversals += 1
            if ctrl.state != "RUNNING":
                hold_time = fleet.get_wave_clock()
                terminal = max(math.hypot(b.phys.u, b.phys.v) for b in boats[:3]) < 0.06
        for _ in range(5):
            fleet.step_once(0.02)
            points = [(b.phys.e, b.phys.n) for b in boats]
            for i, (b, (x, y)) in enumerate(zip(boats, points)):
                r = b.state.hull_radius_m
                wall = min(wall, min(x, 25-x, 4-abs(y))-r)
                # Read the raw integration update BEFORE any body-rate saturation.
                yaw = max(yaw, math.degrees(abs(b.model.unclipped_r_radps)))
                speed = math.hypot(b.phys.u, b.phys.v)
                vmax = max(vmax, speed)
                if i < 3:
                    brake = min(brake, INNER[1]-r-limits.E-x-limits.stopping_distance(speed))
                for j in range(i):
                    z0 = (previous[i][0]-previous[j][0], previous[i][1]-previous[j][1])
                    z1 = (x-points[j][0], y-points[j][1])
                    clearance = closest_approach(z0, z1)-r-boats[j].state.hull_radius_m
                    if i == 3:
                        traffic = min(traffic, clearance)
                    else:
                        peer = min(peer, clearance)
            previous = points
            _, spec, _ = physical_shape(points[:3])
            recovered = recovered+0.02 if spec < 0.12 else 0.
        if hold_time is not None and fleet.get_wave_clock()-hold_time >= 2.-1e-8:
            break
    slot = max(math.dist(p, (END_X+dx, dy)) for p, (dx, dy) in zip(previous[:3], NOMINAL))
    arrived = min(p[0]-q[0] for p, q in zip(previous[:3], NOMINAL)) >= END_X-0.25 and slot < 0.30
    p95 = float(np.percentile(solves, 95)) if solves else None
    return dict(scenario=case, mode=mode, seed=seed, state=ctrl.state,
                peer_m=peer, intruder_m=traffic if len(boats) == 4 else None, wall_m=wall,
                collision=bool(min(peer, traffic, wall) <= 0), yaw_dps=yaw, speed_mps=vmax,
                recovered_s=recovered, recovered=recovered >= 2., slot_error_m=slot,
                arrival=arrived, stopped_at_hold=terminal, brake_m=brake, reversals=reversals,
                solve_p95_ms=p95, tick_p95_ms=float(np.percentile(loop, 95)),
                backups=backups, max_theta=max_fold,
                barriers={k: v if math.isfinite(v) else None for k, v in min_barriers.items()}
                if ctrl.controller_mode == "v6_online" else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1218)
    parser.add_argument("--json", type=Path, help="write full precision audit")
    args = parser.parse_args()
    print("Scenario           Mode           State        Peer   Intr   Wall    Yaw Speed  Brake  RAS Rev  P95ms Tick95")
    rows = []
    for scenario in SCENARIOS:
        for mode in MODES:
            row = run_case(scenario, mode, args.seed)
            rows.append(row)
            intr = "--" if row["intruder_m"] is None else f"{row['intruder_m']:.3f}"
            p95 = "--" if row["solve_p95_ms"] is None else f"{row['solve_p95_ms']:.3f}"
            flags = "".join("Y" if row[k] else "-" for k in ("recovered", "arrival", "stopped_at_hold"))
            print(f"{scenario:18} {mode:14} {row['state']:11} {row['peer_m']:6.3f} {intr:>6} "
                  f"{row['wall_m']:6.3f} {row['yaw_dps']:6.2f} {row['speed_mps']:5.2f} "
                  f"{row['brake_m']:6.3f}  {flags} {row['reversals']:3} {p95:>6} {row['tick_p95_ms']:6.3f}")
    print("Hull gaps and braking reserve in m. Body yaw in deg/s. RAS = recovered / arrived / stopped at HOLD.")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
