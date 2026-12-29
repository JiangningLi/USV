#!/usr/bin/env python3
"""
3+1 全工况离线一键批量评测与论文级对比图 + 动画 GIF 导出器。
完全在独立无头仿真实例中确定性快速步进，绝不干扰正在运行的实船或实时上位机状态。
覆盖全部 5 种工况:
  1. none (无入侵船纯编队)
  2. head_on (正面对遇)
  3. starboard_crossing (右舷交叉)
  4. port_oblique (左舷斜穿)
  5. intruder_plus_buoy (对遇 + 北侧浮标)
"""
import copy
import csv
import json
import math
import os
import time
from typing import Any, Dict, List

from core.fleet_link import SimFleetLink
from core.formation_controller import FormationController
from core.geofence import GeofenceManager
from core.mission_loader import MissionManager

SCENARIOS = [
    ("formation_only", "5x25m 3-USV Helix", "data/field_trial_5x25m/csv/formation_only_no_intruder/formation_3usv_50hz.csv", None),
    ("S1_head_on", "S1 Head-On (Calm)", "data/field_trial_5x25m/csv/S1_head_on/combined_3plus1_avoided_50hz.csv", None),
    ("S2_starboard_oblique", "S2 Starboard Oblique", "data/field_trial_5x25m/csv/S2_starboard_oblique/combined_3plus1_avoided_50hz.csv", None),
    ("S3_head_on_weave", "S3 Head-On Weave", "data/field_trial_5x25m/csv/S3_head_on_weave/combined_3plus1_avoided_50hz.csv", None),
    ("S1_light_wave", "S1 Head-On (Light Wave)", "data/field_trial_5x25m/csv/S1_head_on/combined_3plus1_avoided_50hz.csv", "light"),
]


def run_batch_benchmark(
    base_dir: str,
    cfg: Dict[str, Any],
    controller_params: Dict[str, Any],
    disturbances: Dict[str, float],
    output_root: str,
    generate_gif: bool = True,
) -> Dict[str, Any]:
    run_id = f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}"
    run_id += f"_{time.time_ns() % 1000000000:09d}"
    out_dir = os.path.join(output_root, run_id)
    os.makedirs(out_dir, exist_ok=False)

    results: List[Dict[str, Any]] = []
    trajectories: Dict[str, Dict[str, Any]] = {}

    dt_ctrl = 0.1  # 10 Hz 控制
    dt_sim = 0.05  # 20 Hz 物理

    for mode_key, label, rel_csv, sea_preset in SCENARIOS:
        local_cfg = copy.deepcopy(cfg)
        mission = MissionManager(float(cfg["origin"]["lat"]), float(cfg["origin"]["lon"]))
        csv_path = os.path.join(base_dir, rel_csv)
        mission.load_waypoints_csv_file(csv_path, mode="auto")

        geofence = GeofenceManager(default_margin_m=0.5)
        geofence.set_from_polygon([(0.0, -2.5), (25.0, -2.5), (25.0, 2.5), (0.0, 2.5)], margin_m=0.5, source="yaml:lake_trial_5x25m")
        fleet = SimFleetLink(local_cfg)
        if sea_preset:
            fleet.set_hydro_env({"preset": sea_preset})
        # 离线压测关闭随机噪声延迟队列里的 wall-clock 依赖，保留水流与 GPS 噪声
        fleet.set_disturbances(
            {
                "current_e_mps": disturbances.get("current_e_mps", 0.0),
                "current_n_mps": disturbances.get("current_n_mps", 0.0),
                "gps_noise_m": disturbances.get("gps_noise_m", 0.02),
                "comm_delay_ms": 0.0,
                "packet_loss_pct": 0.0,
            }
        )
        ctrl = FormationController(local_cfg, fleet, mission, geofence, recorder=None)
        ctrl.update_params(controller_params)

        # 复位到 t=0 起点并同步运行
        starts = mission.get_start_positions()
        pos = {bid: (p["x"], p["y"], p["yaw"]) for bid, p in starts.items()}
        if mission.intruder_track:
            p0 = mission.intruder_track[0]
            pos["usv3"] = (p0["x"], p0["y"], p0["yaw"])
        fleet.sim_teleport(pos)
        ok, reason = ctrl.start_mission(auto_record=False)
        if not ok:
            raise ValueError(f"{label} 无法启动，{reason}")

        hist = {bid: [] for bid in ("usv0", "usv1", "usv2", "usv3")}
        edge_errs: List[float] = []
        times: List[float] = []
        obs_clrs: List[float] = []

        max_steps = int(mission.duration_s / dt_ctrl) + 10
        for _ in range(max_steps):
            if ctrl.state != "RUNNING":
                break
            ctrl.step_sync(dt_ctrl)
            fleet.step_once(dt_sim)
            fleet.step_once(dt_sim)
            sts = fleet.get_states()
            times.append(round(ctrl.sim_time_s, 2))
            for bid in ("usv0", "usv1", "usv2", "usv3"):
                hist[bid].append((sts[bid].east_m, sts[bid].north_m))
            edge_errs.append(float(ctrl.metrics.get("edge_err_rms_m", 0.0)))
            obs_clrs.append(float(ctrl.metrics.get("min_obstacle_clearance_m", 999.0)))

        met = ctrl.metrics
        min_inter = float(met.get("run_min_inter_usv_m", 999.0))
        min_obs = float(met.get("run_min_obstacle_clearance_m", 999.0))
        min_wall = float(met.get("run_min_wall_clearance_m", 999.0))
        rmse = float(met.get("run_rmse_m", 0.0))
        mean_edge_rms = sum(edge_errs) / max(1, len(edge_errs))
        passed = (
            (ctrl.state == "COMPLETED")
            and (min_inter > 1.0)
            and (mode_key == "formation_only" or min_obs > 0.05)
            and (min_wall > 0.0)
        )

        results.append(
            {
                "scenario": mode_key,
                "label": label,
                "rmse_m": round(rmse, 3),
                "mean_edge_rms_m": round(mean_edge_rms, 3),
                "min_inter_usv_m": round(min_inter, 3),
                "min_obs_clearance_m": round(min_obs, 3) if min_obs < 100 else None,
                "min_wall_clearance_m": round(min_wall, 3) if min_wall < 100 else None,
                "duration_s": round(ctrl.sim_time_s, 1),
                "passed": passed,
            }
        )
        trajectories[mode_key] = {
            "label": label,
            "hist": hist,
            "times": times,
            "obs_clrs": obs_clrs,
            "buoys": list(mission.buoys),
        }

    # 1) 导出 summary.csv
    csv_out = os.path.join(out_dir, "summary.csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["scenario", "label", "rmse_m", "mean_edge_rms_m", "min_inter_usv_m", "min_obs_clearance_m", "min_wall_clearance_m", "duration_s", "passed"],
        )
        w.writeheader()
        w.writerows(results)

    # 2) 导出 summary.md（论文/实验报告表格）
    md_out = os.path.join(out_dir, "summary.md")
    md_lines = [
        f"# 5m×25m 3+1 USV 编队全场景 6-DOF 评测报告 ({run_id})",
        "",
        "| 场景 (Scenario) | 轨迹 RMSE (m) | 队形边长均值误差 (m) | 最小船间距 (m) | 最小入侵净空 (m) | 最小围栏壁净空 (m) | 结论 |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        clr = f"{r['min_obs_clearance_m']:.2f}" if r["min_obs_clearance_m"] is not None else "--"
        wclr = f"{r['min_wall_clearance_m']:.2f}" if r["min_wall_clearance_m"] is not None else "--"
        md_lines.append(
            f"| {r['scenario']} ({r['label']}) | {r['rmse_m']:.3f} | {r['mean_edge_rms_m']:.3f} | "
            f"{r['min_inter_usv_m']:.2f} | {clr} | {wclr} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # 3) 导出 2x3 论文级对比图 comparison.png
    png_out = os.path.join(out_dir, "comparison.png")
    _render_comparison_png(trajectories, results, png_out)

    # 4) 导出 S1_head_on 动画 GIF
    gif_file = ""
    if generate_gif and "S1_head_on" in trajectories:
        gif_out = os.path.join(out_dir, "S1_head_on_5x25m.gif")
        _render_scenario_gif(trajectories["S1_head_on"], gif_out)
        gif_file = "S1_head_on_5x25m.gif"

    report = {
        "run_id": run_id,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "all_passed": all(r["passed"] for r in results),
        "results": results,
        "files": {
            "summary_csv": f"/api/benchmark/file/{run_id}/summary.csv",
            "summary_md": f"/api/benchmark/file/{run_id}/summary.md",
            "comparison_png": f"/api/benchmark/file/{run_id}/comparison.png",
            "gif": f"/api/benchmark/file/{run_id}/{gif_file}" if gif_file else "",
        },
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def _render_comparison_png(
    trajectories: Dict[str, Dict[str, Any]], results: List[Dict[str, Any]], out_path: str
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {"usv0": "#0284c7", "usv1": "#16a34a", "usv2": "#d97706", "usv3": "#dc2626"}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=130)
    fig.suptitle("5m x 25m 3+1 USV Helical Formation (70x30cm) - 6-DOF Closed-Loop Benchmark", fontsize=14, fontweight="bold")

    for idx, (mode_key, *_rest) in enumerate(SCENARIOS):
        ax = axes[idx // 3, idx % 3]
        tr = trajectories[mode_key]
        h = tr["hist"]
        # 绘制 5m x 25m 围栏边界与 0.5m 内缩安全线
        ax.plot([0, 25, 25, 0, 0], [-2.5, -2.5, 2.5, 2.5, -2.5], "--", color="#ef4444", lw=1.1, alpha=0.8)
        ax.plot([0.5, 24.5, 24.5, 0.5, 0.5], [-2.0, -2.0, 2.0, 2.0, -2.0], ":", color="#22c55e", lw=0.9, alpha=0.6)
        for bid in ("usv0", "usv1", "usv2"):
            pts = np.array(h[bid])
            if len(pts):
                ax.plot(pts[:, 0], pts[:, 1], color=colors[bid], lw=1.6, label=bid)
        if mode_key != "formation_only" and len(h["usv3"]):
            pts3 = np.array(h["usv3"])
            ax.plot(pts3[:, 0], pts3[:, 1], "--", color=colors["usv3"], lw=1.6, label="intruder")
        for b in tr["buoys"]:
            ax.add_patch(plt.Circle((b["x"], b["y"]), b["radius_m"], color="#ef4444", alpha=0.6))
            ax.add_patch(plt.Circle((b["x"], b["y"]), b["radius_m"] + b["safety_buffer_m"], color="#f97316", fill=False, ls="--"))
        res = results[idx]
        clr_s = f"{res['min_obs_clearance_m']:.2f}m" if res["min_obs_clearance_m"] is not None else "--"
        w_s = f"{res['min_wall_clearance_m']:.2f}m" if res.get("min_wall_clearance_m") is not None else "--"
        ax.set_title(f"{tr['label']}\nRMSE={res['rmse_m']:.3f}m | Peer={res['min_inter_usv_m']:.2f}m | Obs={clr_s} | Wall={w_s}", fontsize=9.5)
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.set_xlim(-1.0, 26.0)
        ax.set_ylim(-3.4, 3.4)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)

    # 第 6 格：柱状汇总对比
    ax = axes[1, 2]
    names = [r["scenario"].replace("_", "\n") for r in results]
    x = np.arange(len(names))
    w = 0.27
    ax.bar(x - w, [r["rmse_m"] for r in results], width=w, label="Track RMSE (m)", color="#0284c7")
    ax.bar(x, [r["min_inter_usv_m"] for r in results], width=w, label="Min Inter-USV (m)", color="#16a34a")
    ax.bar(
        x + w,
        [r["min_obs_clearance_m"] if r["min_obs_clearance_m"] is not None else 0.0 for r in results],
        width=w,
        label="Min Obs Clearance (m)",
        color="#f59e0b",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_title("Safety & Accuracy Summary", fontsize=10)
    ax.set_ylabel("Meters (m)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def _render_scenario_gif(tr: Dict[str, Any], out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    import numpy as np

    h = tr["hist"]
    n_total = len(tr["times"])
    if n_total < 4:
        return
    step = max(1, n_total // 65)
    frames = list(range(0, n_total, step))
    colors = {"usv0": "#0284c7", "usv1": "#16a34a", "usv2": "#d97706", "usv3": "#dc2626"}

    fig, ax = plt.subplots(figsize=(9.0, 3.6), dpi=105)
    ax.set_xlim(-1.0, 26.0)
    ax.set_ylim(-3.4, 3.4)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.plot([0, 25, 25, 0, 0], [-2.5, -2.5, 2.5, 2.5, -2.5], "--", color="#ef4444", lw=1.3, label="5x25m fence")
    ax.plot([0.5, 24.5, 24.5, 0.5, 0.5], [-2.0, -2.0, 2.0, 2.0, -2.0], ":", color="#22c55e", lw=1.0)

    for b in tr["buoys"]:
        ax.add_patch(plt.Circle((b["x"], b["y"]), b["radius_m"], color="#ef4444", alpha=0.65))
        ax.add_patch(plt.Circle((b["x"], b["y"]), b["radius_m"] + b["safety_buffer_m"], color="#f97316", fill=False, ls="--"))

    lines = {bid: ax.plot([], [], color=colors[bid], lw=1.6, label=bid)[0] for bid in ("usv0", "usv1", "usv2", "usv3")}
    dots = {bid: ax.plot([], [], "o", color=colors[bid], ms=6)[0] for bid in ("usv0", "usv1", "usv2", "usv3")}
    tri_line, = ax.plot([], [], color="#475569", lw=1.2, alpha=0.6)
    title_txt = ax.set_title("")
    ax.legend(loc="upper left", fontsize=8)

    def _update(fi):
        k = frames[fi]
        for bid in ("usv0", "usv1", "usv2", "usv3"):
            seg = np.array(h[bid][: k + 1])
            lines[bid].set_data(seg[:, 0], seg[:, 1])
            dots[bid].set_data([seg[-1, 0]], [seg[-1, 1]])
        p0, p1, p2 = h["usv0"][k], h["usv1"][k], h["usv2"][k]
        tri_line.set_data([p0[0], p1[0], p2[0], p0[0]], [p0[1], p1[1], p2[1], p0[1]])
        title_txt.set_text(f"5m x 25m {tr['label']} | t = {tr['times'][k]:.1f} s")
        return list(lines.values()) + list(dots.values()) + [tri_line, title_txt]

    anim = FuncAnimation(fig, _update, frames=len(frames), interval=110, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=10))
    plt.close(fig)
