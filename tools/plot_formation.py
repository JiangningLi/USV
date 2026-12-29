#!/usr/bin/env python3
"""
多船编队轨迹 4 面板分析图生成工具（Matplotlib Agg 无头渲染）。
输入: records/formation_*.csv（自动读取同名 .meta.json 中的围栏、浮标与规划轨迹）
输出: records/formation_*.png
"""
import argparse
import csv
import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BOAT_COLORS = {
    "usv0": "#0284c7",
    "usv1": "#16a34a",
    "usv2": "#d97706",
    "usv3": "#dc2626",
}


def _to_float_array(rows: List[Dict[str, str]], key: str) -> np.ndarray:
    vals = []
    for r in rows:
        v = r.get(key, "")
        try:
            vals.append(float(v) if v != "" else np.nan)
        except ValueError:
            vals.append(np.nan)
    return np.array(vals, dtype=float)


def plot_formation_record(csv_path: str, out_png: str = "") -> str:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"找不到记录文件: {csv_path}")
    stem = csv_path[:-4] if csv_path.endswith(".csv") else csv_path
    meta_path = f"{stem}.meta.json"
    if not out_png:
        out_png = f"{stem}.png"

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        raise ValueError("轨迹记录数据点过少，无法绘图")

    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)

    t = _to_float_array(rows, "sim_time_s")
    if np.all(np.isnan(t)):
        t = np.arange(len(rows), dtype=float) * 0.1

    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=130)
    mission_info = meta.get("mission", {})
    m_name = mission_info.get("mission_name", os.path.basename(stem))

    # 计算全程定量 KPI 摘要直接标在图表副标题中
    all_errs = np.concatenate([_to_float_array(rows, f"{b}_err") for b in ("usv0", "usv1", "usv2")])
    valid_errs = all_errs[~np.isnan(all_errs)]
    rmse_val = float(np.sqrt(np.mean(valid_errs ** 2))) if len(valid_errs) else 0.0
    inter_arr = _to_float_array(rows, "min_inter_usv_m")
    inter_arr = inter_arr[~np.isnan(inter_arr) & (inter_arr < 100.0)]
    min_inter = float(np.min(inter_arr)) if len(inter_arr) else 999.0
    obs_arr = _to_float_array(rows, "min_obstacle_clr_m")
    obs_arr = obs_arr[~np.isnan(obs_arr) & (obs_arr < 100.0)]
    min_obs = float(np.min(obs_arr)) if len(obs_arr) else 999.0
    kpi_line = (
        f"RMSE={rmse_val:.2f}m | Min Inter-USV={min_inter:.2f}m"
        + (f" | Min Obs Clearance={min_obs:.2f}m" if min_obs < 100.0 else "")
    )
    fig.suptitle(f"USV Formation Trial Report - {m_name}\n{kpi_line}", fontsize=13, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel 1: 2D ENU 轨迹总览（电子围栏 + 静态浮标 + 规划 vs 实际 + 编队三角形快照）
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    gf = meta.get("geofence", {})
    if gf.get("enabled") and gf.get("raw_polygon"):
        raw_p = np.array(gf["raw_polygon"] + [gf["raw_polygon"][0]])
        ax.plot(raw_p[:, 0], raw_p[:, 1], "--", color="#ef4444", lw=1.4, label="Geofence Outer")
        if gf.get("safe_polygon"):
            safe_p = np.array(gf["safe_polygon"] + [gf["safe_polygon"][0]])
            ax.plot(safe_p[:, 0], safe_p[:, 1], ":", color="#22c55e", lw=1.2, label="Geofence Safe")

    # 浮标
    for idx, b in enumerate(mission_info.get("buoys", [])):
        bx, by = b["x"], b["y"]
        c_core = plt.Circle((bx, by), b["radius_m"], color="#ef4444", alpha=0.55)
        c_buf = plt.Circle(
            (bx, by),
            b["radius_m"] + b["safety_buffer_m"],
            color="#f97316",
            fill=False,
            ls="--",
            lw=1.2,
            label="Static Buoy + Safety" if idx == 0 else None,
        )
        ax.add_patch(c_core)
        ax.add_patch(c_buf)

    # 轨迹曲线
    for bid in ("usv0", "usv1", "usv2", "usv3"):
        e = _to_float_array(rows, f"{bid}_e")
        n = _to_float_array(rows, f"{bid}_n")
        re = _to_float_array(rows, f"{bid}_ref_e")
        rn = _to_float_array(rows, f"{bid}_ref_n")
        if np.any(~np.isnan(re)):
            ax.plot(re, rn, "--", color=BOAT_COLORS[bid], alpha=0.45, lw=1.1)
        if np.any(~np.isnan(e)):
            lbl = f"{bid} ({'Intruder' if bid == 'usv3' else 'Actual'})"
            ax.plot(e, n, color=BOAT_COLORS[bid], lw=1.8, label=lbl)
            valid_idx = np.where(~np.isnan(e))[0]
            if len(valid_idx) > 0:
                ax.scatter(e[valid_idx[0]], n[valid_idx[0]], marker="o", s=32, color=BOAT_COLORS[bid])
                ax.scatter(e[valid_idx[-1]], n[valid_idx[-1]], marker="^", s=42, color=BOAT_COLORS[bid])

    # 绘制 5 个等间隔时刻的编队三角形连线
    e0, n0 = _to_float_array(rows, "usv0_e"), _to_float_array(rows, "usv0_n")
    e1, n1 = _to_float_array(rows, "usv1_e"), _to_float_array(rows, "usv1_n")
    e2, n2 = _to_float_array(rows, "usv2_e"), _to_float_array(rows, "usv2_n")
    snap_indices = np.linspace(0, len(rows) - 1, min(6, len(rows)), dtype=int)
    for idx in snap_indices:
        if not np.isnan(e0[idx]) and not np.isnan(e1[idx]) and not np.isnan(e2[idx]):
            ax.plot(
                [e0[idx], e1[idx], e2[idx], e0[idx]],
                [n0[idx], n1[idx], n2[idx], n0[idx]],
                color="#64748b",
                alpha=0.38,
                lw=1.0,
            )

    ax.set_title("2D ENU Trajectories & Formation Snapshots")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 2: 各船位置跟踪误差
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    for bid in ("usv0", "usv1", "usv2"):
        err = _to_float_array(rows, f"{bid}_err")
        if np.any(~np.isnan(err)):
            ax.plot(t, err, color=BOAT_COLORS[bid], lw=1.6, label=f"{bid} err (mean {np.nanmean(err):.2f}m)")
    ax.set_title("Per-USV Position Tracking Error")
    ax.set_xlabel("Mission Time (s)")
    ax.set_ylabel("Tracking Error (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 3: 编队三角形边长 + 船间/障碍物最小安全净空
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    for key, lbl, clr in (("d01_m", "d01", "#0284c7"), ("d12_m", "d12", "#16a34a"), ("d20_m", "d20", "#d97706")):
        arr = _to_float_array(rows, key)
        if np.any(~np.isnan(arr)):
            ax.plot(t, arr, color=clr, lw=1.4, label=lbl)
    nom_edge = mission_info.get("nominal_edge_length_m")
    if nom_edge:
        ax.axhline(float(nom_edge), color="#334155", ls="--", lw=1.2, label=f"Nominal ({float(nom_edge):.2f}m)")
    obs_clr = _to_float_array(rows, "min_obstacle_clr_m")
    obs_clr = np.where(obs_clr > 100.0, np.nan, obs_clr)
    if np.any(~np.isnan(obs_clr)):
        ax.plot(t, obs_clr, color="#dc2626", lw=1.7, label=f"Min Obs Clearance (min {np.nanmin(obs_clr):.2f}m)")
    ax.axhline(0.0, color="#991b1b", ls=":", lw=1.0)
    ax.set_title("Formation Edge Lengths & Obstacle Clearance")
    ax.set_xlabel("Mission Time (s)")
    ax.set_ylabel("Distance / Clearance (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # ------------------------------------------------------------------
    # Panel 4: 各船速度曲线
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    for bid in ("usv0", "usv1", "usv2", "usv3"):
        spd = _to_float_array(rows, f"{bid}_spd")
        if np.any(~np.isnan(spd)):
            ax.plot(t, spd, color=BOAT_COLORS[bid], lw=1.5, label=f"{bid} speed")
    ax.set_title("USV Ground Speeds")
    ax.set_xlabel("Mission Time (s)")
    ax.set_ylabel("Speed (m/s)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="生成多船编队轨迹分析图 PNG")
    parser.add_argument("csv_path", help="records/formation_*.csv 路径")
    parser.add_argument("--out", default="", help="输出 PNG 路径")
    args = parser.parse_args()
    out = plot_formation_record(args.csv_path, args.out)
    print(f"Saved plot: {out}")


if __name__ == "__main__":
    main()
