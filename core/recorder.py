"""多船编队轨迹 CSV 与元数据 JSON 同步记录器。"""
import csv
import json
import os
import threading
import time
from uuid import uuid4
from typing import Any, Dict, List, Optional

from core.fleet_link import BoatState


class FormationRecorder:
    COMMAND_FIELDS = ("command_ts", "command_speed_mps", "command_yaw_rad", "ack_speed_mps",
                      "yaw_rate_dps", "vx_mps", "vy_mps", "gps_stamp_s", "gps_age_s")
    V6_FIELDS = ("theta", "theta_dot", "A_hat_spec", "A_hat_frob", "peer_m", "intruder_m", "fence_m",
                 "brake_m", "backup_active", "solve_ms", "course_rate_dps", "terminal_stop", "side",
                 "recovered_s", "slot_error_m", "status")
    BOAT_IDS = ("usv0", "usv1", "usv2", "usv3")

    def __init__(self, records_dir: str):
        self.records_dir = records_dir
        os.makedirs(self.records_dir, exist_ok=True)
        self._lock = threading.RLock()
        self._fp = None
        self._writer: Optional[csv.writer] = None
        self._active_name: Optional[str] = None
        self._csv_path: Optional[str] = None
        self._meta_path: Optional[str] = None
        self._sample_count: int = 0
        self._start_wall: float = 0.0
        self._last_sample_s: Optional[float] = None
        self.min_period_s: float = 0.1  # 最高 10 Hz 记录

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._fp is not None

    def _headers(self) -> List[str]:
        cols = ["wall_ts", "sim_time_s", "state"]
        for bid in self.BOAT_IDS:
            cols.extend(
                [
                    f"{bid}_e",
                    f"{bid}_n",
                    f"{bid}_heave",
                    f"{bid}_roll_deg",
                    f"{bid}_pitch_deg",
                    f"{bid}_yaw",
                    f"{bid}_spd",
                    f"{bid}_pwm_l",
                    f"{bid}_pwm_r",
                    f"{bid}_mode",
                    f"{bid}_armed",
                    f"{bid}_ref_e",
                    f"{bid}_ref_n",
                    f"{bid}_err",
                ]
            )
        cols.extend(
            [
                "d01_m",
                "d12_m",
                "d20_m",
                "min_inter_usv_m",
                "min_intruder_clr_m",
                "min_buoy_clr_m",
                "min_obstacle_clr_m",
            ]
        )
        for bid in self.BOAT_IDS:
            cols.extend(f"{bid}_{field}" for field in ("connected", "fc_connected", "gps_fix", "battery_v", "hold_ack"))
        cols.extend([
            "controller_mode",
            "v4_solve_ms",
            "v4_sigma_min",
            "v4_G11",
            "v4_G12",
            "v4_G21",
            "v4_curv_viol",
            "usv0_chat_e",
            "usv0_chat_n",
            "usv1_chat_e",
            "usv1_chat_n",
            "usv2_chat_e",
            "usv2_chat_n",
        ])
        for bid in self.BOAT_IDS:
            cols.extend(f"{bid}_{key}" for key in self.COMMAND_FIELDS)
        cols.extend(f"v6_{key}" for key in self.V6_FIELDS)
        return cols

    def start(self, mission_summary: Dict[str, Any], geofence_dict: Dict[str, Any]) -> str:
        with self._lock:
            if self._fp is not None:
                return self._active_name or ""
            stamp = time.strftime("%Y%m%d_%H%M%S")
            mname = str(mission_summary.get("mission_name", "mission")).replace("/", "_")
            name = f"formation_{stamp}_{uuid4().hex[:8]}_{mname[:50]}"
            csv_path = os.path.join(self.records_dir, f"{name}.csv")
            meta_path = os.path.join(self.records_dir, f"{name}.meta.json")
            meta = json.dumps({
                "name": name,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mission": mission_summary,
                "geofence": geofence_dict,
                "telemetry": {
                    "command_ts": "last GCS transmit before observation, UNIX s or virtual simulation s",
                    "ack_speed_mps": "last successful speed ACK, blank when unknown",
                    "v6_margins": "minimum signed metres over command and backup, 999 for absent traffic",
                    "v6_theta": "rad", "v6_theta_dot": "rad/s",
                },
            }, ensure_ascii=False, indent=2)
            fp = open(csv_path, "x", newline="", encoding="utf-8")
            try:
                writer = csv.writer(fp)
                writer.writerow(self._headers())
                fp.flush()
                with open(meta_path, "x", encoding="utf-8") as mf:
                    mf.write(meta)
            except Exception:
                fp.close()
                os.unlink(csv_path)
                raise
            self._active_name = name
            self._csv_path, self._meta_path = csv_path, meta_path
            self._fp, self._writer = fp, writer
            self._sample_count = 0
            self._start_wall = time.time()
            self._last_sample_s = None
            return name

    def record_tick(
        self,
        sim_time_s: float,
        ctrl_state: str,
        states: Dict[str, BoatState],
        refs: Dict[str, Dict[str, float]],
        metrics: Dict[str, Any],
        *,
        use_sim_time: bool = False,
    ) -> None:
        now = time.time()
        # A fixed-step replay may finish in less than a wall-clock second.
        # Downsample by mission time there, preserving the real CSV timestamp.
        sample_s = sim_time_s if use_sim_time else now
        with self._lock:
            if self._fp is None or self._writer is None:
                return
            if self._last_sample_s is not None:
                elapsed = sample_s - self._last_sample_s
                if 0.0 <= elapsed < self.min_period_s - 1e-9:
                    return
            self._last_sample_s = sample_s
            row: List[Any] = [round(now, 3), round(sim_time_s, 3), ctrl_state]
            per_err = metrics.get("per_boat_err_m", {})
            for bid in self.BOAT_IDS:
                st = states.get(bid)
                rf = refs.get(bid)
                if st:
                    row.extend(
                        [
                            round(st.east_m, 3),
                            round(st.north_m, 3),
                            round(st.heave_m, 3),
                            round(st.roll_deg, 2),
                            round(st.pitch_deg, 2),
                            round(st.yaw_rad, 4),
                            round(st.speed_mps, 3),
                            int(st.pwm_left),
                            int(st.pwm_right),
                            st.mode,
                            1 if st.armed else 0,
                            round(rf["x"], 3) if rf else "",
                            round(rf["y"], 3) if rf else "",
                            round(per_err[bid], 3) if bid in per_err else "",
                        ]
                    )
                else:
                    row.extend([""] * 14)
            edges = metrics.get("edge_lengths_m", {})
            row.extend(
                [
                    edges.get("d01", ""),
                    edges.get("d12", ""),
                    edges.get("d20", ""),
                    metrics.get("min_inter_usv_m", ""),
                    metrics.get("min_intruder_clearance_m", ""),
                    metrics.get("min_buoy_clearance_m", ""),
                    metrics.get("min_obstacle_clearance_m", ""),
                ]
            )
            for bid in self.BOAT_IDS:
                st = states.get(bid)
                row.extend([int(st.connected), int(st.fc_connected), st.gps_fix, st.battery_v, st.hold_ack]
                           if st else [""] * 5)
            v4t = metrics.get("v4_online") or {}
            gdiv = v4t.get("G_div0") or [0.0, 0.0, 0.0]
            drifts = v4t.get("drifts") or {}
            row.extend([
                metrics.get("controller_mode", "classic"),
                v4t.get("solve_ms", 0.0),
                v4t.get("sigma_min", 0.0),
                gdiv[0] if len(gdiv) >= 3 else 0.0,
                gdiv[1] if len(gdiv) >= 3 else 0.0,
                gdiv[2] if len(gdiv) >= 3 else 0.0,
                v4t.get("curv_violations", 0),
                drifts.get("usv0", [0.0, 0.0])[0],
                drifts.get("usv0", [0.0, 0.0])[1],
                drifts.get("usv1", [0.0, 0.0])[0],
                drifts.get("usv1", [0.0, 0.0])[1],
                drifts.get("usv2", [0.0, 0.0])[0],
                drifts.get("usv2", [0.0, 0.0])[1],
            ])
            for bid in self.BOAT_IDS:
                st = states.get(bid)
                row.extend(getattr(st, key, None) for key in self.COMMAND_FIELDS)
            v6 = metrics.get("v6_online") or {}
            row.extend(v6.get(key, "") for key in self.V6_FIELDS)
            self._writer.writerow(row)
            self._sample_count += 1
            if self._sample_count % 20 == 0:
                self._fp.flush()

    def stop(self) -> Optional[str]:
        with self._lock:
            if self._fp is None:
                return None
            try:
                self._fp.close()
            finally:
                self._fp = None
                self._writer = None
            name = self._active_name
            self._active_name = None
            return name

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "recording": self._fp is not None,
                "active_name": self._active_name,
                "samples": self._sample_count,
                "duration_s": round(time.time() - self._start_wall, 1) if self._fp else 0.0,
            }

    def list_records(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not os.path.isdir(self.records_dir):
            return out
        for fname in sorted(os.listdir(self.records_dir), reverse=True):
            if not fname.endswith(".csv"):
                continue
            stem = fname[:-4]
            csv_path = os.path.join(self.records_dir, fname)
            png_path = os.path.join(self.records_dir, f"{stem}.png")
            meta_path = os.path.join(self.records_dir, f"{stem}.meta.json")
            stat = os.stat(csv_path)
            mission_name = stem
            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        mission_name = meta.get("mission", {}).get("mission_name", stem)
                except Exception:
                    pass
            out.append(
                {
                    "name": stem,
                    "csv_file": fname,
                    "has_plot": os.path.isfile(png_path),
                    "size_kb": round(stat.st_size / 1024.0, 1),
                    "mission_name": mission_name,
                    "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                }
            )
        return out
