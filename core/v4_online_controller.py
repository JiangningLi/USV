"""GPS-only fleet controller. ENU vectors are (east, north), in metres and seconds.

Pillar 1 estimates effective drift and trace-free spatial shear at the GPS epoch.
Pillar 2 plans cooperative two-knot slot offsets at 5 Hz. Pillar 3 projects each
control command inside the curvature-reachable correction box before speed limiting.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from core.fleet_link import BoatState
from core.geo import clamp
from core.geofence import GeofenceManager


# ---------------------------------------------------------------------------
# Pillar 1: Pure-GPS Multi-Vessel Spatial-Array Divergence-Free Shear Estimator
# ---------------------------------------------------------------------------

def _sat_norm2(vx: float, vy: float, r_max: float) -> Tuple[float, float]:
    """SO(2)-equivariant Euclidean norm saturation."""
    nrm = math.hypot(vx, vy)
    if nrm > r_max and nrm > 1e-12:
        sc = r_max / nrm
        return vx * sc, vy * sc
    return vx, vy


def _sat_frob_div0(g1: float, g2: float, g3: float, g_max: float) -> Tuple[float, float, float]:
    """SO(2)-equivariant Frobenius norm saturation preserving tr(G) == 0."""
    # G = [[g1, g2], [g3, -g1]], ||G||_F^2 = 2*g1^2 + g2^2 + g3^2
    frob = math.sqrt(2.0 * g1 * g1 + g2 * g2 + g3 * g3)
    if frob > g_max and frob > 1e-12:
        sc = g_max / frob
        return g1 * sc, g2 * sc, g3 * sc
    return g1, g2, g3


@dataclass
class _BoatEstState:
    initialized: bool = False
    pos_e: float = 0.0
    pos_n: float = 0.0
    vel_e: float = 0.0
    vel_n: float = 0.0
    vcmd_lag_e: float = 0.0
    vcmd_lag_n: float = 0.0
    chat_e: float = 0.0
    chat_n: float = 0.0
    age_s: float = 0.0
    last_gps_seq: int = -1
    last_gps_stamp_s: float = 0.0
    innov_rms: float = 0.03
    hist: Deque[Tuple[float, float, float, float, float]] = field(default_factory=lambda: deque(maxlen=24))


class V4SpatialArrayDriftEstimator:
    """Fit trace-free shear from GPS fixes aligned to a common causal epoch."""

    def __init__(
        self,
        speed_tau_s: float = 0.45,
        c_max_mps: float = 0.45,
        g_max_s: float = 0.14,
        ridge_lambda: float = 3.5,
        window_frames: int = 10,
        enable_shear: bool = True,
        crlb_gamma: float = 1.5,
    ) -> None:
        self.speed_tau_s = max(0.15, float(speed_tau_s))
        self.c_max_mps = float(c_max_mps)
        self.g_max_s = float(g_max_s)
        self.ridge_lambda = max(1e-9, float(ridge_lambda))
        self.window_frames = max(3, int(window_frames))
        self.enable_shear = bool(enable_shear)
        self.crlb_gamma = float(crlb_gamma)
        self.boats: Dict[str, _BoatEstState] = {}
        self.intr_vel: Tuple[float, float] = (0.0, 0.0)
        self.intr_pos: Optional[Tuple[float, float]] = None
        self._intr_stamp = 0.0
        self._intr_seq = -1
        self._array_hist: Deque[np.ndarray] = deque(maxlen=self.window_frames)
        self._moments = np.zeros(9)
        self._tail_weight = 0.85 ** self.window_frames
        self.g1: float = 0.0
        self.g2: float = 0.0
        self.g3: float = 0.0
        self.sigma_min: float = 0.0
        self.crlb_frob: float = 0.0
        self.crlb_shrinkage: float = 1.0
        self._epoch_clock_s: float = 0.0

    def reset(self) -> None:
        self.boats.clear()
        self.intr_vel = (0.0, 0.0)
        self.intr_pos = None
        self._intr_stamp = 0.0
        self._intr_seq = -1
        self._array_hist.clear()
        self._moments.fill(0.0)
        self.g1 = self.g2 = self.g3 = 0.0
        self.sigma_min = 0.0
        self.crlb_frob = 0.0
        self.crlb_shrinkage = 1.0
        self._epoch_clock_s = 0.0

    def update(
        self,
        dt: float,
        boat_ids: Sequence[str],
        states: Dict[str, BoatState],
        last_cmd_vel: Dict[str, Tuple[float, float]],
    ) -> None:
        dt = clamp(float(dt), 0.02, 0.35)
        self._epoch_clock_s += dt
        alpha_v = clamp(dt / 0.25, 0.18, 0.55)
        alpha_lag = 1.0 - math.exp(-dt / self.speed_tau_s)
        k_c_base = clamp(0.85 * dt, 0.04, 0.16)

        # A 20 Hz controller can see the same UDP fix twice. Differentiate
        # successive fixes over the GPS interval, never a repeated fix.
        ist = states.get("usv3")
        if ist and ist.connected:
            stamp = ist.gps_stamp_s or self._epoch_clock_s
            fresh = (ist.gps_seq != self._intr_seq if ist.gps_seq else stamp != self._intr_stamp)
            if self.intr_pos is None:
                self.intr_vel = (ist.vx_mps, ist.vy_mps)
                fresh = True
            elif fresh:
                elapsed = clamp(stamp - self._intr_stamp, 0.04, 1.0) if stamp > self._intr_stamp else dt
                alpha = clamp(elapsed / 0.25, 0.18, 0.55)
                dvx = (ist.east_m - self.intr_pos[0]) / elapsed
                dvy = (ist.north_m - self.intr_pos[1]) / elapsed
                raw_vx = 0.70 * ist.vx_mps + 0.30 * clamp(dvx, -2.5, 2.5)
                raw_vy = 0.70 * ist.vy_mps + 0.30 * clamp(dvy, -2.5, 2.5)
                self.intr_vel = (
                    (1.0 - alpha) * self.intr_vel[0] + alpha * raw_vx,
                    (1.0 - alpha) * self.intr_vel[1] + alpha * raw_vy,
                )
            if fresh:
                self._intr_stamp, self._intr_seq = stamp, ist.gps_seq
                self.intr_pos = (ist.east_m, ist.north_m)
        else:
            self.intr_pos = None
            self.intr_vel = (0.0, 0.0)

        active_bids: List[str] = []
        for bid in boat_ids:
            st = states.get(bid)
            if not st or not st.connected:
                continue
            bs = self.boats.get(bid)
            if bs is None:
                bs = _BoatEstState()
                self.boats[bid] = bs
            t_fix = float(getattr(st, "gps_stamp_s", 0.0))
            if t_fix <= 0.0:
                t_fix = self._epoch_clock_s
            seq_fix = int(getattr(st, "gps_seq", 0))
            if not bs.initialized:
                bs.initialized = True
                bs.pos_e = st.east_m
                bs.pos_n = st.north_m
                bs.vel_e = st.vx_mps
                bs.vel_n = st.vy_mps
                bs.vcmd_lag_e = st.vx_mps
                bs.vcmd_lag_n = st.vy_mps
                bs.chat_e = 0.0
                bs.chat_n = 0.0
                bs.age_s = 0.0
                bs.last_gps_seq = seq_fix
                bs.last_gps_stamp_s = t_fix
                bs.hist.append((t_fix, bs.pos_e, bs.pos_n, 0.0, 0.0))
                continue

            # Update finite differences strictly on fresh fixes (prevents duplicate-fix velocity drop to 0!)
            is_fresh = seq_fix != bs.last_gps_seq if seq_fix else t_fix != bs.last_gps_stamp_s
            dt_fix = clamp(t_fix - bs.last_gps_stamp_s, 0.04, 1.0) if (is_fresh and t_fix > bs.last_gps_stamp_s) else dt
            dp_e = st.east_m - bs.pos_e
            dp_n = st.north_m - bs.pos_n
            if is_fresh:
                bs.pos_e = st.east_m
                bs.pos_n = st.north_m
                bs.last_gps_seq = seq_fix
                bs.last_gps_stamp_s = t_fix
                fd_e = clamp(dp_e / dt_fix, -2.5, 2.5)
                fd_n = clamp(dp_n / dt_fix, -2.5, 2.5)
                if getattr(st, "vel_enu_valid", False):
                    meas_ve, meas_vn = 0.78 * st.vx_mps + 0.22 * fd_e, 0.78 * st.vy_mps + 0.22 * fd_n
                else:
                    meas_ve, meas_vn = 0.65 * st.vx_mps + 0.35 * fd_e, 0.65 * st.vy_mps + 0.35 * fd_n
                bs.vel_e = (1.0 - alpha_v) * bs.vel_e + alpha_v * meas_ve
                bs.vel_n = (1.0 - alpha_v) * bs.vel_n + alpha_v * meas_vn

            cmd_e, cmd_n = last_cmd_vel.get(bid, (bs.vcmd_lag_e, bs.vcmd_lag_n))
            bs.vcmd_lag_e += alpha_lag * (cmd_e - bs.vcmd_lag_e)
            bs.vcmd_lag_n += alpha_lag * (cmd_n - bs.vcmd_lag_n)

            # Shear-advected predictor-corrector for effective drift c_hat
            if self.enable_shear:
                c_pred_e = bs.chat_e + self.g1 * dp_e + self.g2 * dp_n
                c_pred_n = bs.chat_n + self.g3 * dp_e - self.g1 * dp_n
            else:
                c_pred_e, c_pred_n = bs.chat_e, bs.chat_n
            c_pred_e, c_pred_n = _sat_norm2(c_pred_e, c_pred_n, self.c_max_mps)

            innov_e = clamp(bs.vel_e - bs.vcmd_lag_e - c_pred_e, -0.60, 0.60)
            innov_n = clamp(bs.vel_n - bs.vcmd_lag_n - c_pred_n, -0.60, 0.60)
            bs.innov_rms = 0.85 * bs.innov_rms + 0.15 * math.hypot(innov_e, innov_n)
            # Adaptive noise damping when GPS residual rises
            k_c = k_c_base / (1.0 + max(0.0, (bs.innov_rms - 0.08) / 0.12) ** 2)
            bs.chat_e, bs.chat_n = _sat_norm2(c_pred_e + k_c * innov_e, c_pred_n + k_c * innov_n, self.c_max_mps)
            bs.age_s += dt
            bs.hist.append((bs.last_gps_stamp_s, bs.pos_e, bs.pos_n, bs.chat_e, bs.chat_n))
            active_bids.append(bid)

        if len(active_bids) < 2:
            self.sigma_min = 0.0
            return
        boats = [self.boats[b] for b in active_bids]
        epoch = min(bs.last_gps_stamp_s for bs in boats)
        aligned = []
        for bs in boats:
            fix = bs.hist[-1]
            if fix[0] != epoch:
                fix = min(bs.hist, key=lambda rec: abs(rec[0] - epoch))
            if abs(fix[0] - epoch) <= 0.35:
                aligned.append(fix[1:])
        if len(aligned) >= 2:
            self._fit_shear(aligned, sum(bs.innov_rms for bs in boats) / len(boats))
        else:
            self.sigma_min = 0.0

    def _fit_shear(self, aligned: Sequence[Tuple[float, float, float, float]], noise: float) -> None:
        """Accumulate the three independent moments of each trace-free design Gramian."""
        xx = yy = xy = b0 = b1 = b2 = cx = cy = cxy = 0.0
        for (x, y, e, n), (xj, yj, ej, nj) in combinations(aligned, 2):
            dx, dy = xj - x, yj - y
            # Sum of all pair outer products / N = centered sum of squares.
            cx += dx * dx
            cy += dy * dy
            cxy += dx * dy
            dist2 = dx * dx + dy * dy
            if dist2 < 0.65 ** 2:
                continue
            w = clamp(dist2 * 0.25, 0.15, 2.5)
            xx += w * dx * dx
            yy += w * dy * dy
            xy += w * dx * dy
            b0 += w * (dx * (ej - e) - dy * (nj - n))
            b1 += w * dy * (ej - e)
            b2 += w * dx * (nj - n)

        count = len(aligned)
        frame = np.array([xx, yy, xy, b0, b1, b2, cx / count, cy / count, cxy / count])
        self._moments *= 0.85
        if len(self._array_hist) == self.window_frames:
            self._moments -= self._tail_weight * self._array_hist[0]
        self._array_hist.append(frame)
        self._moments += frame
        xx, yy, xy, b0, b1, b2, cx, cy, cxy = self._moments.tolist()
        gram = ((xx + yy, xy, -xy), (xy, yy, 0.0), (-xy, 0.0, xx))
        self.sigma_min = math.sqrt(max(0.0, np.linalg.eigvalsh(gram)[0]))
        if not self.enable_shear:
            self.g1 = self.g2 = self.g3 = self.crlb_frob = self.crlb_shrinkage = 0.0
            return

        # Eliminate the two uncoupled diagonal entries. The same Schur
        # complement gives tr(diag(2,1,1) @ inv(centered_gram + .05 I)).
        ridge = self.ridge_lambda
        inv_y, inv_x = 1.0 / (yy + ridge), 1.0 / (xx + ridge)
        schur = xx + yy + ridge - xy * xy * (inv_y + inv_x)
        g1 = (b0 - xy * (b1 * inv_y - b2 * inv_x)) / schur
        g2, g3 = (b1 - xy * g1) * inv_y, (b2 + xy * g1) * inv_x
        inv_y, inv_x = 1.0 / (cy + 0.05), 1.0 / (cx + 0.05)
        schur = cx + cy + 0.05 - cxy * cxy * (inv_y + inv_x)
        crlb2 = max(0.02, noise * 0.45) ** 2 * (
            inv_y + inv_x + (2.0 + cxy ** 2 * (inv_y ** 2 + inv_x ** 2)) / schur
        )
        self.crlb_frob = math.sqrt(crlb2)
        gf2 = 2.0 * g1 * g1 + g2 * g2 + g3 * g3
        shrink = max(0.0, gf2 - self.crlb_gamma * crlb2) / (gf2 + 1e-9)
        self.crlb_shrinkage = shrink
        self.g1, self.g2, self.g3 = _sat_frob_div0(shrink * g1, shrink * g2, shrink * g3, self.g_max_s)

    def get_effective_drift(self, bid: str, vref_e: float, vref_n: float, tau_lead: float = 0.40) -> Tuple[float, float]:
        """Return causal drift + kinematic shear lag preview c_hat + G_div0 (tau_lead * v_ref)."""
        bs = self.boats.get(bid)
        if bs is None or not bs.initialized:
            return 0.0, 0.0
        ramp = clamp(bs.age_s / 2.0, 0.0, 1.0)
        ce = bs.chat_e + self.g1 * (tau_lead * vref_e) + self.g2 * (tau_lead * vref_n)
        cn = bs.chat_n + self.g3 * (tau_lead * vref_e) - self.g1 * (tau_lead * vref_n)
        ce, cn = _sat_norm2(ce, cn, self.c_max_mps)
        return ramp * ce, ramp * cn

    def get_boat_drift(self, bid: str) -> Tuple[float, float]:
        bs = self.boats.get(bid)
        if bs is None or not bs.initialized:
            return 0.0, 0.0
        return bs.chat_e, bs.chat_n

    def get_boat_vel(self, bid: str, fallback_e: float, fallback_n: float) -> Tuple[float, float]:
        bs = self.boats.get(bid)
        if bs is None or not bs.initialized:
            return fallback_e, fallback_n
        return bs.vel_e, bs.vel_n


# ---------------------------------------------------------------------------
# Pillar 3: Exact Closed-Form 2D Lexicographic Curvature-Safe Convex QP
# ---------------------------------------------------------------------------

def solve_exact_kkt_2d_box_qp(
    q_raw: Tuple[float, float],
    q_lo: Tuple[float, float],
    q_hi: Tuple[float, float],
    constraints: Sequence[Tuple[float, float, float]],
    w_diag: Tuple[float, float] = (1.0, 1.0),
) -> Tuple[float, float, float]:
    """Exact closed-form 2D lexicographic convex QP:
      Stage 1: s* = min_{q in [lo, hi], s >= 0} s   s.t.  a_j^T q + s >= b_j
      Stage 2: q* = argmin_{q in [lo, hi], A q >= b - s* 1} 0.5 ||q - q_raw||_W^2
    Returns (q0*, q1*, s*). Normals are scaled to unit length so slack is in m/s.
    """
    xlo, ylo = float(q_lo[0]), float(q_lo[1])
    xhi, yhi = float(q_hi[0]), float(q_hi[1])
    if xlo > xhi:
        xm = 0.5 * (xlo + xhi)
        xlo = xhi = xm
    if ylo > yhi:
        ym = 0.5 * (ylo + yhi)
        ylo = yhi = ym

    xr = clamp(float(q_raw[0]), xlo, xhi)
    yr = clamp(float(q_raw[1]), ylo, yhi)
    if not constraints:
        return xr, yr, 0.0

    rows = []
    for a, b, c in constraints:
        length = math.hypot(a, b)
        if length > 1e-12:
            rows.append((a / length, b / length, c / length))
    if all(a * xr + b * yr >= c for a, b, c in rows):
        return xr, yr, 0.0

    wx, wy = w_diag
    if wx <= 0 or wy <= 0:
        raise ValueError("QP weights must be positive")
    x0, y0 = q_raw
    corners = [(x, y) for x in (xlo, xhi) for y in (ylo, yhi)]

    def edge_hits(a: float, b: float, c: float) -> Iterator[Tuple[float, float]]:
        """Intersections with supporting lines of the four sides, including degenerate boxes."""
        if abs(b) > 1e-12:
            for x in (xlo, xhi):
                yield x, (c - a * x) / b
        if abs(a) > 1e-12:
            for y in (ylo, yhi):
                yield (c - b * y) / a, y

    def intersection(a: float, b: float, c: float, d: float, e: float, f: float) -> Iterator[Tuple[float, float]]:
        det = a * e - b * d
        if abs(det) > 1e-12:
            yield (c * e - b * f) / det, (a * f - c * d) / det

    def inside(x: float, y: float) -> bool:
        return xlo - 1e-10 <= x <= xhi + 1e-10 and ylo - 1e-10 <= y <= yhi + 1e-10

    def project(slack: float) -> Optional[Tuple[float, float]]:
        # A weighted projection in 2D has at most two independent active rows.
        shifted = [(a, b, c - slack) for a, b, c in rows]
        candidates = corners + [(xr, yr)]
        for a, b, c in shifted:
            scale = (c - a * x0 - b * y0) / (a * a / wx + b * b / wy)
            candidates.append((x0 + scale * a / wx, y0 + scale * b / wy))
            candidates.extend(edge_hits(a, b, c))
        for first, second in combinations(shifted, 2):
            candidates.extend(intersection(*first, *second))
        best, cost = None, math.inf
        for x, y in candidates:
            if inside(x, y) and all(a * x + b * y >= c - 1e-10 for a, b, c in shifted):
                value = wx * (x - x0) ** 2 + wy * (y - y0) ** 2
                if value < cost:
                    best, cost = (clamp(x, xlo, xhi), clamp(y, ylo, yhi)), value
        return best

    solution = project(0.0)
    if solution is not None:
        return solution[0], solution[1], 0.0

    # Positive minimax slack occurs at a corner, a tie on an edge (including
    # antiparallel rows), or a three-way tie in the interior. Eliminate s.
    vertices = corners.copy()
    for (a, b, c), (d, e, f) in combinations(rows, 2):
        vertices.extend(edge_hits(a - d, b - e, c - f))
    for (a, b, c), (d, e, f), (g, h, i) in combinations(rows, 3):
        vertices.extend(intersection(a - d, b - e, c - f, a - g, b - h, c - i))
    slack, x, y = min((max(c - a * x - b * y for a, b, c in rows), x, y)
                      for x, y in vertices if inside(x, y))
    px, py = project(slack) or (clamp(x, xlo, xhi), clamp(y, ylo, yhi))
    return px, py, slack


@dataclass
class _CurvMem:
    d_m1_e: float = 0.0
    d_m1_n: float = 0.0
    d_m2_e: float = 0.0
    d_m2_n: float = 0.0


class V4ExactKKTVelocitySafetyFilter:
    """Control-rate Exact-KKT 2D Curvature-Safe Projection with Two-Step Persistent Zero-Lock."""

    def __init__(
        self,
        dt: float = 0.10,
        j_max_mps3: float = 6.50,
        d_cap_mps: float = 0.75,
    ) -> None:
        self.dt = float(dt)
        self.j_max = float(j_max_mps3)
        self.d_cap = float(d_cap_mps)
        self._mem: Dict[str, _CurvMem] = {}
        self.curvature_violations: int = 0
        self.active_ticks: int = 0

    def reset(self) -> None:
        self._mem.clear()
        self.curvature_violations = 0
        self.active_ticks = 0

    def has_correction(self, bid: str) -> bool:
        """A projected velocity must not be blended back toward the nominal slot."""
        mem = self._mem.get(bid)
        return bool(mem and (abs(mem.d_m1_e) > 1e-9 or abs(mem.d_m1_n) > 1e-9))

    @staticmethod
    def _brake_1d(dm1: float, dm2: float, L: float) -> float:
        """Exact discrete double-integrator decay back into the zero-lock ball |c|<=L & |d|<=L."""
        c = 2.0 * dm1 - dm2
        if abs(c) <= L and abs(dm1) <= L:
            return 0.0
        # Target velocity to brake dm1 toward 0 within acceleration bound L
        # Optimal discrete stopping speed: sign(-dm1) * min(|dm1|, sqrt(2*L*|dm1|))
        if abs(dm1) <= 1e-12:
            d_des = 0.0
        else:
            v_des = -math.copysign(min(abs(dm1), math.sqrt(2.0 * L * abs(dm1))), dm1)
            d_des = dm1 + v_des
        return clamp(d_des, c - L, c + L)

    @staticmethod
    def _viable_box_1d(dm1: float, dm2: float, L: float, d_cap: float) -> Tuple[float, float]:
        """Theorem 3: Exact necessary & sufficient integer-step discrete viability box subset of [c-L, c+L]."""
        c = 2.0 * dm1 - dm2
        curv_lo, curv_hi = c - L, c + L
        if L <= 0.0:
            return c, c
        rem_pos = max(0.0, d_cap - dm1)
        m_pos = int(math.floor(0.5 * (math.sqrt(1.0 + 8.0 * rem_pos / L) - 1.0)))
        v_max_pos = (rem_pos + 0.5 * L * m_pos * (m_pos + 1)) / (m_pos + 1)

        rem_neg = max(0.0, d_cap + dm1)
        m_neg = int(math.floor(0.5 * (math.sqrt(1.0 + 8.0 * rem_neg / L) - 1.0)))
        v_max_neg = (rem_neg + 0.5 * L * m_neg * (m_neg + 1)) / (m_neg + 1)

        viab_lo = max(-d_cap, dm1 - v_max_neg)
        viab_hi = min(d_cap, dm1 + v_max_pos)
        lo = max(curv_lo, viab_lo)
        hi = min(curv_hi, viab_hi)
        if lo > hi:
            mid = clamp(0.5 * (viab_lo + viab_hi), curv_lo, curv_hi)
            return mid, mid
        return lo, hi

    def filter_velocity(
        self,
        bid: str,
        v_raw: Tuple[float, float],
        max_speed: float,
        barriers: Sequence[Tuple[float, float, float]],
        dt: Optional[float] = None,
    ) -> Tuple[float, float, bool]:
        """Project v_raw onto active linear safety barriers inside exact curvature-reachable box.
        Each barrier is (ux, uy, v_min_out) requiring ux*vx + uy*vy >= v_min_out.
        Returns (vx_app, vy_app, intervened).
        """
        h = self.dt if dt is None else max(0.02, float(dt))
        L = self.j_max * (h * h)
        mem = self._mem.get(bid)
        if mem is None:
            mem = _CurvMem()
            self._mem[bid] = mem

        if not barriers and mem.d_m1_e == mem.d_m2_e == mem.d_m1_n == mem.d_m2_n == 0.0:
            vx, vy = _sat_norm2(*v_raw, max_speed)
            return vx, vy, False

        d_lo_e, d_hi_e = self._viable_box_1d(mem.d_m1_e, mem.d_m2_e, L, self.d_cap)
        d_lo_n, d_hi_n = self._viable_box_1d(mem.d_m1_n, mem.d_m2_n, L, self.d_cap)

        # Test the reachable unwind, then keep *all* half-spaces in the
        # projection: a correction for one contact can activate another.
        d_e = clamp(self._brake_1d(mem.d_m1_e, mem.d_m2_e, L), d_lo_e, d_hi_e)
        d_n = clamp(self._brake_1d(mem.d_m1_n, mem.d_m2_n, L), d_lo_n, d_hi_n)
        intervened = any(
            ux * (v_raw[0] + d_e) + uy * (v_raw[1] + d_n) < vmin - 1e-9
            for ux, uy, vmin in barriers
        )
        if intervened:
            self.active_ticks += 1
            # Map d-box directly to exact applied velocity box [v_raw + d_lo, v_raw + d_hi]
            v_lo = (v_raw[0] + d_lo_e, v_raw[1] + d_lo_n)
            v_hi = (v_raw[0] + d_hi_e, v_raw[1] + d_hi_n)
            vx_opt, vy_opt, _ = solve_exact_kkt_2d_box_qp(v_raw, v_lo, v_hi, barriers)
            d_e = clamp(vx_opt - v_raw[0], d_lo_e, d_hi_e)
            d_n = clamp(vy_opt - v_raw[1], d_lo_n, d_hi_n)

        # Audit exact Level-1 curvature bound before updating history
        curv_e = abs(d_e - 2.0 * mem.d_m1_e + mem.d_m2_e) / (h * h)
        curv_n = abs(d_n - 2.0 * mem.d_m1_n + mem.d_m2_n) / (h * h)
        if curv_e > self.j_max + 1e-6 or curv_n > self.j_max + 1e-6:
            self.curvature_violations += 1

        mem.d_m2_e, mem.d_m2_n = mem.d_m1_e, mem.d_m1_n
        mem.d_m1_e, mem.d_m1_n = d_e, d_n

        vx_app, vy_app = _sat_norm2(v_raw[0] + d_e, v_raw[1] + d_n, max_speed)
        return vx_app, vy_app, intervened


# ---------------------------------------------------------------------------
# Pillar 2: Unified Continuous 2-Knot B-Spline Cooperative MPC (5 Hz Macro)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _response(horizon: int, dt: float, kp: float, tau: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Condense first-order lag and position feedback into a causal linear rollout.

    For either ENU axis, [H,H+2] maps (p0, v0, ref_v + kp*ref_p) to
    positions. The two [H,2] matrices map linear B-spline knots to
    command increments and unsaturated position increments respectively.
    """
    alpha = 1.0 - math.exp(-dt / max(0.15, tau))
    basis = np.eye(horizon + 2)
    p, v = basis[:2]
    response = np.empty((horizon, horizon + 2))
    for k, command in enumerate(basis[2:]):
        v = v + alpha * (command - kp * p - v)
        p = p + dt * v
        response[k] = p
    u = np.linspace(0.0, 1.0, horizon)
    command_basis = kp * np.column_stack((1.0 - u, u))
    return response, command_basis, response[:, 2:] @ command_basis


def _rollout(
    inputs: np.ndarray, response: np.ndarray, drift: np.ndarray, kp: float, speed: float,
) -> np.ndarray:
    """Exact lagged rollout, [B,H+2,2] inputs and [B,2] drift to [B,H,2] ENU.

    The condensed prediction is exact until a speed limit binds. A clipped
    command is an additive input error. Its causal response changes only this
    sample and later ones, so correct the affected suffix in time order.
    """
    plans = response @ inputs
    commands = inputs[:, 2:] - drift[:, None, :]
    commands[:, 0] -= kp * inputs[:, 0]
    commands[:, 1:] -= kp * plans[:, :-1]
    speeds2 = np.einsum("ijk,ijk->ij", commands, commands)
    saturated = speeds2 > speed * speed
    if not saturated.any():
        return plans
    for i in np.flatnonzero(saturated.any(axis=1)):
        for k in range(int(saturated[i].argmax()), plans.shape[1]):
            vx, vy = commands[i, k]
            norm = math.hypot(vx, vy)
            if norm > speed:
                correction = response[k:, k + 2, None] * (commands[i, k] * (speed / norm - 1.0))
                plans[i, k:] += correction
                commands[i, k + 1:] -= kp * correction[:-1]
    return plans


@lru_cache(maxsize=16)
def _edges(polygon: Tuple[Tuple[float, float], ...]) -> Tuple[Tuple[float, float, float], ...]:
    """Unit inward half-spaces nx*x + ny*y >= b of the convex safe polygon."""
    if len(polygon) < 3:
        return ()
    cx, cy = (sum(axis) / len(polygon) for axis in zip(*polygon))
    edges = []
    for (x, y), (ex, ey) in zip(polygon, polygon[1:] + polygon[:1]):
        nx, ny = y - ey, ex - x
        length = math.hypot(nx, ny)
        if length < 1e-9:
            continue
        if (cx - x) * nx + (cy - y) * ny < 0:
            length = -length
        nx, ny = nx / length, ny / length
        edges.append((nx, ny, nx * x + ny * y))
    return tuple(edges)


@lru_cache(maxsize=16)
def _wall_arrays(edges: Tuple[Tuple[float, float, float], ...]) -> Tuple[np.ndarray, np.ndarray]:
    """Return the convex geofence normals [2,E] and supporting offsets [E]."""
    planes = np.asarray(edges).T
    return planes[:2], planes[2]


# Extra hull clearance beyond the configured intrusion margin. Plan with
# more room than the control-rate barrier to absorb lag and GPS scatter.
_PLAN_RESERVE_M = 0.32
_BARRIER_RESERVE_M = 0.21


def _cpa_time(x: float, y: float, vx: float, vy: float, horizon: float) -> float:
    """Time of closest approach for relative ENU position and velocity."""
    return clamp(-(x * vx + y * vy) / max(1e-9, vx * vx + vy * vy), 0.0, horizon)


def _tangent(x: float, y: float, radius: float, side: float) -> Tuple[float, float]:
    """Outward normal to the selected tangent of the collision disc."""
    d = max(math.hypot(x, y), 1e-9)
    radial = min(1.0, radius / d)
    lateral = side * math.sqrt(1.0 - radial * radial)
    return (radial * x - lateral * y) / d, (radial * y + lateral * x) / d


class V4CooperativeBSplineMPC:
    """Condensed two-knot MPC with two Gauss-Seidel sweeps over predicted contacts."""

    def __init__(
        self, horizon_steps: int = 15, dt_macro: float = 0.20, terminal_cpa_s: float = 2.0,
        knot_x_bounds: Tuple[float, float] = (-0.90, 1.10),
        knot_y_bounds: Tuple[float, float] = (-1.85, 1.85),
    ) -> None:
        self.H = max(2, int(horizon_steps))
        self.dt_m = float(dt_macro)
        self.terminal_cpa_s = float(terminal_cpa_s)
        self._times = np.arange(1, self.H + 1)[:, None] * self.dt_m
        self._lo, self._hi = np.array([knot_x_bounds, knot_y_bounds]).T
        self.knots: Dict[str, np.ndarray] = {}
        self.last_plans: Dict[str, np.ndarray] = {}
        self.sides: Dict[str, float] = {}

    def reset(self) -> None:
        self.knots.clear()
        self.last_plans.clear()
        self.sides.clear()

    def _encounter(
        self, bid: str, relative: np.ndarray, forecast: np.ndarray, radius: float,
        starboard_bias: float, tau: float,
    ) -> Optional[Tuple[Tuple[float, float], float]]:
        """Choose a tangent from relative positions [2] and [H,2], with terminal CPA."""
        x, y = relative
        d = math.hypot(x, y)
        distances = np.einsum("ij,ij->i", forecast, forecast)
        k = int(distances.argmin())
        dx, dy = forecast[k]
        rx, ry = forecast[-1]
        vx, vy = (forecast[-1] - forecast[-2]) / self.dt_m
        extra = _cpa_time(rx, ry, vx, vy, self.terminal_cpa_s)
        if (rx + vx * extra) ** 2 + (ry + vy * extra) ** 2 < distances[k]:
            dx, dy = rx + vx * extra, ry + vy * extra
            k = self.H - 1
        else:
            extra = 0.0
        if math.hypot(dx, dy) > radius + 0.30 or (k == 0 and dx * x + dy * y > d * d):
            self.sides.pop(bid, None)
            return None

        # The signed transverse miss selects one tangent. Only commit inside
        # the rollout, then hold the side until the contact opens or clears.
        side = self.sides.get(bid)
        if side is None:
            miss = (x * dy - y * dx) / max(d, 1e-9)
            side = 1.0 if miss >= -0.25 * starboard_bias else -1.0
            if k < self.H - 1:
                self.sides[bid] = side
        # A turning contact quickly invalidates a terminal constant-velocity
        # forecast. Fade that extrapolation over the measured response time.
        weight = math.exp(-extra / tau) * (1.0 - extra / max(1e-9, self.terminal_cpa_s))
        return _tangent(x, y, radius, side), weight

    def solve_fleet(
        self,
        boat_ids: Sequence[str],
        states: Dict[str, BoatState],
        estimator: V4SpatialArrayDriftEstimator,
        ref_horizon: Dict[str, Tuple[np.ndarray, np.ndarray]],
        geofence: Optional[GeofenceManager],
        buoys: Sequence[Dict[str, float]],
        kp_pos: float,
        max_speed: float,
        speed_tau_s: float,
        inter_safe_d: float,
        intr_margin: float,
        starboard_bias: float,
        avoid_intruder: bool,
        drift_ff_gain: float = 0.50,
    ) -> Dict[str, np.ndarray]:
        """Predict [boats,H,2] and project [boats,2,2] knots using the rollout Jacobian."""
        response, basis, jac = _response(self.H, self.dt_m, kp_pos, speed_tau_s)
        n = len(boat_ids)
        inputs = np.empty((n, self.H + 2, 2))
        knots = np.zeros((n, 2, 2))
        drift = np.empty((n, 2))
        hulls = []
        for i, bid in enumerate(boat_ids):
            st = states[bid]
            hulls.append(st.hull_radius_m)
            inputs[i, 0] = st.east_m, st.north_m
            inputs[i, 1] = estimator.get_boat_vel(bid, st.vx_mps, st.vy_mps)
            xy, velocity = ref_horizon[bid]
            drift[i] = estimator.get_effective_drift(bid, *velocity[0])
            inputs[i, 2:] = velocity + kp_pos * xy + (1.0 - drift_ff_gain) * drift[i]
            if bid in self.knots:
                knots[i] = self.knots[bid].reshape(2, 2)
        nominal = _rollout(inputs, response, drift, kp_pos, max_speed)
        knots *= 0.55
        knots[np.abs(knots).max(axis=(1, 2)) < 0.01] = 0.0
        plans = nominal.copy()

        def update_plan(i: int) -> None:
            shifted = inputs[i:i + 1].copy()
            shifted[0, 2:] += basis @ knots[i]
            plans[i] = _rollout(shifted, response, drift[i:i + 1], kp_pos, max_speed)[0]

        if knots.any():
            for i in np.flatnonzero(knots.any(axis=(1, 2))):
                update_plan(i)
        edges = _edges(tuple(geofence.safe_polygon)) if geofence and geofence.enabled else ()
        intr = states.get("usv3") if avoid_intruder else None
        contacts = []
        if intr and intr.connected:
            path = (intr.east_m, intr.north_m) + self._times * estimator.intr_vel
            preview = self.H * self.dt_m + self.terminal_cpa_s
            intr_speed = math.hypot(*estimator.intr_vel)
            for i, bid in enumerate(boat_ids):
                radius = hulls[i] + intr.hull_radius_m + intr_margin + _PLAN_RESERVE_M
                # Lag is a convex combination of current and commanded velocity.
                # Skip a distant contact only if even maximal closure cannot reach it.
                speed = max(math.hypot(*inputs[i, 1]), max_speed + math.hypot(*drift[i]))
                relative = inputs[i, 0] - (intr.east_m, intr.north_m)
                if math.hypot(*relative) > radius + 0.30 + preview * (speed + intr_speed):
                    self.sides.pop(bid, None)
                    continue
                contact = self._encounter(bid, relative, nominal[i] - path, radius, starboard_bias, speed_tau_s)
                if contact is not None:
                    normal, weight = contact
                    contacts.append((i, normal, radius, weight))
        else:
            self.sides.clear()

        # A scalar clearance deficit g has gradient J[k] outer n. Project
        # in knot space with a smoothness prior coupling near and far offsets.
        def push(i: int, k: int, nx: float, ny: float, gap: float) -> None:
            nonlocal changed
            if gap <= 0.0:
                return
            changed = True
            a, b = jac[k]
            u, v = a + 0.65 * b, b + 0.65 * a
            scale = gap / (a * u + b * v + 0.05)
            knots[i, 0, 0] += scale * u * nx
            knots[i, 0, 1] += scale * u * ny
            knots[i, 1, 0] += scale * v * nx
            knots[i, 1, 1] += scale * v * ny
            np.clip(knots[i], self._lo, self._hi, out=knots[i])
            update_plan(i)

        if edges:
            normals, limits = _wall_arrays(edges)
            wall_bounds = limits + np.asarray(hulls)[:, None] + 0.05
        for _ in range(2):
            changed = False
            for i, normal, radius, weight in contacts:
                gaps = (plans[i] - path) @ normal
                k = int(gaps.argmin())
                push(i, k, *normal, (radius - gaps[k]) * weight)
            for i, j in combinations(range(n), 2):
                delta = plans[i] - plans[j]
                k = int(np.einsum("ij,ij->i", delta, delta).argmin())
                x, y = delta[k]
                d = max(1e-9, math.hypot(x, y))
                gap = max(inter_safe_d, hulls[i] + hulls[j]) + 0.35 - d
                if gap > 0:
                    push(i, k, x / d, y / d, 0.5 * gap)
                    push(j, k, -x / d, -y / d, 0.5 * gap)
            for buoy in buoys:
                delta = plans - (buoy["x"], buoy["y"])
                for i, k in enumerate(np.einsum("ijk,ijk->ij", delta, delta).argmin(axis=1)):
                    x, y = delta[i, k]
                    d = max(1e-9, math.hypot(x, y))
                    gap = hulls[i] + buoy["radius_m"] + buoy["safety_buffer_m"] + 0.55 - d
                    push(i, k, x / d, y / d, gap)
            if edges:
                # Signed inward distances [boats,H,edges] for the whole fleet.
                distances = plans @ normals
                violations = wall_bounds - distances.min(axis=1)
                for i, edge in zip(*np.nonzero(violations > 0.0)):
                    nx, ny, _limit = edges[edge]
                    k = int(distances[i, :, edge].argmin())
                    push(i, k, nx, ny, violations[i, edge])
            if not changed:
                break

        self.knots = {bid: knots[i].ravel() for i, bid in enumerate(boat_ids)}
        self.last_plans = dict(zip(boat_ids, plans))
        return self.knots


# ---------------------------------------------------------------------------
# Unified Facade Plugged Directly into FormationController
# ---------------------------------------------------------------------------

class V4OnlineFormationController:
    """Drop-in Three-Pillar v4 online closed-loop engine for the 4-USV real/sim GCS."""

    def __init__(self, speed_tau_s: float = 0.45, control_hz: float = 10.0) -> None:
        self.dt_ctrl = 1.0 / max(2.0, float(control_hz))
        self.estimator = V4SpatialArrayDriftEstimator(speed_tau_s=speed_tau_s)
        self.mpc = V4CooperativeBSplineMPC(horizon_steps=15, dt_macro=0.20, terminal_cpa_s=2.0)
        self.safety_filter = V4ExactKKTVelocitySafetyFilter(dt=self.dt_ctrl, j_max_mps3=6.50, d_cap_mps=0.75)
        self._tick_count: int = 0
        self._macro_stride = max(1, round(self.mpc.dt_m / self.dt_ctrl))
        self._last_cmd_vel: Dict[str, Tuple[float, float]] = {}
        self._cached_knots: Dict[str, np.ndarray] = {}
        self.last_solve_ms: float = 0.0
        self.last_intervened: bool = False

    def reset(self) -> None:
        self.estimator.reset()
        self.mpc.reset()
        self.safety_filter.reset()
        self._tick_count = 0
        self._last_cmd_vel.clear()
        self._cached_knots.clear()
        self.last_solve_ms = 0.0
        self.last_intervened = False

    def step_fleet(
        self,
        dt: float,
        sim_time_s: float,
        healthy_boats: Sequence[str],
        states: Dict[str, BoatState],
        refs: Dict[str, Dict[str, float]],
        sample_ref_fn: Callable[[str, float], Dict[str, float]],
        duration_s: float,
        geofence: Optional[GeofenceManager],
        buoys: Sequence[Dict[str, float]],
        kp_pos: float,
        max_speed: float,
        inter_safe_d: float,
        intr_margin: float,
        starboard_bias: float,
        avoid_intruder: bool,
        drift_ff_gain: float = 0.50,
    ) -> Dict[str, Tuple[float, float, float, float]]:
        """Execute all three v4 pillars synchronously for all healthy formation boats.
        Returns {bid: (vx_app, vy_app, ox_now, oy_now)}.
        """
        t0 = time.perf_counter()
        active_ids = [b for b in healthy_boats if b in states and b in refs and states[b].connected]
        if not active_ids:
            self.last_solve_ms = 0.0
            return {}

        # Pillar 1: control-rate pure-GPS drift & multi-vessel spatial-array shear update
        self.estimator.update(dt, active_ids, states, self._last_cmd_vel)

        # Pillar 2: 5 Hz dual-rate unified continuous 2-knot B-spline cooperative MPC
        if self._tick_count % self._macro_stride == 0 or self._cached_knots.keys() != set(active_ids):
            H = self.mpc.H
            dt_m = self.mpc.dt_m
            ref_horizon: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            times = [min(duration_s, sim_time_s + k * dt_m) for k in range(1, H + 1)]
            for bid in active_ids:
                samples = (sample_ref_fn(bid, t) for t in times)
                track = np.array([(r["x"], r["y"], r["vx"], r["vy"]) for r in samples], dtype=float)
                ref_horizon[bid] = (track[:, :2], track[:, 2:])
            self._cached_knots = self.mpc.solve_fleet(
                boat_ids=active_ids,
                states=states,
                estimator=self.estimator,
                ref_horizon=ref_horizon,
                geofence=geofence,
                buoys=buoys,
                kp_pos=kp_pos,
                max_speed=max_speed,
                speed_tau_s=self.estimator.speed_tau_s,
                inter_safe_d=inter_safe_d,
                intr_margin=intr_margin,
                starboard_bias=starboard_bias,
                avoid_intruder=avoid_intruder,
                drift_ff_gain=drift_ff_gain,
            )

        self._tick_count += 1

        # Compute raw velocity command (drift feedforward + near B-spline knot)
        # followed by Pillar 3 exact-KKT 2D curvature-safe projection
        out: Dict[str, Tuple[float, float, float, float]] = {}
        any_intervened = False
        edges = _edges(tuple(geofence.safe_polygon)) if geofence and geofence.enabled else ()
        for bid in active_ids:
            st = states[bid]
            rf = refs[bid]
            ox, oy = map(float, self._cached_knots[bid][:2])
            ce, cn = self.estimator.get_effective_drift(bid, rf["vx"], rf["vy"])
            vx_raw, vy_raw = _sat_norm2(
                rf["vx"] + kp_pos * (rf["x"] + ox - st.east_m) - drift_ff_gain * ce,
                rf["vy"] + kp_pos * (rf["y"] + oy - st.north_m) - drift_ff_gain * cn,
                max_speed,
            )

            barriers: List[Tuple[float, float, float]] = []
            if avoid_intruder and "usv3" in states and states["usv3"].connected and bid != "usv3":
                ist = states["usv3"]
                rx = st.east_m - ist.east_m
                ry = st.north_m - ist.north_m
                d = math.hypot(rx, ry)
                safe_r = st.hull_radius_m + ist.hull_radius_m + intr_margin + _BARRIER_RESERVE_M
                ivx, ivy = self.estimator.intr_vel
                vx, vy = vx_raw - ivx, vy_raw - ivy
                t = _cpa_time(rx, ry, vx, vy, 2.5)
                if d > 1e-6 and math.hypot(rx + vx * t, ry + vy * t) < safe_r:
                    side = self.mpc.sides.get(bid, math.copysign(1.0, rx * vy - ry * vx))
                    nx, ny = _tangent(rx, ry, safe_r, side)
                    barriers.append((nx, ny, nx * ivx + ny * ivy + max(0.0, safe_r - d)))
            for nx, ny, b in edges:
                remaining = nx * st.east_m + ny * st.north_m - b
                if remaining < 0.90:
                    barriers.append((nx, ny, 1.05 * (st.hull_radius_m + 0.05 - remaining)))

            for oid in active_ids:
                if oid == bid:
                    continue
                ost = states[oid]
                rx = st.east_m - ost.east_m
                ry = st.north_m - ost.north_m
                d = math.hypot(rx, ry)
                if 1e-3 < d < inter_safe_d + 0.55:
                    ux, uy = rx / d, ry / d
                    ovx, ovy = self.estimator.get_boat_vel(oid, ost.vx_mps, ost.vy_mps)
                    vmin_out = 0.5 * (ux * ovx + uy * ovy) + 1.15 * max(0.0, (inter_safe_d + 0.35) - d)
                    barriers.append((ux, uy, vmin_out))

            for b in buoys:
                rx = st.east_m - float(b["x"])
                ry = st.north_m - float(b["y"])
                d = math.hypot(rx, ry)
                safe_b = float(b["radius_m"]) + float(b["safety_buffer_m"]) + float(st.hull_radius_m) + 0.30
                if 1e-3 < d < safe_b + 0.45:
                    ux, uy = rx / d, ry / d
                    barriers.append((ux, uy, 0.95 * max(0.0, (safe_b + 0.20) - d)))

            vx_app, vy_app, inter = self.safety_filter.filter_velocity(bid, (vx_raw, vy_raw), max_speed, barriers, dt=dt)
            any_intervened = any_intervened or inter
            self._last_cmd_vel[bid] = (vx_app, vy_app)
            out[bid] = (vx_app, vy_app, ox, oy)

        self.last_intervened = any_intervened
        self.last_solve_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def shadow_update(
        self,
        dt: float,
        healthy_boats: Sequence[str],
        states: Dict[str, BoatState],
        dispatched_vel: Dict[str, Tuple[float, float]],
    ) -> None:
        """Run Pillar-1 spatial-array estimator in shadow mode during classic baseline runs."""
        active_ids = [b for b in healthy_boats if b in states and states[b].connected]
        if active_ids:
            self.estimator.update(dt, active_ids, states, dispatched_vel)

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "solve_ms": round(self.last_solve_ms, 2),
            "sigma_min": round(self.estimator.sigma_min, 3),
            "crlb_frob": round(self.estimator.crlb_frob, 4),
            "crlb_shrinkage": round(self.estimator.crlb_shrinkage, 3),
            "G_div0": [round(self.estimator.g1, 4), round(self.estimator.g2, 4), round(self.estimator.g3, 4)],
            "curv_violations": int(self.safety_filter.curvature_violations),
            "p3_active_ticks": int(self.safety_filter.active_ticks),
            "intervened": bool(self.last_intervened),
            "drifts": {
                bid: [round(bs.chat_e, 3), round(bs.chat_n, 3)]
                for bid, bs in self.estimator.boats.items()
                if bs.initialized
            },
        }
