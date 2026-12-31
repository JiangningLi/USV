"""单船示教电子围栏、安全内缩多边形与编队轨迹自动适配工具。"""
import csv
import io
import json
import math
import os
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.geo import latlon_to_enu, point_to_segment_dist, rotate_2d

Point2D = Tuple[float, float]


def _cross(o: Point2D, a: Point2D, b: Point2D) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def polygon_area(poly: Sequence[Point2D]) -> float:
    """有符号面积（逆时针为正）。"""
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def ensure_ccw(poly: Sequence[Point2D]) -> List[Point2D]:
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if len(pts) >= 3 and polygon_area(pts) < 0:
        pts.reverse()
    return pts


def convex_hull(points: Sequence[Point2D]) -> List[Point2D]:
    """Andrew 单调链凸包，返回逆时针顶点列表。"""
    pts = sorted(set((round(float(p[0]), 4), round(float(p[1]), 4)) for p in points))
    if len(pts) <= 2:
        return list(pts)
    lower: List[Point2D] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Point2D] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _clip_polygon_halfplane(
    poly: Sequence[Point2D], ax: float, ay: float, nx: float, ny: float
) -> List[Point2D]:
    """保留满足 (P - A) · N >= 0 的多边形部分（Sutherland-Hodgman）。"""
    if not poly:
        return []
    out: List[Point2D] = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = (p1[0] - ax) * nx + (p1[1] - ay) * ny
        d2 = (p2[0] - ax) * nx + (p2[1] - ay) * ny
        in1 = d1 >= -1e-9
        in2 = d2 >= -1e-9
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            denom = d1 - d2
            if abs(denom) > 1e-12:
                t = d1 / denom
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
        elif not in1 and in2:
            denom = d1 - d2
            if abs(denom) > 1e-12:
                t = d1 / denom
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            out.append(p2)
    return out


def inset_convex_polygon(poly: Sequence[Point2D], margin_m: float) -> List[Point2D]:
    """对逆时针凸多边形精确向内收缩 margin_m 米。"""
    ccw = ensure_ccw(poly)
    if len(ccw) < 3 or margin_m <= 1e-6:
        return ccw
    clipped = list(ccw)
    n = len(ccw)
    for i in range(n):
        x1, y1 = ccw[i]
        x2, y2 = ccw[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        elen = math.hypot(dx, dy)
        if elen < 1e-6:
            continue
        # 逆时针多边形的向内单位法向量为 (-dy/L, dx/L)
        nx, ny = -dy / elen, dx / elen
        ax, ay = x1 + nx * margin_m, y1 + ny * margin_m
        clipped = _clip_polygon_halfplane(clipped, ax, ay, nx, ny)
        if len(clipped) < 3:
            return []
    return clipped


def point_in_polygon(e: float, n: float, poly: Sequence[Point2D]) -> bool:
    """射线法判定点是否在多边形内（含边界）。"""
    m = len(poly)
    if m < 3:
        return True
    for i in range(m):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % m]
        if point_to_segment_dist(e, n, x1, y1, x2, y2) <= 1e-6:
            return True
    inside = False
    j = m - 1
    for i in range(m):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > n) != (yj > n)) and (
            e < (xj - xi) * (n - yi) / ((yj - yi) + 1e-15) + xi
        ):
            inside = not inside
        j = i
    return inside


def signed_distance_to_polygon(e: float, n: float, poly: Sequence[Point2D]) -> float:
    """点到多边形边界的有符号距离（内部为正，外部为负）。"""
    m = len(poly)
    if m < 3:
        return 999.0
    min_d = min(
        point_to_segment_dist(e, n, poly[i][0], poly[i][1], poly[(i + 1) % m][0], poly[(i + 1) % m][1])
        for i in range(m)
    )
    return min_d if point_in_polygon(e, n, poly) else -min_d


def polygon_centroid(poly: Sequence[Point2D]) -> Point2D:
    if not poly:
        return 0.0, 0.0
    n = len(poly)
    area = polygon_area(poly)
    if abs(area) < 1e-6:
        return sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        f = x1 * y2 - x2 * y1
        cx += (x1 + x2) * f
        cy += (y1 + y2) * f
    return cx / (6.0 * area), cy / (6.0 * area)


class NonconvexCorridor:
    """Ordered simple polygon with a Euclidean disk inset, including reflex corners.

    Query the signed distance directly so narrow necks may close or split the
    safe region without constructing a convex hull or an invalid offset polygon.
    """
    def __init__(self, vertices: Sequence[Point2D], margin_m: float = 0.5):
        points = list(vertices)
        if points and points[-1] == points[0]:
            points.pop()
        if (len(points) < 3 or not math.isfinite(margin_m) or margin_m < 0
                or not all(math.isfinite(v) for p in points for v in p)
                or abs(polygon_area(points)) < 1e-9):
            raise ValueError("invalid corridor")
        self.raw_polygon = ensure_ccw(points)
        self.margin_m = margin_m

    def check_point(self, e: float, n: float, use_safe: bool = True) -> Tuple[bool, float]:
        d = signed_distance_to_polygon(e, n, self.raw_polygon) - (self.margin_m if use_safe else 0.)
        return d >= 0., d

    def contains_segment(self, start: Point2D, end: Point2D) -> bool:
        """Check both endpoints and every edge, including an intervening notch."""
        if not self.check_point(*start)[0] or not self.check_point(*end)[0]:
            return False
        for a, b in zip(self.raw_polygon, self.raw_polygon[1:]+self.raw_polygon[:1]):
            if (_cross(start, end, a)*_cross(start, end, b) < 0 and
                    _cross(a, b, start)*_cross(a, b, end) < 0):
                return False
            if min(point_to_segment_dist(*p, *start, *end) for p in (a, b)) < self.margin_m:
                return False
        return True


class GeofenceManager:
    """管理电子围栏（支持单船跑圈示教、导入历史轨迹、手绘多边形、矩形生成与一键自动适配）。"""

    def __init__(self, default_margin_m: float = 1.5):
        self.alignment = {}
        self.enabled: bool = False
        self.margin_m: float = float(default_margin_m)
        self.source: str = "none"
        self.raw_polygon: List[Point2D] = []
        self.safe_polygon: List[Point2D] = []

        # 单船示教模式状态
        self.teaching: bool = False
        self.teaching_boat_id: str = "usv0"
        self.teaching_samples: List[Point2D] = []

    def _rebuild_safe(self) -> None:
        if len(self.raw_polygon) < 3:
            self.safe_polygon = []
            return
        hull = convex_hull(self.raw_polygon)
        if len(hull) < 3:
            self.safe_polygon = []
            return
        self.raw_polygon = ensure_ccw(hull)
        inset = inset_convex_polygon(self.raw_polygon, self.margin_m)
        if len(inset) < 3 or abs(polygon_area(inset)) < 1e-6:
            raise ValueError("安全边距过大，内侧已无可用水域")
        self.safe_polygon = inset

    def clear(self) -> None:
        self.enabled = False
        self.source = "none"
        self.raw_polygon = []
        self.safe_polygon = []
        self.teaching = False
        self.teaching_samples = []

    def set_enabled(self, enabled: bool) -> None:
        if enabled and len(self.raw_polygon) < 3:
            raise ValueError("尚未建立有效电子围栏，请先单船示教或生成围栏")
        self.enabled = bool(enabled)

    def set_margin(self, margin_m: float) -> None:
        if not math.isfinite(float(margin_m)):
            raise ValueError("安全边距无效")
        self.margin_m = max(0.0, float(margin_m))
        if len(self.raw_polygon) >= 3:
            self._rebuild_safe()

    def start_teaching(self, boat_id: str = "usv0") -> None:
        self.teaching = True
        self.teaching_boat_id = boat_id
        self.teaching_samples = []

    def add_teaching_sample(self, e: float, n: float) -> None:
        if not self.teaching:
            return
        if not self.teaching_samples:
            self.teaching_samples.append((float(e), float(n)))
            return
        last_e, last_n = self.teaching_samples[-1]
        if math.hypot(e - last_e, n - last_n) >= 0.4:
            self.teaching_samples.append((float(e), float(n)))

    def cancel_teaching(self) -> None:
        self.teaching = False
        self.teaching_samples = []

    def finish_teaching(self, margin_m: Optional[float] = None) -> Dict[str, Any]:
        if not self.teaching:
            raise ValueError("当前未处于单船示教电子围栏状态")
        pts = list(self.teaching_samples)
        self.teaching = False
        if len(pts) < 3:
            raise ValueError(f"示教采样点不足（当前 {len(pts)} 个，需至少 3 个围成区域）")
        hull = convex_hull(pts)
        area = abs(polygon_area(hull))
        if len(hull) < 3 or area < 15.0:
            raise ValueError(f"示教围成的面积过小（{area:.1f} m²），请沿水域四周绕行更大范围")
        if margin_m is not None:
            self.margin_m = max(0.0, float(margin_m))
        self.raw_polygon = hull
        self._rebuild_safe()
        self.enabled = True
        self.source = f"single_boat_teach:{self.teaching_boat_id}"
        return self.to_dict()

    def set_from_polygon(
        self,
        points: Sequence[Sequence[float]],
        margin_m: Optional[float] = None,
        source: str = "custom_polygon",
    ) -> Dict[str, Any]:
        pts = [(float(p[0]), float(p[1])) for p in points]
        if margin_m is not None and not math.isfinite(float(margin_m)):
            raise ValueError("安全边距无效")
        if any(not math.isfinite(v) for pt in pts for v in pt):
            raise ValueError("坐标必须为有限数值")
        if len(pts) < 3:
            raise ValueError("多边形至少需要 3 个顶点")
        hull = convex_hull(pts)
        area = abs(polygon_area(hull))
        if len(hull) < 3 or area < 10.0:
            raise ValueError("多边形面积过小，无法作为电子围栏")
        if margin_m is not None:
            self.margin_m = max(0.0, float(margin_m))
        self.raw_polygon = hull
        self._rebuild_safe()
        self.enabled = True
        self.source = source
        return self.to_dict()

    def set_from_rectangle(
        self,
        center_e: float,
        center_n: float,
        width_m: float,
        height_m: float,
        angle_deg: float = 0.0,
        margin_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        hw = max(1.5, float(width_m) / 2.0)
        hh = max(1.5, float(height_m) / 2.0)
        rad = math.radians(angle_deg)
        corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        pts = []
        for x, y in corners:
            rx, ry = rotate_2d(x, y, rad)
            pts.append((center_e + rx, center_n + ry))
        return self.set_from_polygon(pts, margin_m=margin_m, source="rectangle_preset")

    def set_from_csv_text(
        self,
        csv_text: str,
        origin_lat: float,
        origin_lon: float,
        margin_m: Optional[float] = None,
        source: str = "imported_csv",
    ) -> Dict[str, Any]:
        """从单船录制的 CSV（支持 lat/lon 或 east/north 或 x/y）生成电子围栏。"""
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        if not reader.fieldnames:
            raise ValueError("CSV 缺少表头")
        fields = {f.strip().lower(): f for f in reader.fieldnames if f}
        pts: List[Point2D] = []
        for row in reader:
            try:
                if "lat" in fields and "lon" in fields:
                    lat = float(row[fields["lat"]])
                    lon = float(row[fields["lon"]])
                    if abs(lat) > 0.1 and abs(lon) > 0.1:
                        pts.append(latlon_to_enu(lat, lon, origin_lat, origin_lon))
                elif "east_m" in fields and "north_m" in fields:
                    pts.append((float(row[fields["east_m"]]), float(row[fields["north_m"]])))
                elif "east" in fields and "north" in fields:
                    pts.append((float(row[fields["east"]]), float(row[fields["north"]])))
                elif "x" in fields and "y" in fields:
                    pts.append((float(row[fields["x"]]), float(row[fields["y"]])))
                elif "usv0_x_m" in fields and "usv0_y_m" in fields:
                    pts.append((float(row[fields["usv0_x_m"]]), float(row[fields["usv0_y_m"]])))
            except (ValueError, TypeError):
                continue
        if len(pts) < 3:
            raise ValueError("未能从 CSV 中解析出至少 3 个有效坐标点")
        return self.set_from_polygon(pts, margin_m=margin_m, source=source)

    def active_polygon(self, use_safe: bool = True) -> List[Point2D]:
        if use_safe and len(self.safe_polygon) >= 3:
            return self.safe_polygon
        return self.raw_polygon

    def check_point(self, e: float, n: float, use_safe: bool = True) -> Tuple[bool, float]:
        """返回 (是否在围栏内, 有符号安全距离 m)。围栏未启用时恒为 True。"""
        poly = self.active_polygon(use_safe=use_safe)
        if not self.enabled or len(poly) < 3:
            return True, 999.0
        dist = signed_distance_to_polygon(e, n, poly)
        return dist >= 0.0, dist

    def forward_target(self, start: Point2D, target: Point2D) -> Point2D:
        """Intersect a forward segment with convex inner half-planes. Never reverse."""
        if not self.enabled:
            return target
        if not self.check_point(*start)[0]:
            return start
        fraction = 1.
        poly = self.safe_polygon
        for a, b in zip(poly, poly[1:]+poly[:1]):
            d0, d1 = _cross(a, b, start), _cross(a, b, target)
            if d1 < 0 and d0 > d1:
                fraction = min(fraction, max(0., d0/(d0-d1)-1e-9))
        return (start[0]+fraction*(target[0]-start[0]), start[1]+fraction*(target[1]-start[1]))

    def constrain_target(self, e: float, n: float) -> Point2D:
        """软纠偏后仍越界时，沿凸围栏质心到目标的线段截取内侧点。"""
        if not (math.isfinite(e) and math.isfinite(n)):
            raise ValueError("控制目标坐标无效")
        if self.check_point(e, n)[0]:
            return e, n
        x, y = polygon_centroid(self.safe_polygon)
        for _ in range(20):
            mid = ((x + e) / 2, (y + n) / 2)
            if self.check_point(*mid)[0]:
                x, y = mid
            else:
                e, n = mid
        return x, y

    def validate_points(self, points: Sequence[Point2D], use_safe: bool = True) -> Dict[str, Any]:
        poly = self.active_polygon(use_safe=use_safe)
        if not points:
            return {
                "enabled": self.enabled,
                "valid": True,
                "num_outside": 0,
                "total_points": 0,
                "min_clearance_m": 999.0,
            }
        if not self.enabled or len(poly) < 3:
            return {
                "enabled": False,
                "valid": True,
                "num_outside": 0,
                "total_points": len(points),
                "min_clearance_m": 999.0,
            }
        min_d = 999.0
        outside = 0
        for e, n in points:
            if not (math.isfinite(e) and math.isfinite(n)):
                raise ValueError("轨迹坐标无效")
            d = signed_distance_to_polygon(e, n, poly)
            if d < min_d:
                min_d = d
            if d < 0.0:
                outside += 1
        return {
            "enabled": True,
            "valid": outside == 0,
            "num_outside": outside,
            "total_points": len(points),
            "min_clearance_m": round(min_d, 3),
        }

    def auto_fit_transform(
        self,
        raw_points: Sequence[Point2D],
        allow_rotate: bool = True,
        allow_scale: bool = True,
        max_scale: float = 1.0,
        fill_ratio: float = 0.94,
    ) -> Dict[str, Any]:
        """
        计算最优 (offset_e_m, offset_n_m, rotation_deg, length_scale)，
        使 raw_points 经旋转、缩放、平移后 100% 严格落入电子围栏安全区内，
        并尽量保留原始轨迹尺寸与比例。
        变换定义：P' = R(rot) * (scale * (P - P_center)) + P_center + (offset_e, offset_n)
        为与 MissionTransform 兼容（以轨迹原点 (0,0) 变换再平移）：
        P' = R(rot) * (scale * P) + (offset_e, offset_n)
        """
        poly = self.active_polygon(use_safe=True)
        if len(poly) < 3:
            raise ValueError("尚未建立电子围栏，请先用单船跑圈示教或生成围栏")
        if len(raw_points) < 2:
            raise ValueError("当前轨迹点数不足，无法自动适配")

        # 用轨迹点凸包加速判定（所有点在凸多边形内 <=> 凸包顶点在凸多边形内）
        traj_hull = convex_hull(raw_points)
        if len(traj_hull) < 2:
            traj_hull = list(raw_points)

        cx_p, cy_p = polygon_centroid(poly)
        # 候选平移基准点：安全围栏质心 + 包围盒中心 + 若干微调网格
        xs_f = [p[0] for p in poly]
        ys_f = [p[1] for p in poly]
        bx_f = 0.5 * (min(xs_f) + max(xs_f))
        by_f = 0.5 * (min(ys_f) + max(ys_f))
        span_x = max(xs_f) - min(xs_f)
        span_y = max(ys_f) - min(ys_f)

        # 计算轨迹的几何中心
        tx_mid = 0.5 * (min(p[0] for p in traj_hull) + max(p[0] for p in traj_hull))
        ty_mid = 0.5 * (min(p[1] for p in traj_hull) + max(p[1] for p in traj_hull))

        # 候选角度：若允许旋转，尝试 0..175 每 5° + 围栏各边方向
        if allow_rotate:
            angles = list(range(0, 180, 5))
            for i in range(len(poly)):
                x1, y1 = poly[i]
                x2, y2 = poly[(i + 1) % len(poly)]
                ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
                angles.append(round(ang, 1))
            angles = sorted(set(angles))
        else:
            angles = [0.0]

        def _fits(scale: float, ang_rad: float, target_cx: float, target_cy: float) -> Tuple[bool, float, float]:
            # 先算旋转缩放后的几何中心，再平移到 (target_cx, target_cy)
            rmx, rmy = rotate_2d(tx_mid * scale, ty_mid * scale, ang_rad)
            off_e = target_cx - rmx
            off_n = target_cy - rmy
            for px, py in traj_hull:
                rx, ry = rotate_2d(px * scale, py * scale, ang_rad)
                if not point_in_polygon(rx + off_e, ry + off_n, poly):
                    return False, off_e, off_n
            return True, off_e, off_n

        # 构造多个围栏内锚点，应对非对称多边形
        anchors = [(cx_p, cy_p), (bx_f, by_f)]
        for dx in (-0.18, 0.0, 0.18):
            for dy in (-0.18, 0.0, 0.18):
                ax = cx_p + dx * span_x
                ay = cy_p + dy * span_y
                if point_in_polygon(ax, ay, poly):
                    anchors.append((ax, ay))

        def _min_clearance(scale: float, ang_rad: float, off_e: float, off_n: float) -> float:
            mc = 1e9
            for px, py in traj_hull:
                rx, ry = rotate_2d(px * scale, py * scale, ang_rad)
                ok_p, d_p = self.check_point(rx + off_e, ry + off_n, use_safe=True)
                if not ok_p:
                    return -1e9
                if d_p < mc:
                    mc = d_p
            return mc

        best = None  # (scale, clearance, rot_deg, off_e, off_n)
        for ang_deg in angles:
            ang_rad = math.radians(ang_deg)
            for ax, ay in anchors:
                if not allow_scale:
                    ok, oe, on = _fits(1.0, ang_rad, ax, ay)
                    if ok:
                        clr = _min_clearance(1.0, ang_rad, oe, on)
                        if best is None or clr > best[1] + 1e-4:
                            best = (1.0, clr, ang_deg, oe, on)
                    continue

                # 二分搜索该角度与锚点下的最大可行缩放比例（上限 max_scale=1.0 时优先挑安全余量最大的姿态）
                lo, hi = 0.05, max_scale
                ok_lo, oe_lo, on_lo = _fits(lo, ang_rad, ax, ay)
                if not ok_lo:
                    continue
                ok_hi, oe_hi, on_hi = _fits(hi, ang_rad, ax, ay)
                if ok_hi:
                    cand_s, cand_oe, cand_on = hi, oe_hi, on_hi
                else:
                    cand_s, cand_oe, cand_on = lo, oe_lo, on_lo
                    for _ in range(14):
                        mid = 0.5 * (lo + hi)
                        ok_m, oe_m, on_m = _fits(mid, ang_rad, ax, ay)
                        if ok_m:
                            lo = mid
                            cand_s, cand_oe, cand_on = mid, oe_m, on_m
                        else:
                            hi = mid
                clr = _min_clearance(cand_s, ang_rad, cand_oe, cand_on)
                if best is None or cand_s > best[0] + 1e-3 or (abs(cand_s - best[0]) <= 1e-3 and clr > best[1] + 1e-4):
                    best = (cand_s, clr, ang_deg, cand_oe, cand_on)

        if best is None:
            raise ValueError("围栏过小或形状受限，无法在不缩小轨迹的条件下适配")

        best_scale, _best_clr, best_rot, best_oe, best_on = best
        # 留出少量余量 (fill_ratio)，确保实船略微超调也不触碰围栏
        final_scale = round(min(max_scale, best_scale * fill_ratio) if allow_scale else best_scale, 3)
        ang_rad = math.radians(best_rot)
        # 重新以 final_scale 对齐中心
        rmx_old, rmy_old = rotate_2d(tx_mid * best_scale, ty_mid * best_scale, ang_rad)
        center_e = best_oe + rmx_old
        center_n = best_on + rmy_old
        rmx_new, rmy_new = rotate_2d(tx_mid * final_scale, ty_mid * final_scale, ang_rad)
        final_oe = round(center_e - rmx_new, 2)
        final_on = round(center_n - rmy_new, 2)

        return {
            "length_scale": final_scale,
            "radius_scale": final_scale,
            "rotation_deg": round(best_rot, 1),
            "offset_e_m": final_oe,
            "offset_n_m": final_on,
        }

    def to_dict(self) -> Dict[str, Any]:
        area_raw = abs(polygon_area(self.raw_polygon)) if len(self.raw_polygon) >= 3 else 0.0
        area_safe = abs(polygon_area(self.safe_polygon)) if len(self.safe_polygon) >= 3 else 0.0
        return {
            "enabled": self.enabled,
            "margin_m": round(self.margin_m, 2),
            "source": self.source,
            "area_raw_m2": round(area_raw, 1),
            "area_safe_m2": round(area_safe, 1),
            "raw_polygon": [[round(p[0], 2), round(p[1], 2)] for p in self.raw_polygon],
            "safe_polygon": [[round(p[0], 2), round(p[1], 2)] for p in self.safe_polygon],
            "teaching": self.teaching,
            "teaching_boat_id": self.teaching_boat_id,
            "teaching_sample_count": len(self.teaching_samples),
            "teaching_samples": [[round(p[0], 2), round(p[1], 2)] for p in self.teaching_samples[-400:]],
        }

    def save_to_file(self, path: str, origin_lat: Optional[float] = None, origin_lon: Optional[float] = None, transform=None) -> None:
        """持久化保存当前电子围栏与湖面坐标原点，重启地面站后自动恢复。"""
        payload = {
            "enabled": self.enabled,
            "margin_m": self.margin_m,
            "source": self.source,
            "raw_polygon": self.raw_polygon,
            "origin": (
                {"lat": float(origin_lat), "lon": float(origin_lon)}
                if origin_lat is not None and origin_lon is not None
                else None
            ),
        }
        if transform:
            payload["alignment"] = {k: transform[k] for k in (
                "rotation_deg", "offset_e_m", "offset_n_m", "length_scale", "radius_scale")}
        save_json_atomic(path, payload)

    def load_from_file(self, path: str) -> Optional[Dict[str, float]]:
        """从文件恢复电子围栏；若文件中包含湖面原点则返回 {'lat', 'lon'}。"""
        if not path or not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            origin = data.get("origin")
            if origin is not None:
                origin = {k: float(origin[k]) for k in ("lat", "lon")}
                if not (-90 < origin["lat"] < 90 and -180 <= origin["lon"] <= 180):
                    raise ValueError("无效的围栏原点")
            raw_poly = data.get("raw_polygon") or []
            saved = GeofenceManager(self.margin_m)
            if raw_poly:
                saved.set_from_polygon(raw_poly, data.get("margin_m", self.margin_m), str(data.get("source", "restored_file")))
                saved.enabled = bool(data.get("enabled", True))
            elif data.get("enabled"):
                raise ValueError("已启用的围栏缺少顶点")
            saved.alignment = data.get("alignment") or {}
            vars(self).update(vars(saved))
            return origin
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
            raise ValueError(f"无法恢复围栏 {path}，请检查标定文件") from exc



def save_json_atomic(path, payload):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=parent, delete=False) as f:
            tmp_name = f.name
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)
