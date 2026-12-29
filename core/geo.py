"""地理坐标与局部 ENU（东-北-天）平面几何换算工具。"""
import math
from typing import Tuple

EARTH_RADIUS_M = 6378137.0


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = (
        math.sin(dp / 2.0) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def latlon_to_enu(
    lat: float, lon: float, ref_lat: float, ref_lon: float
) -> Tuple[float, float]:
    dlat = math.radians(lat - ref_lat)
    dlon = math.radians(lon - ref_lon)
    north = dlat * EARTH_RADIUS_M
    east = dlon * EARTH_RADIUS_M * math.cos(math.radians(ref_lat))
    return east, north


def enu_to_latlon(
    east_m: float, north_m: float, ref_lat: float, ref_lon: float
) -> Tuple[float, float]:
    dlat = math.degrees(north_m / EARTH_RADIUS_M)
    cos_lat = max(1e-6, math.cos(math.radians(ref_lat)))
    dlon = math.degrees(east_m / (EARTH_RADIUS_M * cos_lat))
    return ref_lat + dlat, ref_lon + dlon


def wrap_angle_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def wrap_angle_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def enu_yaw_to_compass_deg(yaw_rad: float) -> float:
    """将 ENU 逆时针弧度（东为 0，北为 pi/2）转换为真北顺时针航向角 [0, 360)。"""
    return (90.0 - math.degrees(yaw_rad)) % 360.0


def compass_deg_to_enu_yaw(heading_deg: float) -> float:
    """将真北顺时针航向角 [0, 360) 转换为 ENU 逆时针弧度。"""
    return wrap_angle_rad(math.radians(90.0 - heading_deg))


def rotate_2d(x: float, y: float, angle_rad: float) -> Tuple[float, float]:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return x * c - y * s, x * s + y * c


def point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx, dy = bx - ax, by - ay
    seg_sq = dx * dx + dy * dy
    if seg_sq < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = clamp(((px - ax) * dx + (py - ay) * dy) / seg_sq, 0.0, 1.0)
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)
