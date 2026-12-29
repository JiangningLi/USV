"""以地图 ENU 航点为准。逐段匀速，先到的船在终点等待。"""
import math
from itertools import combinations

from core.geo import point_to_segment_dist

NAMES = {"usv0": "1号", "usv3": "2号", "usv1": "3号", "usv2": "4号"}


def build_routes(routes):
    if not isinstance(routes, dict) or not routes or not routes.keys() <= NAMES.keys():
        raise ValueError("请给至少一条有效船只设置航线")
    tracks = {}
    for bid, route in routes.items():
        name = NAMES[bid]
        if not isinstance(route, dict):
            raise ValueError(f"{name} 航线格式无效")
        points = route.get("points")
        speed = float(route.get("speed_mps", 0.65))
        if not math.isfinite(speed) or speed < 0.2 or speed > 3:
            raise ValueError(f"{name} 航速需在 0.2–3 m/s 内")
        if not isinstance(points, list) or not 2 <= len(points) <= 200:
            raise ValueError(f"{name} 需选起点和至少一个航点，最多 200 点")
        track = []
        t, yaw = 0.0, 0.0
        for xy in points:
            if not isinstance(xy, (list, tuple)) or len(xy) != 2:
                raise ValueError(f"{name} 航点格式无效")
            x, y = map(float, xy)
            if not all(math.isfinite(v) and abs(v) <= 100000 for v in (x, y)):
                raise ValueError(f"{name} 航点坐标无效")
            if track:
                prev = track[-1]
                dx, dy = x - prev["x"], y - prev["y"]
                length = math.hypot(dx, dy)
                if length < 0.05:
                    raise ValueError(f"{name} 第 {len(track)+1} 点离前一点不足 5 cm")
                yaw = math.atan2(dy, dx)
                prev.update(vx=dx*speed/length, vy=dy*speed/length, yaw=yaw, speed=speed)
                t += length / speed
            track.append(dict(t=t, x=x, y=y, vx=0., vy=0., speed=0., yaw=yaw))
        tracks[bid] = track
    return tracks


def sample_route(track, t):
    # 转角处切换下一段速度，避免在长直线段上提前插值转向。
    lo, hi = 0, len(track)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if track[mid]["t"] <= t:
            lo = mid
        else:
            hi = mid
    p = track[lo]
    dt = max(0., t - p["t"])
    return dict(p, t=t, x=p["x"] + dt*p["vx"], y=p["y"] + dt*p["vy"])


def closest_approach(a, b):
    """每个速度不变的时间区间上，精确求相对位置平方的最小值。"""
    times = sorted({p["t"] for tr in (a, b) for p in tr})
    best = (math.inf, 0.)
    for start, end in zip(times, times[1:]):
        p, q = sample_route(a, start), sample_route(b, start)
        x, y = p["x"] - q["x"], p["y"] - q["y"]
        vx, vy = p["vx"] - q["vx"], p["vy"] - q["vy"]
        vv = vx*vx + vy*vy
        dt = min(end-start, max(0., -(x*vx+y*vy)/vv)) if vv else 0.
        best = min(best, (math.hypot(x+vx*dt, y+vy*dt), start+dt))
    return best


def corridor_distance(a, b, c, d):
    """集结阶段不假设两船同步，按两条直线段之间的最小距离校验。"""
    def side(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    if side(a,b,c)*side(a,b,d) < 0 and side(c,d,a)*side(c,d,b) < 0:
        return 0.
    return min(point_to_segment_dist(*p, *s, *e)
               for p, s, e in ((a,c,d), (b,c,d), (c,a,b), (d,a,b)))


def check_routes(tracks, fence, buoys, states, separation, max_speed, staging=False):
    """围栏为凸多边形，端点覆盖完整线段。浮标按线段净空判断。"""
    def fail(msg, **extra):
        return dict(valid=False, message=msg, **extra)

    if not fence.enabled or len(fence.safe_polygon) < 3:
        return fail("分船航线需要先启用电子围栏")
    paths = {}
    for bid, track in tracks.items():
        name = NAMES[bid]
        st = states.get(bid)
        if not st or not track:
            return fail(f"{name} 缺少船只配置或航线")
        if not staging and track[0]["speed"] > max_speed:
            return fail(f"{name} 航速超过控制上限 {max_speed:g} m/s")
        path = [(p["x"], p["y"]) for p in track]
        if staging:
            path = [(st.east_m, st.north_m), path[0]]
        paths[bid] = path
        for i, pt in enumerate(path):
            if not all(map(math.isfinite, pt)) or not fence.check_point(*pt)[0] or (
                    fence.check_point(*pt, use_safe=False)[1] < st.hull_radius_m):
                label = "当前位置" if staging and not i else ("起点" if not i else f"第 {i+1} 点")
                return fail(f"{name} {label}越出安全区或船体离边界过近", point=pt)
        for buoy in buoys:
            r = buoy["radius_m"] + buoy["safety_buffer_m"] + st.hull_radius_m + 0.6
            xy = buoy["x"], buoy["y"]
            if not all(map(math.isfinite, (*xy, r))) or r <= 0:
                return fail("浮标参数无效")
            for i, (a, b) in enumerate(zip(path, path[1:])):
                if point_to_segment_dist(*xy, *a, *b) <= r:
                    return fail(f"{name} 第 {i+1} 段靠近浮标 {buoy['name']}，需留 {r:.2f} m", point=xy)

    nearest = math.inf
    for a, b in combinations(tracks, 2):
        limit = max(separation, states[a].hull_radius_m + states[b].hull_radius_m)
        if staging:
            dist = corridor_distance(*paths[a], *paths[b])
            if dist < limit:
                return fail(f"{NAMES[a]}和{NAMES[b]}集结路径间距 {dist:.2f} m，需 ≥ {limit:.2f} m")
            continue
        dist, t = closest_approach(tracks[a], tracks[b])
        nearest = min(nearest, dist)
        if dist < limit:
            p, q = sample_route(tracks[a], t), sample_route(tracks[b], t)
            return fail(f"{NAMES[a]}和{NAMES[b]}在 {t:.1f} s 相距 {dist:.2f} m，需 ≥ {limit:.2f} m",
                        boats=[a, b], time_s=t, distance_m=dist,
                        point=[(p["x"]+q["x"])/2, (p["y"]+q["y"])/2])
    msg = "集结路径通过" if staging else f"{len(tracks)} 艘航线通过 · {max(tr[-1]['t'] for tr in tracks.values()):.1f} s"
    if math.isfinite(nearest):
        msg += f" · 最近 {nearest:.2f} m"
    return dict(valid=True, message=msg, min_distance_m=nearest if math.isfinite(nearest) else None)
