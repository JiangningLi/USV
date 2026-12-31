"""Sampled coupled-shear reference governor in the registered eastbound ENU frame.

Only timestamped boat observations enter step(). There is no mission, track,
simulator or obstacle schedule in the governor. All angles are radians except
explicitly named degrees. Bounds are conditional on the identified tracking,
braking, traffic acceleration and telemetry contracts.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from core.fleet_link import BoatState

Point = tuple[float, float]
IDS = ("usv0", "usv1", "usv2")  # physical boats 1, 3, 4
R = 1.25
D0 = math.sqrt(3.0) * R
H0 = D0 / 2
G = 1.5 * R
NOMINAL = ((R, 0.0), (-R / 2, H0), (-R / 2, -H0))
START_X, END_X = 2.5, 21.95
OUTER = ((0., -4.), (25., -4.), (25., 4.), (0., 4.))
INNER = (0.5, 24.5, -3.5, 3.5)
SCENARIOS = ("v6_nominal", "v6_head_on", "v6_oblique", "v6_braking_weave")


def _bound(x: float, low: float, high: float) -> float:
    return max(low, min(high, x))


def _columns(x: float, b: float, h: float) -> tuple[Point, ...]:
    return ((2*x/3, 0.), (-x/3+b, h), (-x/3-b, -h))


def geometry(theta: float, variant: str = "coupled_shear") -> tuple[tuple[Point, ...], ...]:
    """Return offsets, first and second angle derivatives, each [3,2] in ID order."""
    if variant == "rigid":
        return NOMINAL, ((0., 0.),)*3, ((0., 0.),)*3
    b, h = H0 * math.sin(theta), H0 * math.cos(theta)
    if variant == "isotropic":
        return tuple(tuple((x*s, y*s) for x, y in NOMINAL) for s in (h/H0, -b/H0, -h/H0))
    if variant != "coupled_shear":
        raise ValueError("unknown v6 variant")
    root = math.hypot(G, b)
    x = b + root
    dx = h * (1 + b/root)
    ddx = -b * (1 + b/root) + G*G*h*h / root**3
    return _columns(x, b, h), _columns(dx, h, -b), _columns(ddx, -b, -h)


def minimum_altitude(q: Sequence[Point]) -> float:
    """Minimum triangle altitude = twice area / longest edge."""
    a, b, c = q
    area2 = abs((b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1]))
    return area2 / max(math.dist(a, b), math.dist(b, c), math.dist(a, c), 1e-15)


def closest_approach(z0: Point, z1: Point) -> float:
    """Exact minimum relative distance along a synchronized linear interval."""
    dx, dy = z1[0]-z0[0], z1[1]-z0[1]
    d2 = dx*dx + dy*dy
    u = _bound(-(z0[0]*dx + z0[1]*dy)/d2, 0., 1.) if d2 else 0.
    return math.hypot(z0[0] + u*dx, z0[1] + u*dy)


def physical_shape(p: Sequence[Point]) -> tuple[tuple[Point, Point], float, float]:
    """Fit A_hat [2,2] from measured positions [3,2]. Return A, spectral and Frobenius errors."""
    x, y = (sum(row[j] for row in p)/3 for j in (0, 1))
    k = 2/(3*R*R)
    a, b = (k*sum((pi[0]-x)*qi[j] for pi, qi in zip(p, NOMINAL)) for j in (0, 1))
    c, d = (k*sum((pi[1]-y)*qi[j] for pi, qi in zip(p, NOMINAL)) for j in (0, 1))
    # Largest singular value of the 2x2 error, without an SVD.
    spec = (math.hypot(a+d-2, c-b) + math.hypot(a-d, b+c))/2
    return ((a, b), (c, d)), spec, math.hypot(a-1, b, c, d-1)


@dataclass(frozen=True)
class Limits:
    E: float = 0.25
    wake_stagger_m: float = 0.45
    omega_dps: float = 29.
    delta_chi_dps: float = 8.
    beta_rate_dps: float = 6.
    delay_s: float = 0.55
    ramp_s: float = 1.25
    brake_mps2: float = 0.55
    drift_m: float = 0.08
    traffic_error_m: float = 0.08
    traffic_accel_mps2: float = 0.10
    max_age_s: float = 0.5
    peer_m: float = 1.05
    intruder_margin_m: float = 0.48
    speed_mps: float = 1.15
    variant: str = "coupled_shear"

    def __post_init__(self) -> None:
        if any(not math.isfinite(v) or v < 0 for k, v in vars(self).items() if k != "variant"):
            raise ValueError("invalid sampled-data bounds")
        if not (0 < self.wake_stagger_m <= H0 and self.brake_mps2 > 0 and 0.2 <= self.speed_mps <= 1.15
                and self.omega_dps > 0 and self.omega_dps+self.delta_chi_dps+self.beta_rate_dps < 45
                and self.peer_m+2*self.E <= D0):
            raise ValueError("infeasible v6 bounds")

    def stopping_distance(self, speed: float) -> float:
        """Delay + worst-case full-speed ramp + constant braking + residual drift."""
        v = max(0., speed)
        return v*self.delay_s + v*self.ramp_s + v*v/(2*self.brake_mps2) + self.drift_m


def outcome(*, aborted: bool, expired: bool, progress: bool, slots: bool,
            recovered: bool, stopped: bool) -> str:
    if aborted:
        return "ABORTED"
    if progress and slots and stopped and recovered:
        return "COMPLETED"
    if expired:
        return "UNRECOVERED" if progress and not recovered else "TIMEOUT"
    return "RUNNING"


def _age(st: BoatState) -> float:
    if st.source_mode == "real":
        # RealFleetLink already adds link age to the reported sensor age.
        return max(st.gps_age_s, st.link_age_s) + 0.0005*st.rtt_ms
    return st.link_age_s


@dataclass(frozen=True)
class Motion:
    x: float = START_X
    y: float = 0.
    theta: float = 0.
    vx: float = 0.
    vy: float = 0.
    rate: float = 0.


@dataclass
class Decision:
    refs: dict[str, dict[str, float]]
    commands: dict[str, Point]
    status: str = "RUNNING"


class V6OnlineController:
    """Three acceleration inputs. Test the preferred input and a braking continuation."""
    def __init__(self, limits: Limits = Limits()):
        self.limits = limits
        top = math.acos(limits.wake_stagger_m / H0)
        if limits.variant == "rigid":
            top = 0.
        elif limits.variant == "isotropic":
            top = min(top, math.acos((limits.peer_m+2*limits.E)/D0))
        # The altitude of the folded triangle decreases monotonically.
        lo, hi = 0., top
        for _ in range(45):
            mid = (lo+hi)/2
            if minimum_altitude(geometry(mid, limits.variant)[0]) > 2*limits.E + 1e-6:
                lo = mid
            else:
                hi = mid
        self.theta_max = lo
        self.reset()

    def reset(self) -> None:
        self.motion = Motion()
        self.side = 0
        self.cleared = False
        self.stopped_ids: set[str] = set()
        self.braking = False
        self.stop_latched = False
        self.recovery_since: float | None = None
        self.previous_courses: dict[str, float] = {}
        self.last_solve_ms = 0.
        self.telemetry: dict[str, Any] = {}

    def captured(self, states: Mapping[str, BoatState], slots: Mapping[str, dict[str, float]]) -> bool:
        """Capture tube at rest, with aligned bows and enough room to stop."""
        if not set(IDS).issubset(slots) or not set(slots).issubset(states):
            return False
        for bid, slot in slots.items():
            s = states[bid]
            if (not s.connected or not all(map(math.isfinite, (s.east_m, s.north_m, s.speed_mps, s.yaw_rad)))
                    or math.hypot(s.east_m-slot["x"], s.north_m-slot["y"]) > min(self.limits.E, 0.2)
                    or s.speed_mps > 0.12 or abs(s.yaw_rate_dps) > 5
                    or math.cos(s.yaw_rad-slot["yaw"]) < math.cos(math.radians(12))
                    or _age(s) > self.limits.max_age_s or self._wall(s.east_m, s.north_m, s) < 0):
                return False
        margins = self._witness([states[b] for b in IDS], states.get("usv3") if "usv3" in slots else None,
                                {b: (0., 0.) for b in IDS}, 0.1)
        return min(margins.values()) >= 0

    def _wall(self, x: float, y: float, s: BoatState) -> float:
        return min(x-INNER[0], INNER[1]-x, y-INNER[2], INNER[3]-y) - s.hull_radius_m - self.limits.E

    def _tube(self, intruder: BoatState, t: float) -> float:
        age = _age(intruder)
        l = self.limits
        return (intruder.hull_radius_m + l.intruder_margin_m + l.traffic_error_m
                + age*l.speed_mps + 0.5*l.traffic_accel_mps2*(age+t)**2)

    def _encounter(self, boats: list[BoatState], intruder: BoatState | None) -> None:
        if intruder is None:
            return
        l = self.limits
        # Use the last physical hull, not just the leader or the centroid.
        gap = min(s.east_m-s.hull_radius_m for s in boats) - intruder.east_m
        if self.side:
            if gap > self._tube(intruder, l.delay_s)+l.E+0.25+max(0., intruder.vx_mps)*l.delay_s:
                self.side, self.cleared = 0, True
                self.recovery_since = None
            return
        dx = intruder.east_m - boats[0].east_m
        if self.cleared and dx < 0.5:
            return
        closing = max(0.25, self.motion.vx-intruder.vx_mps)
        y = intruder.north_m + intruder.vy_mps*_bound(dx/closing, 0., 12.)
        if 0 <= dx <= 18.0 and abs(y) < 3.1:
            # ENU eastbound starboard = negative north. Prefer it for ties.
            self.side = 1 if y < -0.35 else -1
            self.cleared = False
            self.recovery_since = None

    def _advance(self, dt: float, radius: float, speed_limit: float) -> tuple[Motion, tuple[float, ...]]:
        m, l = self.motion, self.limits
        goal = self.theta_max if self.side else 0.
        width = H0*math.cos(goal)
        target_y = self.side * (INNER[3]-radius-l.E-width-0.16)
        # Critical damping after release, with bounded acceleration at transition.
        def servo(error: float, rate: float, cap: float) -> float:
            lam = 0.82
            return _bound(lam*lam*error - 2*lam*rate, -cap, cap)
        ay = servo(target_y-m.y, m.vy, 0.112)
        alpha = servo(goal-m.theta, m.rate, 0.064)
        remain = END_X - m.x
        speed = min(0.585, speed_limit*0.78, max(0.20, remain*0.305))
        ax = _bound((speed-m.vx)/dt, -0.23, 0.38)
        return Motion(m.x+dt*(m.vx+0.5*dt*ax), m.y+dt*(m.vy+0.5*dt*ay),
                      m.theta+dt*(m.rate+0.5*dt*alpha), m.vx+dt*ax, m.vy+dt*ay,
                      m.rate+dt*alpha), (ax, ay, alpha)

    def _references(self, m: Motion, acc: tuple[float, ...], t: float,
                    vmax: float) -> tuple[dict[str, dict[str, float]], float]:
        q, dq, ddq = geometry(m.theta, self.limits.variant)
        if (not -1e-9 <= m.theta <= self.theta_max+1e-9 or
                minimum_altitude(q) <= 2*self.limits.E):
            return {}, math.inf
        refs = {}
        peak = 0.
        for bid, (x, y), (dx, dy), (ddx, ddy) in zip(IDS, q, dq, ddq):
            vx, vy = m.vx+dx*m.rate, m.vy+dy*m.rate
            ax = acc[0]+dx*acc[2]+ddx*m.rate**2
            ay = acc[1]+dy*acc[2]+ddy*m.rate**2
            speed = math.hypot(vx, vy)
            omega = abs(vx*ay-vy*ax)/max(1e-12, speed*speed)
            peak = max(peak, math.degrees(omega))
            if speed > vmax or peak > self.limits.omega_dps or vx < 0.:
                return {}, peak
            refs[bid] = dict(t=t, x=m.x+x, y=m.y+y, vx=vx, vy=vy, speed=speed,
                             yaw=math.atan2(vy, vx))
        return refs, peak

    def _tracking(self, boats: list[BoatState], refs: dict[str, dict[str, float]],
                  dt: float, vmax: float) -> dict[str, Point]:
        commands = {}
        for b in boats:
            ref = refs[b.boat_id]
            vx = ref["vx"] + 0.75*(ref["x"]-b.east_m)
            vy = ref["vy"] + 0.88*(ref["y"]-b.north_m)
            speed = _bound(math.hypot(vx, vy), 0.20, vmax)
            last = self.previous_courses.get(b.boat_id, b.yaw_rad)
            turn = math.remainder(math.atan2(vy, vx)-last, math.tau)
            limit = math.radians(self.limits.omega_dps)*dt
            yaw = _bound(last + _bound(turn, -limit, limit), -1.25, 1.25)
            commands[b.boat_id] = (speed*math.cos(yaw), speed*math.sin(yaw))
        return commands

    def _witness(self, boats: list[BoatState], intr: BoatState | None, commands: dict[str, Point],
                 dt: float) -> dict[str, float]:
        """Check command interval and a tangent braking continuation to rest.

        Reserve the entire ramp at speed for the longitudinal fence. The zero
        anchor bypasses the waypoint speed gates. Integrate its deceleration
        piecewise, bounding curved relative motion by the chord error a*h²/8.
        Traffic centre extrapolates the measured ENU velocity only.
        """
        l = self.limits
        peer = traffic = wall = brake = math.inf
        start = [(s.east_m, s.north_m) for s in boats]
        speed, unit = [], []
        for s, (x, y) in zip(boats, start):
            vx, vy = commands[s.boat_id]
            v = math.hypot(vx, vy)
            # ACK is a ceiling held by the flight controller, not measured speed.
            u = max(v, s.speed_mps, s.ack_speed_mps or 0.0)
            speed.append(u)
            if v:
                unit.append((vx/v, vy/v))
            else:
                ground = math.hypot(s.vx_mps, s.vy_mps)
                unit.append((s.vx_mps/ground, s.vy_mps/ground) if ground > 0.06
                            else (math.cos(s.yaw_rad), math.sin(s.yaw_rad)))
            brake = min(brake, INNER[1]-s.hull_radius_m-l.E-x-l.stopping_distance(u)-dt*v)
            wall = min(wall, self._wall(x, y, s))
        # Also sweep the interval at the observed ground velocities. A delayed
        # command cannot instantaneously redirect the current velocity.
        for i, s in enumerate(boats):
            end = (s.east_m+dt*s.vx_mps, s.north_m+dt*s.vy_mps)
            wall = min(wall, self._wall(*end, s))
            for other in boats[:i]:
                z = (s.east_m-other.east_m, s.north_m-other.north_m)
                d = closest_approach(z, (z[0]+dt*(s.vx_mps-other.vx_mps), z[1]+dt*(s.vy_mps-other.vy_mps)))
                peer = min(peer, d-max(l.peer_m, s.hull_radius_m+other.hull_radius_m)-2*l.E)
            if intr is not None:
                z = (s.east_m-intr.east_m, s.north_m-intr.north_m)
                d = closest_approach(z, (z[0]+dt*(s.vx_mps-intr.vx_mps), z[1]+dt*(s.vy_mps-intr.vy_mps)))
                traffic = min(traffic, d-self._tube(intr, dt)-s.hull_radius_m-l.E)
        delay = dt+l.delay_s
        prev = start
        t0 = 0.
        stop = max(l.ramp_s, max(speed)/l.brake_mps2)
        for t in (dt, delay, delay+stop/2, delay+stop):
            pos = []
            err = l.brake_mps2*(t-t0)**2/8 if t0 >= delay else 0.
            for i, ((x, y), (dx, dy), v) in enumerate(zip(start, unit, speed)):
                w = max(0., t-delay)
                travel = v*(min(t, delay)+w-0.5*w*w/stop) if stop else 0.
                p = (x+dx*travel, y+dy*travel)
                wall = min(wall, self._wall(*p, boats[i]))
                for j, other in enumerate(pos):
                    d = closest_approach((prev[i][0]-prev[j][0], prev[i][1]-prev[j][1]),
                                         (p[0]-other[0], p[1]-other[1]))
                    peer = min(peer, d-max(l.peer_m, boats[i].hull_radius_m+boats[j].hull_radius_m)
                               -2*(l.E+err))
                if intr is not None:
                    d = closest_approach((prev[i][0]-intr.east_m-intr.vx_mps*t0,
                                          prev[i][1]-intr.north_m-intr.vy_mps*t0),
                                         (p[0]-intr.east_m-intr.vx_mps*t,
                                          p[1]-intr.north_m-intr.vy_mps*t))
                    traffic = min(traffic, d-self._tube(intr, t)-boats[i].hull_radius_m-l.E-err)
                pos.append(p)
            prev, t0 = pos, t
        return dict(peer_m=peer, intruder_m=traffic if intr else 999., fence_m=wall, brake_m=brake)

    def step(self, states: Mapping[str, BoatState], t: float, dt: float, deadline: float,
             max_speed: float = 1.15) -> Decision:
        """One causal solve. states contains three formation boats and optional live usv3."""
        tic = time.perf_counter()
        l = self.limits
        vmax = min(max_speed, l.speed_mps)
        boats = [states[b] for b in IDS]
        intr = states.get("usv3")
        stale = any(not s.connected or not 0 <= _age(s) <= l.max_age_s or
                    not all(map(math.isfinite, (s.east_m, s.north_m, s.vx_mps, s.vy_mps,
                                                s.speed_mps, s.yaw_rad, s.yaw_rate_dps)))
                    for s in states.values())
        if stale:
            self.last_solve_ms = (time.perf_counter()-tic)*1000
            self.telemetry = dict(status="ABORTED", stale=True, backup_active=True, solve_ms=self.last_solve_ms)
            return Decision({}, {bid: (0., 0.) for bid in IDS}, "ABORTED")
        positions = [(s.east_m, s.north_m) for s in boats]
        matrix, spec, frob = physical_shape(positions)
        self._encounter(boats, intr)
        if spec >= 0.12 or self.side:
            self.recovery_since = None
        elif self.recovery_since is None:
            self.recovery_since = t
        recovered_s = t-self.recovery_since if self.recovery_since is not None else 0.
        slot_err = max(math.dist(p, (END_X+q[0], q[1])) for p, q in zip(positions, NOMINAL))
        progress = min(p[0]-q[0] for p, q in zip(positions, NOMINAL)) >= END_X-0.25
        # Individual zero-speed anchors account for unequal ACK timing. Once
        # a bow enters its braking slot it can never chase the target backwards.
        for bid, p, q in zip(IDS, positions, NOMINAL):
            if p[0]-q[0] >= END_X-0.14:
                self.stopped_ids.add(bid)
        self.stop_latched = len(self.stopped_ids) == 3
        dt = max(dt, 1e-5)
        candidate, acc = self._advance(dt, max(s.hull_radius_m for s in boats), vmax)
        refs, peak = self._references(candidate, acc, t, vmax)
        # Check the new acceleration at the beginning as well as the end of
        # the sample, where it may differ from the previous input.
        start_refs, start_peak = self._references(self.motion, acc, t-dt, vmax)
        peak = max(peak, start_peak)
        if not start_refs:
            refs = {}
        stopped = self.stop_latched and max(s.speed_mps for s in boats) < 0.06
        zero = {bid: (0., 0.) for bid in IDS}
        backup = False
        if self.stop_latched:
            candidate = Motion(x=END_X)
            refs, peak = self._references(candidate, (0., 0., 0.), t, vmax)
            commands = zero
        else:
            commands = self._tracking(boats, refs, dt, vmax) if refs else zero
        for bid in self.stopped_ids:
            commands[bid] = (0., 0.)
        margins = self._witness(boats, intr, commands, dt)
        self.braking = self.braking and any(b.speed_mps > 0.06 for b in boats)
        if self.braking or not refs or min(margins.values()) < 0:
            # Execute immediate zero-speed anchor only after rechecking the
            # observed tangent stop, never replay a stale avoidance command.
            backup = self.braking = True
            commands = zero
            margins = self._witness(boats, intr, commands, dt)
            candidate = Motion(self.motion.x, self.motion.y, self.motion.theta)
            refs, peak = self._references(candidate, (0., 0., 0.), t, vmax)
        # Report a broken physical contract even when the ideal shape is fine.
        flipped = matrix[0][0]*matrix[1][1] <= matrix[0][1]*matrix[1][0]
        violation = any(s.speed_mps > 1.15 or abs(s.yaw_rate_dps) >= 45 for s in boats)
        aborted = flipped or violation or min(margins.values()) < 0 or not refs
        status = outcome(aborted=aborted, expired=t >= deadline, progress=progress,
                         slots=slot_err < 0.30, recovered=recovered_s >= 2., stopped=stopped)
        if status != "RUNNING":
            commands = zero
        for bid, (vx, vy) in commands.items():
            if vx or vy:
                self.previous_courses[bid] = math.atan2(vy, vx)
        self.motion = candidate
        self.telemetry = dict(theta=candidate.theta, theta_dot=candidate.rate,
                              A_hat=matrix, A_hat_spec=spec, A_hat_frob=frob, recovered_s=recovered_s,
                              side=self.side, backup_active=backup, terminal_stop=self.stop_latched,
                              slot_error_m=slot_err, course_rate_dps=peak, stale=stale,
                              progress=progress, status=status, flipped=flipped, violation=violation, **margins)
        self.last_solve_ms = (time.perf_counter()-tic)*1000
        self.telemetry["solve_ms"] = self.last_solve_ms
        return Decision(refs, commands, status)
