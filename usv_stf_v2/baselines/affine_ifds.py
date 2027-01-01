"""B4. Liu & Zhang (JMSE 2026, 14, 341), open equations and marine port.

The functions above B4_AffineIFDS expose the equation-level reconstruction.
Each physical vessel is a follower. Three extra virtual leaders define a
reference, with no exemption for any of the N physical collision disks.
"""
from __future__ import annotations

import math
import numpy as np

from .common import Array, DT, Fix, Planner, approach_times, follow, norm, staged, wrap


def stress_interpolation(omega_ff: Array, omega_fl: Array) -> Array:
    """Eq. 7. Map [L,2] leaders to [N,2] followers by solving both axes."""
    return np.linalg.solve(omega_ff, -omega_fl)


def printed_stress() -> Array:
    """Follower map [4,3] from the six-decimal stress blocks on page 15."""
    ff = np.array([[.753707, -.068518, -.274075, 0.],
                   [-.068518, .753707, 0., -.274075],
                   [-.274075, 0., .274075, -.137037],
                   [0., -.274075, -.137037, .274075]])
    fl = np.array([[.137037, -.548150, 0.], [.137037, 0., -.548150],
                   [0., 0., .137037], [0., .137037, 0.]])
    return stress_interpolation(ff, fl)


def guidance(x: Array, y: Array, x0: float = 5.) -> Array:
    """Eqs. 26–27. Heading correction for actual-minus-desired error [...]."""
    if x0 <= 0:
        raise ValueError("positive joining length required")
    slope = np.where(x <= -x0, 1./np.minimum(x, -x0), -x/x0**2 - 2./x0)
    return np.arctan(slope*y)


def interference_weights(sigma: Array) -> Array:
    """Eqs. 21–22, active obstacles [K], without renormalizing products.

    At a simultaneous 0/0 the continuous equal-approach limit of that *factor*
    is 1/2. This is a declared convention, since arbitrary limits can differ.
    """
    a = 1.-sigma
    den = a[:, None]+a
    ratio = np.divide(a[None, :], den, out=np.full_like(den, .5), where=den != 0.)
    np.fill_diagonal(ratio, 1.)
    return ratio.prod(axis=1)


def ifds(position: Array, initial: Array, centers: Array, velocities: Array,
         axes: Array, *, rho: float = 1.5, iota: float = 1., decay: float = 2.,
         power: float = 2., relative_test: bool = False) -> Array:
    """Eqs. 2, 13–24. [2] in and out, [K,2] superellipse and motion data.

    The native sign gate uses U. The optional port uses relative incidence.
    A circular disk has equal axes and power 2. Obstacles beyond rho are
    excluded, and empty support leaves the input unchanged.
    """
    if rho <= 1. or decay <= 0. or power < 2. or np.any(axes <= 0.):
        raise ValueError("invalid interference contour")
    z = (position-centers)/axes
    gamma = np.sum(abs(z)**power, axis=1)
    active = gamma <= rho
    if not active.any():
        return initial.copy()
    t = np.clip((gamma[active]-1.)/(rho-1.), 0., 1.)
    sigma = 1.-3.*t*t+2.*t**3
    weights = interference_weights(sigma)
    n = power*np.sign(z[active])*abs(z[active])**(power-1.)/axes[active]
    if np.any(norm(n) <= 1e-12):
        raise ValueError("undefined normal at obstacle centre")
    tangent = np.column_stack((-n[:, 1], n[:, 0]))
    v_gamma = (weights*np.exp(-(1.-sigma)/decay)) @ velocities[active]
    approach = n @ (initial-v_gamma if relative_test else initial) < 0.
    # Evaluate M_k (U-v_gamma) without forming K copies of the identity.
    factor = approach*sigma*(n @ (initial-v_gamma))/np.sum(n*n, axis=1)
    return weights @ ((initial-v_gamma) - factor[:, None]*(n+iota*tangent)) + v_gamma


def slack_qp(reference: float, limits: tuple[float, float],
             rows: list[tuple[float, float, float, float]]) -> tuple[float, Array]:
    """Scalar convex QP with one signed nuisance variable per constraint.

    Minimize ((v-reference)^2 + sum(lambda_j^2+2*l_j*lambda_j))/2
    for a_j*v+b_j <= h_j*lambda_j. Each row is (a,b,h,l). Eliminate
    lambda, then bisect the increasing derivative. h=0 is a hard row.
    """
    lo, hi = limits
    hinges: list[tuple[float, float, float]] = []
    for a, b, h, price in rows:
        if h == 0.:
            if a > 0.:
                hi = min(hi, -b/a)
            elif a < 0.:
                lo = max(lo, -b/a)
            elif b > 0.:
                raise ValueError("infeasible zero barrier")
        else:
            hinges.append((a, b+h*price, a/(h*h)))
    if lo > hi:
        raise ValueError("empty QP interval")
    for _ in range(35):
        v = (lo+hi)*.5
        gradient = v-reference
        for a, b, coefficient in hinges:
            violation = a*v+b
            if violation > 0.:
                gradient += coefficient*violation
        if gradient < 0.:
            lo = v
        else:
            hi = v
    v = (lo+hi)*.5
    slack = np.array([-l+(max(0., a*v+b+h*l)/h if h else 0.) for a, b, h, l in rows])
    return v, slack


def yaw_qp(error: float, derivative: float, *, limit: float = 1.04,
           price: float = .1, reference: float = 0.) -> float:
    """Eq. 29. Projection onto one half-space, followed by the yaw interval."""
    lyapunov = .5*error*error
    if lyapunov:
        excess = max(0., error*(reference-derivative)+price*lyapunov)
        reference -= excess*error/(error*error+lyapunov*lyapunov)
    return max(-limit, min(limit, reference))


def speed_qp(i: int, p: Array, v: Array, course: float, x: float, y: float,
             delta: float, nominal: float, *, distance: float = 7.,
             limits: tuple[float, float] = (.5, 6.), consistent: bool = False,
             floor: float = 0., reference: float | None = None,
             tracking_floor: float = 0.) -> tuple[float, Array]:
    """Eqs. 30–32. Frozen simultaneous measurements [N,2] for every solve.

    Native default is the printed Eq. 32. Consistent=True restores the
    moving-target derivative in Eq. 31. The port regularizes small barriers.
    """
    dx, dy = math.cos(course), math.sin(course)
    rows = []
    for j in range(len(p)):
        if j != i:
            ex, ey = map(float, p[i]-p[j])
            h = .5*(ex*ex+ey*ey-distance*distance)
            rows.append((-(ex*dx+ey*dy), float(ex*v[j, 0]+ey*v[j, 1]),
                         max(h, floor) if floor else h, .1))
    rows.append((x*math.cos(delta)+y*math.sin(delta), -x*nominal if consistent else 0.,
                 max(.5*(x*x+y*y), floor, tracking_floor), 1.))
    return slack_qp(nominal if reference is None else reference, limits, rows)


def affine_column(slots: Array, gap: float) -> Array:
    """Low-span longitudinal shear for an affine line, preserving label ranks.

    Try both transverse orderings. Adjacent members of a tie determine a
    minimum shear. A positive longitudinal scale then separates the ranks.
    Returns [2,2] row map. Tied rows need no arbitrary extra translation.
    """
    candidates = []
    for sign in (-1., 1.):
        order = np.lexsort((-sign*slots[:, 1], -np.round(slots[:, 0], 8)))
        dx, dy = -np.diff(slots[order], axis=0).T
        tied = abs(dx) < 1e-7
        shear = sign*float(np.max(gap/abs(dy[tied]), initial=0.))
        scale = float(np.max((gap-shear*dy[~tied])/dx[~tied], initial=1.))
        m = np.array([[scale, 0.], [shear, 0.]])
        candidates.append((float(np.max(abs(slots @ m-slots), initial=0.)), m))
    return min(candidates, key=lambda pair: pair[0])[1]


class B4_AffineIFDS(Planner):
    """Three moving virtual anchors, stress followers, IFDS, course and speed QPs."""
    name = "B4_AffineIFDS"

    def _reset(self) -> None:
        self.leaders = np.array([[1., 0.], [-.5, 1.], [-.5, -1.]])
        barycentric = np.column_stack((self.slots, np.ones(self.n))) @ np.linalg.inv(
            np.column_stack((self.leaders, np.ones(3))))
        # PSD stress [W^T W, -W^T; -W, I] annihilates the augmented positions.
        self.weights = stress_interpolation(np.eye(self.n), -barycentric)
        self.fold = affine_column(self.slots, self._spacing(self.peer+.38))
        self.line = self.leaders @ self.fold
        self.extent = float(np.max(abs(self.slots @ self.fold)))
        self.phase = self.lane = self.side = self.lateral = 0.
        self.phase_speed = min(.10, .215/max(.1, float(abs(self.slots@self.fold-self.slots).max())))
        self.last_course: Array | None = None
        self.ifds_updates = 0

    def _leaders(self, f: Fix) -> tuple[Array, Array, float]:
        """Local leader schedule by required width and visible contact bearings."""
        fold, lane, pace = 0., 0., self.pace
        h = 9.+1./self.phase_speed
        if self.chart.gate:
            a, b = self.chart.gate
            if a-f.center[0]-self.extent < h*pace and f.p[:, 0].min() < b+1.:
                if self.chart.half_width < float(abs(self.slots[:, 1]).max())+.72:
                    fold = 1.
                if self.chart.half_width < float(max(f.radius))+.5 and a-f.center[0] < 6.:
                    pace = max(pace, .95*self.cap)
        if len(f.obstacles):
            t = approach_times(f, self.pace)
            obs = f.obstacles
            close = np.maximum(.10, self.pace-obs[:, 2])
            ahead = (obs[:, 0] > f.p[:, 0].min()-obs[:, 4]-1.1) & np.isfinite(t)
            live = (t < h+self.extent/close) & ahead
            if live.any():
                y = obs[:, 1] + obs[:, 3]*np.clip(t, 0., 55.)
                safety = (max(f.radius)+obs[:, 4]+self.margin+self.cfg["buffer"]
                          + np.minimum(1.1, abs(obs[:, 3])*(self.extent+.8)/close))
                if not self.side:
                    extremes = ((safety+y)[ahead].max(), (safety-y)[ahead].max())
                    self.side = 1. if extremes[0] <= extremes[1] else -1.
                demand = float(np.max((safety+self.side*y)[live]))
                free = self.chart.half_width-max(f.radius)-.28
                # Support of the current affine image in the transverse axis.
                width = max(.01, float(np.max(abs(self.slots[:, 1]))))
                if demand+2*width > free-.30:
                    fold = 1.
                lane = self.side*min(free, max(0., demand+width*(1.-fold)))
            else:
                self.side = 0.
        now = staged(self.leaders, self.line, self.phase)
        self.phase = follow(self.phase, fold, self.phase_speed)
        then = staged(self.leaders, self.line, self.phase)
        self.lateral = follow(self.lateral, float(np.clip(.55*(lane-self.lane), -.35, .35)), .16)
        ref = self.weights @ (now+(f.center[0], self.lane))
        velocity = self.weights @ ((then-now)/DT+(pace, self.lateral))
        self.lane += DT*self.lateral
        return ref, velocity, pace

    def _plan(self, f: Fix) -> Array:
        reference, feed, pace = self._leaders(f)
        bearing = np.arctan2(feed[:, 1], feed[:, 0])
        c, s = np.cos(bearing), np.sin(bearing)
        ex, ey = (f.p-reference).T
        x, y = c*ex+s*ey, c*ey-s*ex
        phi = bearing + guidance(x, y, 2.8)
        nominal = norm(feed)
        if len(f.obstacles):
            obs = f.obstacles
            for i in range(self.n):
                radius = f.radius[i]+obs[:, 4]+self.margin+self.cfg["buffer"]
                if np.any(norm(f.p[i]-obs[:, :2]) <= radius*math.sqrt(self.cfg["rho"])):
                    initial = nominal[i]*np.array([math.cos(phi[i]), math.sin(phi[i])])
                    directed = ifds(f.p[i], initial, obs[:, :2], obs[:, 2:4],
                                    np.column_stack((radius, radius)), rho=self.cfg["rho"],
                                    iota=-.75*(self.side or 1.), relative_test=True)
                    if norm(directed) > 1e-7:
                        # Near a tangent the unadapted velocity law can demand
                        # an instant reversal. Only a bounded correction is sent.
                        changed = wrap(math.atan2(directed[1], directed[0])-phi[i])
                        phi[i] += float(np.clip(changed, -.53, .53))
                        self.ifds_updates += 1
        derivative = np.zeros(self.n) if self.last_course is None else wrap(phi-self.last_course)/DT
        self.last_course = phi.copy()
        measured = np.arctan2(f.v[:, 1], f.v[:, 0])
        # Each follower sees the same announced change of translation. Keep
        # measured relative velocities for the barrier, including any drift.
        forecast = f.v + (feed-f.v).mean(axis=0)
        output = np.empty_like(f.p)
        cap = (.965 if pace > .94*self.cap else .90)*self.cap
        worst = 0.
        for i in range(self.n):
            error = float(wrap(f.yaw[i]-phi[i]))
            rate = yaw_qp(error, float(np.clip(derivative[i], -.52, .52)), limit=.62,
                          price=self.cfg["yaw_cost"], reference=-1.2*error)
            # Pole compensation in course space, no direct yaw authority.
            course = phi[i]+.23*(rate-f.rate[i])
            speed, slack = speed_qp(i, f.p, forecast, float(measured[i]), float(x[i]), float(y[i]),
                                    float(phi[i]-bearing[i]), float(nominal[i]),
                                    distance=self.peer, limits=(.22, cap), consistent=True,
                                    floor=.16, tracking_floor=.68, reference=float(nominal[i]-.47*x[i]))
            worst = max(worst, float(np.max(abs(slack))))
            output[i] = speed*math.cos(course), speed*math.sin(course)
        self.diagnostics.update(compression=self.phase, lane=self.lane, ifds_updates=self.ifds_updates,
                                max_abs_lambda=worst, affine_reference=reference)
        return output

