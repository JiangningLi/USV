"""B5. Cooperative improved field and distributed incremental LTV-MPC.

Zou et al. (OE 2026) motivate the feedback architecture. Sun et al. (JMSE
2025, 13, 1436) supply the open incremental-control equations. The marine
port solves local guidance-input QPs with simultaneous Jacobi predictions.
"""
from __future__ import annotations

import numpy as np

from .common import Array, DT, Fix, norm, unit
from .improved_apf import B2_ImprovedAPF, Field
from .prediction import GuidanceModel, cartesian, polar


def attraction(error: Array, gain: float, radius: float, *, capped: bool) -> Array:
    """M13 Eqs. 7–8. Error [...,2]. Compare literal and capped far branches."""
    beyond = -gain*radius*unit(error) if capped else np.zeros_like(error)
    return np.where(norm(error)[..., None] <= radius, -gain*error, beyond)


def bank_field(d: Array, d1: float, d2: float, k1: float, k2: float) -> tuple[Array, Array]:
    """M13 Eqs. 9–10. Return potential and outward magnitude at distances [...].

    Sign is fixed by the gradient of each branch. The potential jump at d2
    remains present. Multiplication by a bank's inward-water normal is external.
    """
    if not d1 > d2 > 0. or np.any(d <= 0.):
        raise ValueError("bank distances and radii must be positive and ordered")
    k = np.where(d < d2, k2, np.where(d < d1, k1, 0.))
    z = 1./d-1./np.where(d < d2, d2, d1)
    return .5*k*z*z, k*z/(d*d)


def observer_step(estimate: Array, disturbance: Array, measurement: Array,
                  acceleration: Array, dt: float, k1: float, k2: float) -> tuple[Array, Array]:
    """M13 Eqs. 12, 15. Simultaneous Euler step, all inputs [...,D]."""
    innovation = estimate-measurement
    return (estimate+dt*(acceleration+disturbance-k1*innovation),
            disturbance-dt*k2*innovation)


def lift_incremental(a: Array, b: Array, prediction: int, control: int) -> tuple[Array, Array, Array]:
    """M13 Eqs. 17–26. Lift y+ = A y + B u + d with a constant additive d.

    Returns Phi [H*d,d+m], Gamma [H*d,C*m] and Psi [H*d,d]. The input
    state is [y,u_previous]. After C steps the last command is held.
    """
    d, m = b.shape
    if a.shape != (d, d) or not 0 < control <= prediction:
        raise ValueError("invalid horizons or state dimensions")
    az = np.block([[a, b], [np.zeros((m, d)), np.eye(m)]])
    bz = np.vstack((b, np.eye(m)))
    ez = np.eye(d+m, d)
    phi = np.eye(d+m)
    gamma = np.zeros((d+m, m*control))
    psi = np.zeros((d+m, d))
    out = []
    for k in range(prediction):
        phi = az @ phi
        gamma = az @ gamma
        if k < control:
            gamma[:, m*k:m*(k+1)] += bz
        psi = az @ psi + ez
        out.append((phi[:d].copy(), gamma[:d].copy(), psi[:d].copy()))
    return tuple(np.vstack(items) for items in zip(*out))


def condensed(gamma: Array, residual: Array, weights: Array, penalties: Array) -> tuple[Array, Array]:
    """Corrected M13 Eqs. 29–30. Diagonal Q and R, optional batch axis.

    Minimize ||residual+Gamma du||_Q²+||du||_R². Gamma [...,D,K],
    residual [...,D], weights [D] and penalties [K]. Half-QP convention.
    """
    gtq = gamma.swapaxes(-1, -2)*weights
    h = 2.*(gtq@gamma + np.diag(penalties))
    g = 2.*(gtq@residual[..., None])[..., 0]
    return h, g


def local_qps(h: Array, g: Array, a: Array, b: Array, soft: Array,
              iterations: int = 48) -> tuple[Array, Array]:
    """Parallel independent QPs for N hulls, A z <= b + slack.

    H [N,K,K], g [N,K], A [N,M,K], b and soft [N,M]. Soft is the
    reciprocal quadratic penalty, zero for hard rows. Greedy dual coordinate
    ascent includes active multiplier release. Return z and penalized slack.
    """
    n, m, _ = a.shape
    z = np.linalg.solve(h, -g[..., None])[..., 0]
    excess = (a @ z[..., None])[..., 0]-b
    dual = np.zeros_like(excess)
    if np.max(excess) < 1e-8:
        return z, dual
    directions = np.linalg.solve(h, a.swapaxes(-1, -2)).swapaxes(-1, -2)
    diag = np.maximum(1e-14, np.sum(a*directions, axis=-1)+soft)
    rows = np.arange(n)
    for _ in range(iterations):
        residual = (a @ z[..., None])[..., 0]-b-soft*dual
        step = np.maximum(-dual, residual/diag)
        j = np.argmax(step*step*diag, axis=1)
        alpha = step[rows, j]
        if np.max(abs(alpha)*np.sqrt(diag[rows, j])) <= 1e-7:
            break
        z -= alpha[:, None]*directions[rows, j]
        dual[rows, j] += alpha
    return z, soft*dual


def bspline_weights(times: Array, spacing: float) -> tuple[Array, Array]:
    """Uniform cubic B-spline basis [H,L] and its time derivative [H,L]."""
    s = times/spacing
    knots = np.arange(-1, int(np.floor(s.max()))+3)
    u = s[:, None]-knots
    z = abs(u)
    outer = np.maximum(0., 2.-z)
    b = np.where(z < 1., (4.-6.*z*z+3.*z**3)/6., outer**3/6.)
    db = np.where(z < 1., -2.*z+1.5*z*z, -.5*outer**2)
    return b, np.sign(u)*db/spacing


class B5_APF_LTV_MPC(B2_ImprovedAPF):
    """Moving B-spline field preview and local time-varying constrained trackers."""
    name = "B5_APF_LTV_MPC"

    def _reset(self) -> None:
        super()._reset()
        self.count, self.horizon = 5, 10
        self.times = DT*np.arange(1, self.horizon+1)
        self.model = GuidanceModel(self.times)
        self.spline_dt = .60
        self.spline, self.d_spline = bspline_weights(self.times, self.spline_dt)
        self.steps = np.arange(-1, self.spline.shape[1]-1)*self.spline_dt
        block = np.kron(np.tri(self.count), np.eye(2))
        self.accumulation = block
        self.box = np.vstack((np.eye(2*self.count), -np.eye(2*self.count), block, -block))
        self.rate = np.tile([.087, .115], self.count)
        self.previous_prediction: Array | None = None
        self.estimate: Array | None = None
        self.disturbance = np.zeros((self.n, 2))
        self.last_fix: Array | None = None
        self.authority = np.tile([.2, -1.22], self.count)
        self.qp_failures = 0
        self.max_peer_slack = 0.
        self.min_predicted_peer = np.inf

    def _reference(self, f: Fix, field: Field) -> tuple[Array, Array]:
        """Adapted virtual particles and cubic moving preview, [N,H,2]."""
        capped = attraction(f.p-field.target, .70, .75, capped=True)
        v = field.feed + capped + .22*(field.feed-f.v)+field.repulsion
        lo, hi = self.chart.bounds(f.p[:, 0], max(f.radius))
        scale = np.clip((hi-lo)/(2*.69), 0., 1.)**3
        for d, sign in ((f.p[:, 1]-lo, 1.), (hi-f.p[:, 1], -1.)):
            _, outward = bank_field(np.maximum(.06, d), .69, .22, .0015, .001)
            v[:, 1] += sign*scale*np.minimum(.105, outward)
        # Extend the live slot tangent with a vanishing initial correction.
        # The initial knot derivative follows the cooperative field. Subsequent
        # knots blend toward the moving slot instead of a fixed waypoint.
        v = .50*v + .50*field.velocity
        t = self.steps[:, None]
        relaxation = 1.35*(1.-np.exp(-t/1.35))
        anchors = (f.p[:, None, :] + t*field.feed[:, None, :]
                   + relaxation*(v-field.feed)[:, None, :])
        return self.spline @ anchors, self.d_spline @ anchors

    def _constraints(self, f: Fix, start: Array, cap: float, nominal: Array, gamma: Array,
                     base: Array) -> tuple[Array, Array, Array]:
        """Local cumulative boxes and tangent support rows against peer broadcasts."""
        n, h, _, m = gamma.shape
        z0 = np.tile(start, (1, self.count))
        upper = np.tile([cap, 1.22], self.count)
        rate = np.broadcast_to(self.rate, z0.shape)
        a = [np.broadcast_to(self.box, (n, len(self.box), m))]
        b = [np.concatenate((rate, rate, upper-z0, z0-self.authority), axis=1)]
        # For each pair i,j, freeze j's entire time-indexed prediction at the
        # same Jacobi iteration. Own correction d = dbar + G_i(du-du_nom).
        i, j = np.where(~np.eye(n, dtype=bool))
        d = nominal[i]-nominal[j]
        distance = norm(d)
        if np.any(distance < 1e-8):
            raise ValueError("coincident nominal peer trajectory")
        rows = -(d[..., None]*gamma[i]).sum(axis=-2)
        rhs = .5*(distance**2-(self.peer+.085)**2)+(rows @ base[i, :, None])[..., 0]
        a.append(rows.reshape(n, -1, m))
        b.append(rhs.reshape(n, -1))
        # Apply the same tangent construction to each forecast contact.
        if len(f.obstacles):
            d = nominal[:, None, :, :]-f.forecast(self.times).transpose(1, 0, 2)
            rows = -(d[..., None]*gamma[:, None, ...]).sum(axis=-2)
            radius = f.radius[:, None]+f.obstacles[:, 4]+self.margin+.06
            rhs = (.5*((d*d).sum(axis=-1)-radius[:, :, None]**2)
                   + (rows @ base[:, None, :, None])[..., 0])
            a.append(rows.reshape(n, -1, m))
            b.append(rhs.reshape(n, -1))
        lo, hi = self.chart.bounds(nominal[..., 0], float(max(f.radius))+.10)
        shift = (gamma[..., 1, :] @ base[:, :, None])[..., 0]
        a.extend((gamma[..., 1, :], -gamma[..., 1, :]))
        b.extend((hi-nominal[..., 1]+shift, nominal[..., 1]-lo-shift))
        mat, rhs = np.concatenate(a, axis=1), np.concatenate(b, axis=1)
        soft = np.full_like(rhs, 1./800.)
        soft[:, :len(self.box)] = 0.
        return mat, rhs, soft

    def _plan(self, f: Fix) -> Array:
        field = self._field(f)
        p_ref, v_ref = self._reference(f, field)
        if self.estimate is None:
            self.estimate = f.v.copy()
        else:
            acceleration = (self.previous-self.last_fix)/np.array([.48, .73])
            self.estimate, self.disturbance = observer_step(
                self.estimate, self.disturbance, f.v, acceleration, DT, 3.6, 1.9)
        self.last_fix = f.v.copy()
        bias = np.clip(.30*self.disturbance, -.063, .063)
        start = polar(self.previous)
        cap = (.962 if norm(field.feed).mean() > .94*self.cap else .895)*self.cap
        if self.previous_prediction is None:
            sequence = np.repeat(start[:, None, :], self.horizon, axis=1)
        else:
            sequence = self.previous_prediction[:, np.r_[1:self.horizon, self.horizon-1]].copy()
        sequence[:, self.count:] = sequence[:, self.count-1:self.count]
        base = np.diff(np.concatenate((start[:, None, :], sequence[:, :self.count]), axis=1),
                       axis=1).reshape(self.n, -1)
        pred = self.model.rollout(f, sequence, bias)
        gv, gp = self.model.sensitivity(pred, self.count)
        gamma = np.concatenate((gv, gp), axis=2).reshape(self.n, -1, 2*self.count)
        residual = np.concatenate((pred.velocity-v_ref, pred.position-p_ref), axis=2)
        residual = residual.reshape(self.n, -1)-(gamma @ base[..., None])[..., 0]
        weights = np.tile([1., 1., .42, .60], self.horizon)
        penalties = self.cfg["control"]*np.tile([1., .46], self.count)
        h, g = condensed(gamma, residual, weights, penalties)
        # The waypoint receiver adds delay and unmodelled sway. Anchor the
        # absolute command sequence to the spline tangents as well as tracking
        # the model outputs. Otherwise small course errors can drive an
        # oscillation through the lagged loop even in straight open water.
        prior = np.tile(start, (1, self.count))-polar(v_ref[:, :self.count]).reshape(self.n, -1)
        command_cost = self.cfg["control"]*np.tile([2., 3.], self.count)
        lhs = self.accumulation.T*command_cost
        h += 2.*lhs@self.accumulation
        g += 2.*(prior@lhs.T)
        a, b, soft = self._constraints(f, start, cap, pred.position, gp, base)
        du, slack = local_qps(h, g, a, b, soft)
        # Ensure true box admissibility even if the iteration cap is reached.
        steps = np.clip(du, -self.rate, self.rate).reshape(self.n, self.count, 2)
        solution = np.clip(start[:, None, :]+np.cumsum(steps, axis=1), (.20, -1.22), (cap, 1.22))
        self.previous_prediction = solution[:, np.minimum(np.arange(self.horizon), self.count-1)]
        checked = np.diff(np.concatenate((start[:, None, :], solution), axis=1),
                          axis=1).reshape(self.n, -1)
        residual_max = float(np.max((a @ checked[..., None])[..., 0]-b-slack, initial=0.))
        self.qp_failures += int(residual_max > 1e-4)
        block = slice(len(self.box), len(self.box)+(self.n-1)*self.horizon)
        peer_slack = float(np.max(slack[:, block], initial=0.))
        self.max_peer_slack = max(self.max_peer_slack, peer_slack)
        p = self.model.rollout(f, self.previous_prediction, bias).position
        i, j = np.triu_indices(self.n, 1)
        nonlinear = float(np.min(norm(p[i]-p[j]), initial=np.inf))
        self.min_predicted_peer = min(self.min_predicted_peer, nonlinear)
        self.diagnostics.update(qp_residual=residual_max, unresolved_qps=self.qp_failures,
                                peer_slack=peer_slack, predicted_peer=nonlinear,
                                observer_bias=float(norm(bias).max()))
        return cartesian(solution[:, 0])

