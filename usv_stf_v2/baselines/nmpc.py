"""B3. Coupled constrained nonlinear MPC by deterministic direct shooting.

Initializations include both pass sides, timing, a change of width and the
nominal slots. A bounded pattern search then adjusts each vessel's speed and
course sequence. This is a finite-budget local solver, with explicit elastic
restoration when no sampled trajectory satisfies every state inequality.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .common import Array, DT, Fix, Planner, approach_times, norm, order_column, staged
from .prediction import GuidanceModel, cartesian, chord_squared, polar


@dataclass(frozen=True, slots=True)
class Ranking:
    cost: Array  # [K] running plus terminal objective
    violation: Array  # [K] largest swept or node shortage in metres

    def best(self) -> int:
        """Feasible beats elastic, then worst deficit, then objective."""
        return int(np.lexsort((self.cost, self.violation))[0])


class B3_NMPC(Planner):
    """Forward speed-course shooting with time-indexed coupled separation rows."""
    name = "B3_NMPC"

    def _reset(self) -> None:
        self.times = np.r_[.2, .55, 1., np.linspace(1.6, self.cfg["preview"], 17)]
        self.model = GuidanceModel(self.times)
        self.column = order_column(self.slots, self._spacing(self.peer+.43))
        self.pairs = np.triu_indices(self.n, 1)
        self.solution: Array | None = None  # [N,H,2]
        self.intent = np.array([0., 0., self.pace])
        self.phase = self.lane = 0.
        self.elastic_steps = 0
        # Each local perturbation affects one labelled craft. Two signs for
        # each of speed and course. Include the exact incumbent in every set.
        basis = np.eye(2*self.n).reshape(-1, self.n, 1, 2)
        self.probes = np.concatenate((np.zeros_like(basis[:1]), basis, -basis), axis=0)
        self.probes *= np.array([.047, .065])
        self.probes = self.probes*np.exp(-self.times[:, None]/1.9)
        self.inc_limit = np.column_stack((.4*self.model.dt, .56*self.model.dt))

    def _goals(self, f: Fix) -> Array:
        """[K,3] initializations (deformation, lateral, speed) for joint search."""
        active = []
        ylimits = []
        near_gate = False
        fast = min(.90*self.cap, 1.32*self.pace)
        if self.chart.gate:
            a, b = self.chart.gate
            near_gate = (a-f.p[:, 0].max() < self.times[-1]*fast+2.
                         and f.p[:, 0].min() < b+1.)
        if len(f.obstacles):
            t = approach_times(f, self.pace)
            for j, (ox, oy, vx, vy, r) in enumerate(f.obstacles):
                if (ox < f.p[:, 0].min()-r-1.3 or
                        ox > f.p[:, 0].max()+(fast-vx)*self.times[-1]+r+1.4):
                    continue
                active.append(j)
                y = oy+vy*np.clip(t[j], 0., self.times[-1])
                radius = r+max(f.radius)+self.margin+self.cfg["buffer"]+.24+min(.9, 4.*abs(vy))
                ylimits.append([y+radius, y-radius])
        if not active and not near_gate:
            return np.array([[0., 0., self.pace]])
        speeds = [self.pace, .69*self.pace, fast]
        if near_gate and self.chart.half_width < float(max(f.radius))+.5:
            speeds = [.955*self.cap, self.pace]
        choices = [(q, 0., speed) for q in (0., 1.) for speed in speeds]
        if active:
            # Close successive arrivals can favour going around both on one
            # bank. Include individual and combined tangencies on both sides.
            sides = np.array(ylimits)
            near = np.argmin(t[active])
            extrema = (float(max(sides[:, 0])), float(min(sides[:, 1])))
            for s, j in ((1., 0), (-1., 1)):
                for q in (0., .66, 1.):
                    shape = staged(self.slots, self.column, q)
                    extent = float(np.max(-s*shape[:, 1]))
                    bound = self.chart.half_width-max(f.radius)-.21-float(np.max(s*shape[:, 1]))
                    lane = s*min(bound, max(0., s*extrema[j]+extent))
                    choices.append((q, lane, self.pace))
                    if q == 1.:
                        choices.extend((q, lane, speed) for speed in speeds[1:])
                        if abs(extrema[j]-sides[near, j]) > .3:
                            choices.append((q, float(sides[near, j]), self.pace))
        choices.append(tuple(self.intent))
        return np.asarray(choices)

    def _initializations(self, f: Fix, goals: Array) -> tuple[Array, Array, Array]:
        """Moving labelled initial guesses [K,N,H,2] at every prediction node."""
        times = np.r_[0., self.times][None, :]
        q = self.phase + np.clip(goals[:, 0, None]-self.phase, -.106*times, .106*times)
        lane = self.lane + np.clip(goals[:, 1, None]-self.lane, -.395*times, .395*times)
        offsets = staged(self.slots, self.column, q).transpose(0, 2, 1, 3)
        offsets[..., 0] += f.center[0]+goals[:, 2, None, None]*times
        offsets[..., 1] += lane[:, None, :]
        velocity = np.diff(offsets, axis=2)/self.model.dt[:, None]
        error = offsets[:, :, :1]-f.p[:, None, :]
        velocity += .59*error*np.exp(-self.times[:, None]/1.8)
        velocity[..., 0] = np.maximum(velocity[..., 0], .22)
        return polar(velocity), q[:, 1], lane[:, 1]

    def _project(self, u: Array, previous: Array, cap: float) -> Array:
        """Exact recursive box and slew projection for all [K,N,H,2] controls."""
        # Move the small time axis first to reduce the striding cost.
        out = np.ascontiguousarray(u.transpose(2, 0, 1, 3))
        np.clip(out, (.20, -1.25), (cap, 1.25), out=out)
        last = previous
        for now, limit in zip(out, self.inc_limit):
            np.maximum(now, last-limit, out=now)
            np.minimum(now, last+limit, out=now)
            last = now
        return out.transpose(1, 2, 0, 3)

    def _rank(self, f: Fix, controls: Array, previous: Array, goals: Array) -> Ranking:
        """Nonlinear time-indexed constraints and travel/formation/control cost."""
        pred = self.model.rollout(f, controls)
        pos = pred.position
        paths = np.empty((*pos.shape[:2], len(self.times)+1, 2))
        paths[:, :, 0] = f.p
        paths[:, :, 1:] = pos
        a, b = self.pairs
        delta = paths[:, a]-paths[:, b]
        d2 = chord_squared(delta[:, :, :-1], delta[:, :, 1:])
        peer = np.sqrt(np.min(d2, axis=(1, 2), initial=np.inf))
        violation = np.maximum(0., self.peer+.10-peer)
        lo, hi = self.chart.bounds(pos[..., 0], float(max(f.radius))+.11)
        bank = np.minimum(pos[..., 1]-lo, hi-pos[..., 1]).min(axis=(1, 2))
        violation = np.maximum(violation, -bank)
        if len(f.obstacles):
            forecast = f.forecast(np.r_[0., self.times])
            for j, obstacle in enumerate(f.obstacles):
                rel = paths-forecast[:, j]
                d2 = chord_squared(rel[:, :, :-1], rel[:, :, 1:])
                safe = f.radius+obstacle[4]+self.margin+self.cfg["buffer"]
                clearance = np.sqrt(d2.min(axis=-1))-safe
                violation = np.maximum(violation, -clearance.min(axis=1))
        center = pos.mean(axis=1, keepdims=True)
        shape_error = pos-center-self.slots[:, None, :]
        shape_cost = np.mean(np.sum(shape_error**2, axis=-1), axis=(1, 2))
        lateral = np.mean(center[..., 1]**2, axis=(1, 2))
        reference_speed = self.pace
        if self.chart.gate and self.chart.half_width < float(max(f.radius))+.5:
            a, b = self.chart.gate
            if a-f.p[:, 0].max() < 5. and f.p[:, 0].min() < b:
                reference_speed = .955*self.cap
        speed = np.mean((pred.velocity[..., 0]-reference_speed)**2, axis=(1, 2))
        inc = np.diff(controls, axis=2)
        first = controls[:, :, 0]-previous
        effort = np.mean(np.sum(inc*inc, axis=-1), axis=(1, 2))
        effort += np.mean(np.sum(first*first, axis=-1), axis=1)
        terminal = (center[:, 0, -1, 0]-f.center[0])/self.times[-1]
        deficit = np.maximum(0., reference_speed-terminal)
        # Penalize changes of the selected basin, while keeping the actual
        # optimized variables independent by hull and prediction stage.
        change = goals-self.intent
        cost = (.075*shape_cost + .043*lateral + 3.2*speed + 2.*deficit**2
                + self.cfg["control"]*effort + (change*change) @ np.array([.037, .017, .41]))
        return Ranking(cost, violation)

    def _plan(self, f: Fix) -> Array:
        goals = self._goals(f)
        if len(goals) == 1 and self.phase < 1e-9 and abs(self.lane) < 1e-9:
            self.intent = goals[0].copy()
        start = polar(self.previous)
        cap = (.97 if goals[:, 2].max() > .94*self.cap else .90)*self.cap
        raw, qnext, ynext = self._initializations(f, goals)
        if self.solution is not None and len(goals) > 1:
            # Shift the last accepted path by one decision on the unequal grid.
            shifted = np.array([[np.interp(self.times+DT, self.times, axis)
                                 for axis in craft.T] for craft in self.solution]).transpose(0, 2, 1)
            raw = np.concatenate((raw, shifted[None]), axis=0)
            goals = np.vstack((goals, self.intent))
            # The prior trajectory starts one step later as well. Advance
            # its shape and centre instead of freezing the reference clock.
            qnext = np.r_[qnext, qnext[-1]]
            ynext = np.r_[ynext, ynext[-1]]
        solutions = self._project(raw, start, cap)
        scores = self._rank(f, solutions, start, goals)
        best = scores.best()
        self.intent = goals[best].copy()
        self.phase, self.lane = float(qnext[best]), float(ynext[best])
        candidate = solutions[best]
        # A local nonlinear direct-search sweep around the best warm start.
        # No safety or scoring routine from the evaluator is called.
        trials = self._project(candidate[None]+self.probes, start, cap)
        scores = self._rank(f, trials, start, np.broadcast_to(self.intent, (len(trials), 3)))
        best = scores.best()
        self.solution = trials[best].copy()
        self.elastic_steps += int(scores.violation[best] > 1e-8)
        self.diagnostics.update(solver="elastic" if scores.violation[best] > 1e-8 else "feasible",
                                elastic_steps=self.elastic_steps, shortage_m=float(scores.violation[best]),
                                cost=float(scores.cost[best]), rollouts=len(trials)+len(solutions),
                                phase=self.phase, lane=self.lane)
        return cartesian(self.solution[:, 0])

