"""Admission of layouts, independent of all planners and performance metrics.

This privileged engineering check is run before releasing a case. Only the
orchestrator holds its result. A constructive bypass is weaker than a feasible
deadline, robust passage, service-level tracking or margin-complete recovery.
"""
from __future__ import annotations

from math import hypot
import numpy as np

from .fossen_plant import Array, RADIUS
from .geometry import edges, point_segment
from .scenarios import Qualification, Scenario


def spawn_reaction(s: Scenario) -> float:
    """Conservative seconds before a disk can touch any non-bank obstacle.

    Bound the relative closing speed by the sum of design speed caps. Banks
    (including end walls) and peers are checked by the full synchronous replay.
    """
    cap = s.mission.max_ground_speed_mps
    bound = s.duration_s
    for p in s.initial_xy:
        for d in s.drivers:
            dist = hypot(p[0] - d.start[0], p[1] - d.start[1]) - RADIUS - d.radius
            bound = min(bound, dist / (cap + hypot(*d.velocity)))
        for polygon in s.mission.channel.static_exclusions_en_m:
            for a, b in edges(polygon):
                bound = min(bound, (point_segment(p, a, b) - RADIUS) / cap)
    return bound


def _ease(t: Array, a: float, b: float) -> Array:
    f = np.clip((t - a) / (b - a), 0., 1.)
    return f**3 * (10. - 15.*f + 6.*f*f)


def _bypass(s: Scenario, side: float, speed: float, spacing: float) -> tuple[float, float] | None:
    """Deploy an ordered column, clear the final obstruction, restore and brake."""
    start, finish = s.mission.start_finish_s_m
    offsets = np.asarray(s.mission.offsets_m)
    column = np.zeros_like(offsets)
    order = np.lexsort((-offsets[:, 1], -np.round(offsets[:, 0], 8)))
    column[order, 0] = spacing * ((s.n - 1) / 2 - np.arange(s.n))
    # A reference brake lasting four seconds, plus exposure through the latest
    # threat when requested. Timing for this existence check can exceed a gate.
    arrival = (finish - start) / speed + 2.
    end = float(max(np.ceil(arrival + 4.), s.minimum_exposure_s))
    t = np.arange(round(end * 50) + 1) / 50.
    braking = np.clip(t - (arrival - 4.), 0., 4.)
    x = start + speed * (np.minimum(t, arrival) - braking**2 / 8.)
    deploy = _ease(x, start + .8, min(start + 11.5, s.passage_planes[0] - 1.))
    restore = _ease(x, min(finish - 7., s.passage_planes[1] + 4.5), finish - .8)
    q = (deploy - restore)[:, None, None]
    if not s.drivers and not s.mission.channel.static_exclusions_en_m and s.name != "S12":
        q[:] = 0.
    p = offsets + q * (column - offsets)
    p[:, :, 0] += x[:, None]
    p[:, :, 1] += side * q[:, :, 0]
    path = np.ascontiguousarray(np.concatenate((p[:-1], np.diff(p, axis=0) * 50.), axis=2))
    plant = s.plant(200, end)
    if plant.contact:
        return None
    hit = plant.kernel.bypass(path, plant.allocator.common)
    if hit != 0:
        return None
    reserve = float(plant.rows[:, :4].min())
    tail = float(plant.states[-1, :, 0].min()) - RADIUS
    if (reserve <= .005 or tail <= s.passage_planes[1]
            or np.max(np.abs(plant.states[-1, :, 0] - offsets[:, 0] - finish)) > .7):
        return None
    return reserve, end


def certify(s: Scenario, retry: int) -> Qualification | None:
    """Admit only with two seconds of reaction and a swept full-plant witness."""
    reaction = spawn_reaction(s)
    if reaction < 2.:
        return None
    lane = {"S2": 1.7, "S3": 2., "S4": 2.1, "S6": 2.66, "S7": 2.66, "S8": 3.62}
    lateral = lane.get(s.name, 1.95 if s.drivers else 0.)
    speed = .42 if s.name == "S5" else min(.58, s.trim_speed)
    candidates = [(lateral, speed, 1.4), (lateral, speed * .86, 1.58),
                  (-lateral, speed * .86, 1.44), (lateral, speed, 1.65)]
    for j, (side, pace, gap) in enumerate(candidates, 1):
        proof = _bypass(s, side, pace, gap)
        if proof is not None:
            return Qualification(reaction, *proof, retry, j)
    return None

