"""Acquisition-clock errors, delivery and causal v1 snapshots.

Pre-generated *errors* are independent of plant trajectories. Sampling reads
only the current state. The first synchronized fix is available at launch.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .fossen_plant import Array, RADIUS
from .scenarios import Scenario
from .types import (CONTROL_NS, SCHEMA, Sample, SensorObservation, TrafficTrack,
                    VesselState)


def navigation(state: Array) -> Array:
    """Private noiseless navigation channels [N,6], excluding thrust and load states."""
    fix = state[:, :6].copy()
    yaw = fix[:, 2]
    yaw[:] = (yaw + np.pi) % (2 * np.pi) - np.pi
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = state[:, 3], state[:, 4]
    fix[:, 3], fix[:, 4] = c*u - s*v, s*u + c*v
    return fix


@dataclass(frozen=True, slots=True)
class Packet:
    capture_tick: int
    delivery_tick: int
    sequence: int
    members: Array  # [N,6] immutable numeric acquisition
    tracks: Array  # [M,4] ENU positions and velocities


class Sensors:
    """Local 50 Hz receiver and slower delayed fleet stream on the same timeline."""

    def __init__(self, case: Scenario, controls: int) -> None:
        self.mission = case.mission
        self.profile = p = case.sensor
        if (p.period_ticks < 1 or p.delay_ticks < 0 or min(p.position_bound_m, p.velocity_bound_mps,
                p.yaw_bound_rad, p.rate_bound_radps) < 0):
            raise ValueError("invalid profile")
        self.queue: deque[Packet] = deque()
        self.delivered: Packet | None = None
        self.last_tick = -1
        self.dropped: list[tuple[int, str]] = []
        self.radius = tuple(d.radius for d in case.drivers)
        count = 1 + (controls - 1) // p.period_ticks
        seeds = np.random.SeedSequence([case.seed, int(case.name[1:]), case.n, 57]).spawn(2)
        a, b = (np.random.default_rng(seed) for seed in seeds)
        self.amplitudes = np.array((p.position_bound_m, p.position_bound_m, p.yaw_bound_rad,
                                    p.velocity_bound_mps, p.velocity_bound_mps, p.rate_bound_radps))
        self.nav_noise = a.uniform(-1., 1., (count, case.n, 6)) * self.amplitudes
        self.track_noise = b.uniform(-1., 1., (count, len(self.radius), 4)) * self.amplitudes[[0,1,3,4]]
        self.raw: list[Packet] = []

    def acquire(self, tick: int, state: Array, traffic_xy: Array, traffic_v: Array) -> Array:
        """Update one [N,6] local fix. Queue [M,4] contact packets at their own rate."""
        if tick != self.last_tick + 1:
            raise ValueError("sensor clock skipped or moved backwards")
        self.last_tick = tick
        p = self.profile
        j = tick // p.period_ticks
        # Local navigation is acquired on each 20 ms tick with bounded bias
        # refreshed at the source rate. The centralized stream is decimated.
        nav = navigation(state) + self.nav_noise[j]
        nav[:, 2] = (nav[:, 2] + np.pi) % (2 * np.pi) - np.pi
        if tick % p.period_ticks == 0:
            tracks = np.column_stack((traffic_xy, traffic_v)) + self.track_noise[j]
            frame = Packet(tick, tick + (p.delay_ticks if tick else 0), j, nav.copy(), tracks)
            frame.members.setflags(write=False)
            frame.tracks.setflags(write=False)
            self.raw.append(frame)
            self.queue.append(frame)
        while self.queue and self.queue[0].delivery_tick <= tick:
            frame = self.queue.popleft()
            if self.delivered and (self.delivered.sequence >= frame.sequence
                                   or self.delivered.capture_tick >= frame.capture_tick):
                self.dropped.append((frame.sequence, "out_of_order"))
                continue
            self.delivered = frame
        return nav

    def snapshot(self, tick: int) -> SensorObservation:
        """Freeze just the newest delivered acquisition. No extrapolation or reseeding."""
        if tick != self.last_tick or self.delivered is None or tick % 10:
            raise ValueError("invalid decision cutoff")
        a = self.delivered
        at = tick * CONTROL_NS
        cap, rx = a.capture_tick * CONTROL_NS, a.delivery_tick * CONTROL_NS
        p = self.profile

        def sample(x: Array, amplitude: float) -> Sample:
            variance = amplitude ** 2 / 3.
            cov = (variance,) if len(x) == 1 else (variance, 0., variance)
            return Sample(tuple(map(float, x)), "measured", a.sequence, cap, rx, at - cap, cov)

        members = tuple(
            VesselState(label, RADIUS, sample(m[:2], p.position_bound_m),
                        sample(m[3:5], p.velocity_bound_mps), sample(m[2:3], p.yaw_bound_rad),
                        sample(m[5:6], p.rate_bound_radps), 3, None, None)
            for label, m in zip(self.mission.member_ids, a.members))
        traffic = tuple(
            TrafficTrack(f"t{j+1:04}", sample(m[:2], p.position_bound_m),
                         sample(m[2:], p.velocity_bound_mps), self.radius[j], "cooperative", cap)
            for j, m in enumerate(a.tracks))
        valid = p.coverage_loss_s is None or tick / 50 < p.coverage_loss_s
        return SensorObservation(SCHEMA, tick // 10, at, members, traffic,
                                 "available" if valid else "unavailable")


def initial_observation(case: Scenario) -> SensorObservation:
    """The synchronized launch fix, using the same acquisition code as a full run."""
    stream = Sensors(case, 1)
    xy, v = case.traffic(np.array([0.]))
    stream.acquire(0, case.initial_state, xy[0], v[0])
    return stream.snapshot(0)

