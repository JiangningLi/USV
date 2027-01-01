"""Additional full-horizon, direct-screw development checks outside the timed benchmark.

One direct writer throughout. The long verification does not consume any realized
future. The candidate policy knows only the two-contact support chosen at 18 s.
"""

from __future__ import annotations

from typing import Any
import hashlib

import route_benchmark as bench
import control_replay as cr
import fleet_geometry as fg
import shooting as dyn
import numpy as np

Array = fg.Array


def strict_stagger() -> dict[str, Any]:
    """Five preformed [N,8] states in a centre-only strip at straight trim through 7.4 s."""
    i = np.arange(5)
    layout = np.column_stack((-0.06 - 0.82 * i, 0.29 * (-1.0) ** i))
    state = np.zeros((371, 5, 8))
    state[0, :, :2] = layout
    state[0, :, 3] = 1.0
    state[0, :, 6] = 11.0
    trim = dyn.inverse(np.full((5, 2), 5.5))
    effort = np.broadcast_to(trim, (370, 5, 2)).copy()
    f = dyn.generalized(dyn.drive(effort))
    for k in range(370):
        state[k + 1] = dyn.rk4(state[k], f[k])
    a, b = np.triu_indices(5, 1)
    pos = state[..., :2]
    peer = dyn.swept((pos[:, a] - pos[:, b])[None])
    x = pos[..., 0]
    return dict(
        entries_by_s=(np.argmax(x >= 0, axis=0) * 0.02).tolist(),
        exits_by_s=(np.argmax(x >= 4.0, axis=0) * 0.02).tolist(),
        station_end_m=float(x[-1].min()),
        axial_min_mps=float(state[..., 3].min()),
        axial_max_mps=float(state[..., 3].max()),
        min_peer_m=float(peer.min()),
        max_y_m=float(abs(pos[..., 1]).max()),
        passive_axis_max=float(abs(state[..., [2, 4, 5, 7]]).max()),
        common_count=int(np.rint(trim[0, 0] * 400)),
        total_issued_N=float(f[0, 0, 0]),
        trace_sha256=hashlib.sha256(
            state.astype("<f8").tobytes() + effort.astype("<f8").tobytes()
        ).hexdigest(),
    )


def extract_prefix(p: dyn.Pulse, nmpc: bool) -> tuple[Array, Array]:
    """Recover all [branch,4,N,2] commands and [branch,41,N,8] states via the hard replay."""
    predicted, raw = dyn.replay(p)
    if not nmpc:
        return predicted, raw
    b, h, n = p.goals.shape[:3]
    solver, lb, ub, _ = dyn.problem(n, b, len(p.tracks), p.walls.shape[1])
    nodes = [(0, 0)] + [(branch, k) for branch in range(b) for k in range(1, h)]
    start = [np.r_[raw[j, k].ravel(), predicted[j, (k + 1) * 10].ravel()] for j, k in nodes]
    pars = [p.state, p.history[-1], p.walls, p.tracks, np.array([p.floor])]
    pars.extend(p.goals[j, k] for j, k in nodes)
    sol = solver(x0=np.concatenate(start), p=np.concatenate([v.ravel() for v in pars]), lbg=lb, ubg=ub)
    if not solver.stats()["success"]:
        raise ArithmeticError("multiple shooting did not converge")
    for r, (j, k) in zip(np.array(sol["x"]).reshape(len(nodes), -1), nodes):
        raw[j, k] = r[: n * 2].reshape(n, 2)
    raw[:, 0] = raw[0, 0]
    return dyn.replay(p, raw)


def complete_hold(packets: Array, nmpc: bool) -> dict[str, Any]:
    """Recover the benchmark's direct inputs, complete the two paths, check through 240 s.

    The long tail is a deterministic, measured-kinematics tracker in a single
    direct profile. The horizon and physical holds are identical on both routes.
    The verifier uses only relative motion of the complete forecast rectangles.
    """
    choice = fg.refuge(packets)
    probe = bench.refuge_probe(choice)
    prefix, commands = extract_prefix(probe, nmpc)
    checked = dyn.check_pulse(probe, prefix, commands)
    if not checked["valid"]:
        raise ArithmeticError("rejected local forecast")
    n, branches = len(probe.state), len(commands)
    ticks = int((choice["expiry_s"] - 20) * 50)
    times = np.arange(ticks + 1) * 0.02
    offset = choice["offset_m"]
    target = cr.refuge_reference(times, offset)
    t = np.clip(times / 20, 0.0, 1.0)
    vel = np.column_stack((0.575 * (1 - t), offset * 1.5 * t * t * (1 - t) ** 2))
    post = np.empty((branches, ticks + 1, n, 8))
    post[:, :41] = prefix
    acted = np.empty((branches, ticks, n, 2))
    acted[:, :40] = np.repeat(commands, 10, axis=1)
    step50 = dyn.transition()
    common = acted[:, 39].reshape(branches * n, 2).mean(1)
    for k in range(40, ticks):
        state = post[:, k].reshape(branches * n, 8)
        nav = cr.navigation(state)
        wish = vel[k] + 0.82 * (np.tile(target[k], (branches, 1)) - nav[:, :2])
        speed = np.linalg.norm(wish, axis=1)
        ray = wish / np.maximum(speed[:, None], 1.0e-12)
        if k >= 1000:
            speed.fill(0.0)
        nominal = np.column_stack((nav[:, :2] + ray, speed))
        raw, common = cr.receiver(nav, nominal, common, False)
        a = np.clip(raw, -1.0, 1.0)
        acted[:, k] = a.reshape(branches, n, 2)
        f = dyn.generalized(dyn.drive(a))
        post[:, k + 1] = np.asarray(step50(state.T, f.T)).T.reshape(branches, n, 8)
    issued = dyn.generalized(dyn.drive(acted))
    repeat = dyn.rk4(post[:, :-1].reshape(-1, 8), issued.reshape(-1, 2)).reshape(branches, ticks, n, 8)
    pos = post[..., :2]
    error = np.linalg.norm(pos - target[None], axis=-1)
    i, j = np.triu_indices(n, 1)
    peer = dyn.swept(pos[:, :, i] - pos[:, :, j])
    wall = np.minimum(np.minimum(pos[..., 0], 38.0 - pos[..., 0]), 4.0 - abs(pos[..., 1])) - 0.381
    env = fg.forecast(packets)
    # For every tick, hull and track, enclose both endpoints of both affine support faces.
    # Check the entire swept chord against this whole box, then subtract the occupied radii.
    forecasts = env[:, 0, None] + env[:, 1, None] * (times[None, :, None, None] + 20.0)
    lo = np.minimum(forecasts[0, :-1], forecasts[0, 1:])
    hi = np.maximum(forecasts[1, :-1], forecasts[1, 1:])
    pmin = np.minimum(pos[:, :-1], pos[:, 1:])[:, :, :, None]
    pmax = np.maximum(pos[:, :-1], pos[:, 1:])[:, :, :, None]
    distance = np.linalg.norm(
        np.maximum(0.0, np.maximum(lo[None, :, None] - pmax, pmin - hi[None, :, None])), axis=-1
    )
    results: dict[str, Any] = {}
    for j, name in enumerate(("primary", "brake")):
        results[name] = dict(
            peak_error_m=float(error[j].max()),
            bank_clearance_m=float(wall[j].min()),
            min_peer_m=float(peer[j].min()),
            full_tube_hull_clearance_m=float(distance[j].min() - 0.762),
            peak_yaw_rate=float(abs(post[j, ..., 5]).max()),
            peak_speed_mps=float(np.linalg.norm(post[j, ..., 3:5], axis=-1).max()),
            end_two_s_peak_mps=float(np.linalg.norm(post[j, -101:, :, 3:5], axis=-1).max()),
            first_post_prefix_issued=issued[j, 40, 0].tolist(),
        )
    results["integrity"] = dict(
        first_issued=checked["first_issued"],
        ticks=ticks,
        full_step_difference=float(abs(repeat - post[:, 1:]).max()),
        max_common_change=float(abs(np.diff(acted.mean(axis=-1), axis=1)).max()),
        expiry_s=choice["expiry_s"],
        trace_sha256=hashlib.sha256(
            post.astype("<f8").tobytes() + acted.astype("<f8").tobytes()
        ).hexdigest(),
    )
    return results


def coarse_failure(packets: Array, nmpc: bool) -> dict[str, Any]:
    """Deliberately extend the 0.8 s held-input diagnostic without a 50 Hz servo.

    Score each branch separately through the FIRST bank contact. Traffic is
    provably east during braking and the peer checks remain active on every tick.
    """
    choice = fg.refuge(packets)
    probe = bench.refuge_probe(choice)
    prefix, commands = extract_prefix(probe, nmpc)
    if not dyn.check_pulse(probe, prefix, commands)["valid"]:
        raise ArithmeticError("bad prefix")
    n = len(probe.state)
    times = np.arange(11001) * 0.02
    offset = choice["offset_m"]
    target = cr.refuge_reference(times, offset)
    t = np.clip(times / 20, 0.0, 1.0)
    vel = np.column_stack((0.575 * (1 - t), offset * 1.5 * t * t * (1 - t) ** 2))
    monitor = cr.StopMonitor(38.0, 4.0)
    step = dyn.transition()
    answers: dict[str, Any] = {}
    for j, name in enumerate(("primary", "brake")):
        state = prefix[j, -1].copy()
        history = np.repeat(commands[j, -1][None], 2, axis=0)
        for k in range(40, 11000):
            if k % 10 == 0:
                prev = history[-1].mean(1)
                goal = np.column_stack((target[k + 10], np.tile(vel[k + 10], (n, 1))))
                a = dyn.tracker(state, goal, prev)
                if k >= 1000:
                    u, v, r = state[:, 3:6].T
                    fu = 7.2 * np.clip(-3.6 * u, -0.53, 0.46) - 12 * v * r + (4.2 + 6.8 * abs(u)) * u
                    nr = -0.88 * 4.8 * r + 4.8 * u * v + (1.65 + 2.2 * abs(r)) * r
                    a = dyn.mix(np.column_stack((fu, nr)), prev)
            history[0], history[1] = history[1].copy(), a
            force = dyn.generalized(dyn.drive(a))
            next_state = np.array(step(state.T, force.T)).T
            if monitor.hit(k, np.stack((state[:, :2], next_state[:, :2]))):
                answers[name] = dict(
                    final_s=20.0 + (k + 1) / 50,
                    tick=k + 1,
                    upper_bank_touch=bool(next_state[:, 1].max() + 0.381 >= 4.0),
                    hold_ticks=k % 10 + 1,
                )
                break
            state = next_state
    return answers
