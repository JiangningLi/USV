"""Check synthetic regressions without a running agent, network, or file writes.

Use the documented isolated invocation in unified_interface_spec.md. This checks
the read-only field checkout at the pinned revision. No fleet service is started.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def deny_io(event: str, args: tuple[Any, ...]) -> None:
    """Reject network, process, device and write access by imported code."""
    if event.startswith(
        (
            "socket.",
            "subprocess.",
            "os.exec",
            "os.spawn",
            "os.fork",
            "os.system",
            "os.rename",
            "os.remove",
            "os.mkdir",
            "os.rmdir",
            "os.chmod",
            "os.link",
            "os.symlink",
            "os.truncate",
        )
    ):
        raise RuntimeError(event)
    if event == "open":
        flags = args[2]
        if (
            isinstance(flags, int)
            and flags
            & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC)
        ) or str(args[0]).startswith(("/dev/tty", "/dev/serial", "/dev/bus/usb")):
            raise RuntimeError("write or device access denied")


def main() -> None:
    if not sys.flags.isolated or not sys.dont_write_bytecode or not __debug__:
        raise SystemExit("Use isolated Python with -I -B and assertions enabled")
    interfaces = [
        s.split(":")[0].strip()
        for s in Path("/proc/net/dev").read_text().splitlines()[2:]
    ]
    if interfaces != ["lo"]:
        raise SystemExit("Use unshare -Urn with an isolated network namespace")
    field = Path(__file__).resolve().parents[3] / "USV_v4_field"
    sys.addaudithook(deny_io)
    import yaml

    sys.path.insert(0, str(field))
    from core.fleet_link import RealFleetLink, SimFleetLink
    from core.formation_controller import FormationController
    from core.geo import (
        compass_deg_to_enu_yaw,
        enu_to_latlon,
        enu_yaw_to_compass_deg,
        latlon_to_enu,
    )
    from core.geofence import GeofenceManager
    from core.hydrodynamics import FossenUSV6DOF, HydroEnvironment, USV6DOFState
    from core.mission_loader import MissionManager
    from core.recorder import FormationRecorder
    from core.v6_online import V6OnlineController

    cfg = yaml.safe_load((field / "config_v6_field.yaml").read_text())
    lat, lon = cfg["origin"]["lat"], cfg["origin"]["lon"]
    for angle, yaw in zip((0, 90, 180, 270), (math.pi / 2, 0, -math.pi / 2, -math.pi)):
        assert math.isclose(compass_deg_to_enu_yaw(angle), yaw)
        assert math.isclose(enu_yaw_to_compass_deg(yaw), angle)
    for point in ((3.75, 0), (23.2, -3.5), (24.5, 3.5)):
        recovered = latlon_to_enu(*enu_to_latlon(*point, lat, lon), lat, lon)
        assert math.dist(point, recovered) < 1e-7
    print("Geodesy and compass fixtures passed")

    mission = MissionManager(lat, lon)
    mission.load_v6_scenario("v6_head_on")
    poses = mission.simulation_poses()
    assert mission.duration_s == 36.0 and len(poses) == 4
    assert poses["usv0"] == (3.75, 0, 0) and poses["usv3"] == (22.7, 0, math.pi)
    for bid, sign in (("usv1", 1), ("usv2", -1)):
        assert math.dist(poses[bid], (1.875, sign * 1.25 * math.sqrt(3) / 2, 0)) < 1e-9
    sim = SimFleetLink(cfg)  # unstarted pure software simulation
    sim.sim_teleport(poses)
    obs = sim.get_states()
    sim.step_once(0.02)
    assert all(math.isclose(s.last_rx_ts, 0.02) for s in sim.get_states().values())
    stale = {bid: replace(st, link_age_s=0.501) for bid, st in obs.items()}
    decision = V6OnlineController().step(stale, 0.1, 0.1, 44)
    assert decision.status == "ABORTED"
    assert set(decision.commands.values()) == {(0.0, 0.0)}
    print("3+1 poses, 20 ms snapshot and stale-data abort passed")

    for pair in ((1, 0.1), (0.1, 1)):
        st = USV6DOFState()
        env = HydroEnvironment(wave_height_m=0, wind_speed_mps=0)
        FossenUSV6DOF().step(st, *pair, env, 0, 0.02)
        assert (pair[1] - pair[0]) * st.r > 0 and st.u > 0
        assert math.isclose(abs(st.r), 0.01567464114832536)
        print("Differential pair", pair, "u and r", st.u, st.r)
    assert math.isclose(
        FossenUSV6DOF.pwm_to_norm(FossenUSV6DOF.norm_to_pwm(0.5)), 175 / 375
    )

    # Only the decoder function is called. Its context has no sockets or workers.
    ctx = SimpleNamespace(
        _read_health=RealFleetLink._read_health,
        _manual_modes=set(),
        _gps_last_ts={},
        _gps_glitch_cnt={},
        origin_lat=lat,
        origin_lon=lon,
    )
    for middle, right in ((0, 1750), (1500, 1500)):
        vessel = replace(obs["usv0"])
        packet = {
            "lat": lat,
            "lon": lon,
            "rc_out": [1600, middle, 1750],
            "heading_deg": 90,
            "speed_mps": 0.5,
            "gps_stamp_s": 1.0,
        }
        before = time.time()
        RealFleetLink._apply_rx_telemetry(ctx, "usv0", vessel, packet)
        assert (vessel.pwm_left, vessel.pwm_right) == (1600, right)
        assert before <= vessel.gps_stamp_s <= time.time()
    print("PWM ambiguity and epoch substitution reproduced")

    # Only the pure order predicate is extracted. No ROS agent is imported.
    raw = (field / "onboard/usv_mavros_agent.py").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "b56789c1022f06125f633bf87ecd9b7ba163f512427e3e0eaa477dc7541f05c8"
    )
    src = ast.parse(raw)
    methods = [
        x
        for x in ast.walk(src)
        if isinstance(x, ast.FunctionDef) and x.name == "_accept_command"
    ]
    assert len(methods) == 1
    ns: dict = {}
    exec(  # noqa: S102 - only the pinned pure predicate above
        compile(ast.Module(body=methods, type_ignores=[]), "order_predicate", "exec"),
        ns,
    )
    owner = SimpleNamespace(last_command_id=0)
    pairs = [
        ("goto_global", 10),
        ("goto_global", 10),
        ("goto_global", 9),
        ("hold", 11),
        ("hold", 11),
        ("hold", 10),
    ]
    assert [
        ns["_accept_command"](owner, {"cmd": cmd, "command_id": str(seq)})
        for cmd, seq in pairs
    ] == [True, False, False, True, True, False]
    assert (
        len(FormationRecorder._headers(FormationRecorder.__new__(FormationRecorder)))
        == 151
    )
    print("Ordering, HOLD retry and recorder structure passed")

    # Use an in-memory sink to verify the actual lookahead and clipping routine.
    calls = []
    geofence = GeofenceManager()
    geofence.set_from_polygon(cfg["experiment"]["outer_polygon_m"], 0.5)
    controller = SimpleNamespace(
        lookahead_s=0.55,
        controller_mode="v6_online",
        state="RUNNING",
        geofence=geofence,
        _last_targets={},
        _last_dispatched_vel={},
        fleet=SimpleNamespace(send_goto=lambda *xs: calls.append(xs)),
    )
    for x, vx, vy in ((3.75, 0.3, 0.4), (24.45, 0.5, 0)):
        st = replace(obs["usv0"], east_m=x, north_m=0, yaw_rad=0)
        FormationController._dispatch_velocity_target(
            controller,
            "usv0",
            st,
            {"x": x, "y": 0},
            vx,
            vy,
            1.15,
            allow_ahead_blend=False,
        )
    assert math.dist(calls[0][1:4], (4.2, 0.6, 0.5)) < 1e-9
    assert round(enu_yaw_to_compass_deg(calls[0][-1]), 2) == 36.87
    assert calls[1][1:] == (24.45, 0, 0, 0)
    print("Dispatcher lookahead and edge clipping passed")


if __name__ == "__main__":
    main()
