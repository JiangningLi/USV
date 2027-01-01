"""Strict v1 policy envelopes, freshness and whole-batch validation."""
from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import is_dataclass
from functools import lru_cache
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from .geometry import validate_chart
from .types import (
    MAX_AGE_NS, SCHEMA, FormationCommand, Mission, Sample, SensorObservation,
)

Message = Mission | SensorObservation | FormationCommand
KINDS = {"mission": Mission, "observation": SensorObservation, "decision": FormationCommand}
MAX_FRAME = 1 << 20
PSD_TOL = 1e-12


@lru_cache(None)
def _hints(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


def _decimal_field(key: str) -> bool:
    return key.endswith("_ns") or key in {"source_seq", "command_id", "decision_index"}


def _transform(value: Any, typ: Any, key: str, reading: bool) -> Any:
    """Type-directed codec. Only declared dataclass fields can cross the boundary."""
    origin, args = get_origin(typ), get_args(typ)
    if origin is Union and type(None) in args:
        if value is None:
            return None
        return _transform(value, args[0], key, reading)
    if is_dataclass(typ):
        hints = _hints(typ)
        if reading:
            if type(value) is not dict or value.keys() != hints.keys():
                raise ValueError(f"invalid fields in {typ.__name__}")
            return typ(**{k: _transform(value[k], t, k, True) for k, t in hints.items()})
        if type(value) is not typ:
            raise ValueError(f"wrong type in {key}")
        return {k: _transform(getattr(value, k), t, k, False) for k, t in hints.items()}
    if origin is tuple:
        variadic = len(args) == 2 and args[1] is Ellipsis
        if type(value) is not (list if reading else tuple) or (not variadic and len(value) != len(args)):
            raise ValueError(f"invalid tuple in {key}")
        return tuple(_transform(x, args[0 if variadic else i], key, reading)
                     for i, x in enumerate(value))
    if origin is Literal:
        if type(value) is not str or value not in args:
            raise ValueError(f"unknown enum in {key}")
    elif typ is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"invalid scalar in {key}")
        return float(value)
    elif typ is int:
        if reading and _decimal_field(key):
            if not isinstance(value, str) or not re.fullmatch(r"0|[1-9][0-9]{0,18}", value):
                raise ValueError(f"expected decimal in {key}")
            value = int(value)
        if type(value) is not int or not 0 <= value < 1 << 63:
            raise ValueError(f"invalid unsigned time or index in {key}")
        return str(value) if _decimal_field(key) and not reading else value
    elif type(value) is not typ or (typ is str and not value):
        raise ValueError(f"invalid type or empty string in {key}")
    return value


def validate_mission(mission: Mission) -> None:
    """Check the public geometry and v1 constraints once per session."""
    _transform(mission, Mission, "mission", False)
    n = len(mission.member_ids)
    a, b = mission.start_finish_s_m
    line = mission.channel.centerline_en_m
    length = sum(math.dist(u, v) for u, v in zip(line, line[1:]))
    if (n == 0 or len(set(mission.member_ids)) != n or len(mission.offsets_m) != n
            or len(set(mission.offsets_m)) != n or not 0 <= a < b <= length + 1e-9
            or min(mission.max_ground_speed_mps, mission.peer_distance_m,
                   mission.deadline_ns, mission.nominal_duration_ns, mission.decision_period_ns) <= 0
            or mission.traffic_margin_m < 0):
        raise ValueError("invalid mission membership, station or limits")
    validate_chart(mission.channel)


def _sample(sample: Sample, size: int, now: int, fresh: bool) -> None:
    if sample.capture_ns is not None and not 0 <= sample.capture_ns <= now:
        raise ValueError("future acquisition")
    if sample.rx_ns is not None and not 0 <= sample.rx_ns <= now:
        raise ValueError("future delivery")
    if sample.capture_ns is not None and sample.rx_ns is not None and sample.capture_ns > sample.rx_ns:
        raise ValueError("acquisition follows delivery")
    if sample.data is not None and len(sample.data) != size:
        raise ValueError("incorrect observation dimension")
    if (sample.quality == "missing") != (sample.data is None) and sample.quality != "invalid":
        raise ValueError("inconsistent missing sample")
    age = sample.age_upper_ns
    if age is not None and sample.capture_ns is not None and age < now - sample.capture_ns:
        raise ValueError("refreshed acquisition age")
    cov = sample.covariance
    if cov is not None:
        if (len(cov) != size * (size + 1) // 2 or min(cov[0], cov[-1]) < 0
                or (size == 2 and cov[0] * cov[2] - cov[1] ** 2 < -PSD_TOL)):
            raise ValueError("invalid covariance")
    if fresh and (sample.quality not in {"measured", "derived", "predicted"} or sample.data is None
                  or sample.capture_ns is None or sample.rx_ns is None or sample.source_seq is None
                  or age is None or age > MAX_AGE_NS or cov is None):
        raise ValueError("stale, missing or uncertain observation")


def validate_observation(obs: SensorObservation, mission: Mission | None = None, *,
                         fresh: bool = True, structural: bool = True) -> None:
    """Require immutable public records, correctly aligned slots and bounded ages."""
    if structural:
        _transform(obs, SensorObservation, "observation", False)
    ids = tuple(v.vessel_id for v in obs.members)
    tracks = tuple(t.track_id for t in obs.traffic)
    if (obs.schema != SCHEMA or len(set(ids)) != len(ids) or not ids
            or tuple(sorted(set(tracks))) != tracks or set(ids).intersection(tracks)
            or (mission and (mission.member_ids != ids
                             or obs.at_ns != obs.decision_index * mission.decision_period_ns))):
        raise ValueError("invalid schema, cutoff, membership or track order")
    if fresh and obs.traffic_coverage != "available":
        raise ValueError("traffic coverage lost")
    for v in obs.members:
        if (v.radius_m <= 0 or (v.hdop is not None and v.hdop < 0)
                or (fresh and v.fix_type is not None and v.fix_type < 3)):
            raise ValueError("invalid hull or fix")
        _sample(v.position_m, 2, obs.at_ns, fresh)
        _sample(v.ground_velocity_mps, 2, obs.at_ns, fresh)
        _sample(v.yaw_rad, 1, obs.at_ns, fresh)
        _sample(v.yaw_rate_radps, 1, obs.at_ns, fresh)
        if v.yaw_rad.data and not -math.pi <= v.yaw_rad.data[0] < math.pi:
            raise ValueError("yaw outside ENU convention")
    for t in obs.traffic:
        if (t.radius_bound_m <= 0 or t.last_detection_ns > obs.at_ns
                or (fresh and obs.at_ns - t.last_detection_ns > MAX_AGE_NS)):
            raise ValueError("invalid or stale traffic track")
        _sample(t.position_m, 2, obs.at_ns, fresh)
        _sample(t.ground_velocity_mps, 2, obs.at_ns, fresh)


def validate_command(cmd: FormationCommand, mission: Mission | None = None,
                     decision_index: int | None = None) -> None:
    """No partial emission or corrected IDs. Norm clipping belongs to dispatch."""
    _transform(cmd, FormationCommand, "decision", False)
    if (not cmd.member_ids or len(cmd.member_ids) != len(cmd.velocity_en_mps)
            or len(set(cmd.member_ids)) != len(cmd.member_ids)
            or (mission and cmd.member_ids != mission.member_ids)
            or (decision_index is not None and cmd.decision_index != decision_index)):
        raise ValueError("misindexed or partial formation command")


def _validate(message: Message) -> None:
    if isinstance(message, Mission):
        validate_mission(message)
    elif isinstance(message, SensorObservation):
        validate_observation(message, fresh=False, structural=False)
    else:
        validate_command(message)


def encode(message: Message) -> bytes:
    """Encode one v1 framed message, no extra keys or nonfinite JSON."""
    kind = next((name for name, cls in KINDS.items() if type(message) is cls), None)
    if kind is None:
        raise ValueError("not a policy wire object")
    item = _transform(message, KINDS[kind], kind, False)
    _validate(message)
    payload = json.dumps(dict(schema=SCHEMA, kind=kind, payload=item), allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_FRAME:
        raise ValueError("overlong record")
    return struct.pack(">I", len(payload)) + payload


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def decode(frame: bytes) -> Message:
    """Decode exactly one v1 frame and validate the recovered value."""
    if len(frame) < 4 or len(frame) - 4 != int.from_bytes(frame[:4], "big") or len(frame) > MAX_FRAME + 4:
        raise ValueError("truncated, overlong or trailing frame")
    data = json.loads(frame[4:].decode("utf-8"), object_pairs_hook=_unique)
    if (not isinstance(data, dict) or data.keys() != {"schema", "kind", "payload"}
            or data["schema"] != SCHEMA or type(data["kind"]) is not str or data["kind"] not in KINDS):
        raise ValueError("invalid envelope")
    msg = _transform(data["payload"], KINDS[data["kind"]], data["kind"], True)
    _validate(msg)
    return msg
