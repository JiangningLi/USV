"""Wire values from usv-stf/1.0 §§2.1–2.2, followed by evaluator-only records.

The planner boundary is exactly Mission and SensorObservation in, FormationCommand
out. Neither the simulation state nor any scoring record is a wire input.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Protocol, Tuple, Union

SCHEMA = "usv-stf/1.0"
Vec2 = Tuple[float, float]             # [2] east, north unless otherwise stated
Polyline = Tuple[Vec2, ...]           # [K, 2]
Quality = Literal["measured", "derived", "predicted", "stale", "invalid", "missing"]


@dataclass(frozen=True, slots=True)
class Sample:
    """Scalar or vector [D]. Value and its uncertainty belong to one acquisition."""
    data: Optional[Tuple[float, ...]]
    quality: Quality
    source_seq: Optional[int]
    capture_ns: Optional[int]         # translated to local mission clock, if bounded
    rx_ns: Optional[int]              # local arrival time on the same clock
    age_upper_ns: Optional[int]       # conservative at the enclosing snapshot time
    covariance: Optional[Tuple[float, ...]]  # upper triangle [D*(D+1)/2]


@dataclass(frozen=True, slots=True)
class VesselState:
    """One causal estimate. Extent is the configured conservative hull radius."""
    vessel_id: str
    radius_m: float
    position_m: Sample               # [2] EN
    ground_velocity_mps: Sample      # [2] EN, never inferred as speed along bow
    yaw_rad: Sample                  # [1] ENU, bow
    yaw_rate_radps: Sample            # [1] FLU z, planar approximation
    fix_type: Optional[int]
    satellites: Optional[int]
    hdop: Optional[float]


@dataclass(frozen=True, slots=True)
class TrafficTrack:
    """Only observable / cooperatively delivered contact information."""
    track_id: str
    position_m: Sample               # [2] EN
    ground_velocity_mps: Sample      # [2] EN
    radius_bound_m: float
    evidence: Literal["cooperative", "detection", "coasting"]
    last_detection_ns: int


@dataclass(frozen=True, slots=True)
class ChannelMap:
    """Surveyed or specified geometry only. Channel heading is CCW from east."""
    origin_lat_lon_deg: Vec2         # [2] latitude first, longitude second
    channel_zero_en_m: Vec2
    channel_yaw_rad: float
    centerline_en_m: Polyline
    outer_en_m: Polyline
    inner_en_m: Polyline
    static_exclusions_en_m: Tuple[Polyline, ...]


@dataclass(frozen=True, slots=True)
class Mission:
    channel: ChannelMap
    member_ids: Tuple[str, ...]      # [N], logical slot order
    offsets_m: Tuple[Vec2, ...]      # [N,2] nominal forward, port in formation axes
    start_finish_s_m: Vec2           # [2] increasing centerline arclength
    nominal_duration_ns: int
    deadline_ns: int                 # elapsed time from mission start
    max_ground_speed_mps: float
    peer_distance_m: float
    traffic_margin_m: float
    decision_period_ns: int


@dataclass(frozen=True, slots=True)
class SensorObservation:
    schema: str
    decision_index: int
    at_ns: int
    members: Tuple[VesselState, ...]  # [N] including explicit missing samples
    traffic: Tuple[TrafficTrack, ...] # [M] variable, sorted by local track ID
    traffic_coverage: Literal["available", "degraded", "unavailable"]

@dataclass(frozen=True, slots=True)
class FormationCommand:
    decision_index: int
    member_ids: Tuple[str, ...]
    velocity_en_mps: Tuple[Vec2, ...]   # [N,2], one per member
    request_stop: bool


@dataclass(frozen=True, slots=True)
class Header:
    schema: str
    session: str                      # orchestrator-generated, hidden from planner
    vessel_id: str
    command_id: int                   # positive and monotone across motion and HOLD
    decision_index: int
    issued_ns: int
    valid_until_ns: int               # exclusive motion deadline


@dataclass(frozen=True, slots=True)
class WaypointSpeedCommand:
    header: Header
    target_en_m: Vec2
    ground_speed_mps: float
    course_hint_rad: float            # advisory only, no yaw authority


@dataclass(frozen=True, slots=True)
class ThrusterCommand:
    """Software plant input. Positive values request forward propulsion."""
    header: Header
    port_norm: float
    starboard_norm: float


@dataclass(frozen=True, slots=True)
class HoldRequest:
    header: Header
    reason: Literal["operator", "fault", "timeout", "complete", "planner"]


@dataclass(frozen=True, slots=True)
class LinkStatus:
    """Supervisor and audit lane only, one record per monitored participant."""
    vessel_id: str
    connected: bool
    telemetry_rx_ns: Optional[int]
    fc_connected: bool
    fc_age_upper_ns: Optional[int]
    actual_mode: Optional[str]
    armed_reported: Optional[bool]
    rc_authority: Literal["auto", "manual", "unknown"]
    battery_v: Optional[float]
    speed_ack_mps: Optional[float]
    hold_ack_id: Optional[int]


@dataclass(frozen=True, slots=True)
class SafetyStopPolicy:
    max_nav_age_ns: int
    max_track_age_ns: int
    max_fc_age_ns: int
    max_link_gap_ns: int
    max_decision_age_ns: int
    hold_retry_ns: int
    hold_attempts: int
    hold_timeout_ns: int
    stop_speed_mps: float
    stop_dwell_ns: int
    require_traffic_coverage: bool


@dataclass(frozen=True, slots=True)
class Snapshot:
    observation: SensorObservation
    links: Tuple[LinkStatus, ...]


@dataclass(frozen=True, slots=True)
class Receipt:
    command_id: int
    vessel_id: str
    at_ns: int
    status: Literal["queued", "sent", "rejected", "expired", "unknown"]


@dataclass(frozen=True, slots=True)
class Advance:
    reached_ns: int
    terminal: bool                    # evaluation stop only, outside planner


Navigation = Union[WaypointSpeedCommand, HoldRequest]


class FormationPlanner(Protocol):
    def reset(self, mission: Mission) -> None: ...
    def decide(self, obs: SensorObservation) -> FormationCommand: ...


class NavigationAdapter(Protocol):
    """Shared passive interface. No mode, arm, teleport or clock control."""
    def snapshot(self, at_ns: int) -> Snapshot: ...
    def submit(self, batch: Tuple[Navigation, ...]) -> Tuple[Receipt, ...]: ...
    def close(self) -> None: ...


class SimAdapter(NavigationAdapter, Protocol):
    """Orchestrator only. One explicit scheduler owns simulated time."""
    def reset(self, scenario_handle: str, seed: int) -> None: ...
    def advance_to(self, until_ns: int) -> Advance: ...


class DirectPlant(Protocol):
    """Additional capability for software plants with guidance disabled."""
    def apply(self, batch: Tuple[ThrusterCommand, ...]) -> Tuple[Receipt, ...]: ...

# Same wire type. A "report" in an experiment is a delivered v1 TrafficTrack.
TrafficReport = TrafficTrack

DECISION_NS = 200_000_000
DISPATCH_NS = 100_000_000
CONTROL_NS = 20_000_000
MAX_AGE_NS = 500_000_000

# Evaluator lane. These records are deliberately excluded from the wire codec.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .harness import EpisodeTrace
    from .fossen_plant import Array, Contact


@dataclass(frozen=True, slots=True)
class StepMetrics:
    """One decision interval, including partial terminal exposure and idle windows."""
    decision_index: int
    start_s: float
    end_s: float
    physical_ticks: int
    control_ticks: int
    latency_ms: float | None
    deadline_missed: bool
    progress: float
    min_peer_gap_m: float
    min_traffic_gap_m: float
    min_bank_gap_m: float
    min_static_gap_m: float
    formation_error_m: float
    recovery_dwell_s: float
    energy_j: float


@dataclass(frozen=True, slots=True)
class Endpoint:
    """Scored survival and minimum labelled progress at a specified endpoint."""
    time_s: float
    survived: bool
    progress: float


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """One attempted mission. All arrays and timing diagnostics are evaluator-only."""
    scenario: str
    seed: int
    n: int
    layout: str
    rate_hz: int
    status: str
    elapsed_s: float
    survived: bool
    success: bool
    margin_complete: bool
    progress: float
    contact: "Contact | None"
    first_entry_s: float | None
    tail_exit_s: float | None
    recovery_time_s: float | None
    recovery_dwell_s: float
    min_peer_gap_m: float
    min_traffic_gap_m: float
    min_bank_gap_m: float
    min_static_gap_m: float
    formation_rms_m: float
    formation_peak_m: float
    residual_rms_m: float
    residual_peak_m: float
    max_map_error: float
    max_speed_mps: float
    max_yaw_rate_radps: float
    energy_j: float
    applied_jerk_rms: float
    raw_jerk_rms: float
    setup_ms: float
    latency_ms: tuple[float, ...]
    deadline_misses: int
    stop_reason: str | None
    stop_time_s: float | None
    protected_wait: bool
    wait_expiry_s: float | None
    uncovered_s: float
    steps: tuple[StepMetrics, ...]
    progress_history: "Array"  # [P+1] for exact paired endpoints
    trace: "EpisodeTrace | None"

    @property
    def deadline_miss_rate(self) -> float:
        return self.deadline_misses / max(1, len(self.latency_ms))

    def endpoint(self, time_s: float | None = None) -> Endpoint:
        """First-contact ticks are failures, including at exact endpoint equality."""
        t = self.elapsed_s if time_s is None else time_s
        if not 0 <= t <= self.elapsed_s + 1e-10:
            raise ValueError("extrapolation beyond scored exposure")
        x = min(t*self.rate_hz, len(self.progress_history)-1)
        i = int(x)
        j = min(i + 1, len(self.progress_history)-1)
        p = (1-x+i)*self.progress_history[i] + (x-i)*self.progress_history[j]
        return Endpoint(t, self.contact is None or self.contact.time_s > t + 1e-10, float(p))

