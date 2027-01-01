# Unified software interface for multi-USV formation control

**Proposed contract `usv-stf/1.0` · field source audit at `2773b465efd4029819ad52ddbd00bbd1b7cc6a15` · 2027-01-01 UTC**

The transferable control output is a **desired east/north ground-velocity vector per formation member**. A shared dispatcher converts it to a geofenced waypoint and ground speed. This matches the field software’s actual authority. A boat can drift sideways while pointing along the channel. Its measured ground velocity, bow heading, desired course, requested speed and speed accepted by the autopilot are five different quantities.

Use one planner executable and parameter hash for fast simulation, [independent Gazebo physics](platform_feasibility.md), firmware simulation and any later authorized integration. The adapter selects the plant and transport. Flight-controller HITL and sea trials are design targets only. Everything exercised here was offline. No field launcher, physical controller, radio, propulsion interface or field network peer was used.

[Typed messages](#2-typed-messages) · [Timing and frames](#3-coordinates-timing-and-causality) · [Field audit](#4-field-audit-and-legacy-interoperability) · [Command and safety behavior](#5-common-actuation-and-stop-behavior) · [Adapters](#6-backend-adapters) · [Logging](#7-logs-replay-and-comparison) · [Tests](#8-qualification-tests-and-findings)

## 1. Data flow and authority

```text
   public route + geometry + roles                   operator / fault inputs
               |                                              |
               v                                              v
  delivered sensor events -> estimate and align -> planner -> supervisor
           ^                            |                         |
           |                            +-- measured state -------+
           |                                                      |
           |                                      ENU waypoint + ground speed
           |                                                      |
           |                           +--------------------------+-------------------+
           |                           |                                              |
           |               guidance / allocation surrogate                field agent + Rover
           |                           |                                              |
           |                      twin screws                              servo output stream
           |                           |                                              |
           +--- sensor model / GNSS ---+--- Fossen OR Gazebo OR physical vessel ------+
                                               |
                                   audit truth, contacts, video
                                               |
                                      evaluator and archive
```

1. **Only the orchestrator** holds the adapter, clock control, scenario generator, traffic driver, origin registry, connection state and fault injection. An estimator sees delivered sensor events. The planner receives immutable value objects containing only the allowed observations, mission geometry and timing. A policy cannot invoke a simulator method, inspect a simulator object, read deployment status or choose a backend. In differentiable training, keep the computational graph inside the rollout model. Reconstructing immutable transport messages at a deployment boundary is separate from differentiable imagination.
2. A **single command writer** owns each controlled ID. The planner proposes an entire formation update. A separate safety supervisor can veto it or request HOLD. A shared dispatcher translates accepted updates. A tracker, firmware, or later physical propulsion chain owns allocation. The intruder has a different writer. Its future path is hidden, including in nominal scripted encounters.
3. **Use distinct processes and allowlisted inputs** for confirmatory runs. The policy has no ROS master, simulator sockets, scene files, true initial conditions, evaluation logs, model parameters selected by test seed, simulated clock controls or raw field configuration. Pass only the two policy inputs defined below and locally constructed mission time. Check that hidden scenario labels cannot be recovered from names, ordering, map IDs, filenames or per-episode seeds. For high-throughput in-process runs enforce the same allowlist and repeat matched episodes through the isolated boundary.
4. A direct normalized propeller action is useful for plant identification and controller ablations in software. Keep that profile separately labeled. A method evaluated with direct thrust requires a waypoint-mode evaluation before any claim of field interface compatibility. No field PWM command API is defined here.

## 2. Typed messages

The following Python blocks, concatenated in order, form the proposed interface. Both executed and resolved their dataclass type hints under the two local interpreters. They target Python 3.8 on the Noetic side and 3.11 on the planner side. Code defines the wire values and structural protocols. Decode-time validation, safety logic and driver implementation are separate work. All vectors are finite, immutable tuples in SI units. Angles are radians except fields explicitly in degrees. Times ending in `_ns` are integer nanoseconds.

### 2.1 Public mission and navigation data

```python
from dataclasses import dataclass
from typing import Literal, Optional, Protocol, Tuple, Union

SCHEMA = "usv-stf/1.0"
Vec2 = Tuple[float, float]             # [2] east, north unless otherwise stated
Polyline = Tuple[Vec2, ...]           # [K, 2]
Quality = Literal["measured", "derived", "predicted", "stale", "invalid", "missing"]


@dataclass(frozen=True)
class Sample:
    """Scalar or vector [D]. Value and its uncertainty belong to one acquisition."""
    data: Optional[Tuple[float, ...]]
    quality: Quality
    source_seq: Optional[int]
    capture_ns: Optional[int]         # translated to local mission clock, if bounded
    rx_ns: Optional[int]              # local arrival time on the same clock
    age_upper_ns: Optional[int]       # conservative at the enclosing snapshot time
    covariance: Optional[Tuple[float, ...]]  # upper triangle [D*(D+1)/2]


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class TrafficTrack:
    """Only observable / cooperatively delivered contact information."""
    track_id: str
    position_m: Sample               # [2] EN
    ground_velocity_mps: Sample      # [2] EN
    radius_bound_m: float
    evidence: Literal["cooperative", "detection", "coasting"]
    last_detection_ns: int


@dataclass(frozen=True)
class ChannelMap:
    """Surveyed or specified geometry only. Channel heading is CCW from east."""
    origin_lat_lon_deg: Vec2         # [2] latitude first, longitude second
    channel_zero_en_m: Vec2
    channel_yaw_rad: float
    centerline_en_m: Polyline
    outer_en_m: Polyline
    inner_en_m: Polyline
    static_exclusions_en_m: Tuple[Polyline, ...]


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class SensorObservation:
    schema: str
    decision_index: int
    at_ns: int
    members: Tuple[VesselState, ...]  # [N] including explicit missing samples
    traffic: Tuple[TrafficTrack, ...] # [M] variable, sorted by local track ID
    traffic_coverage: Literal["available", "degraded", "unavailable"]
```

`Sample` represents a value at the estimator’s stated epoch. For predictions, `capture_ns` and freshness retain the last **real acquisition** supporting the prediction. `at_ns` is the prediction epoch. A single prior propagated ten times remains one acquisition. A sample without a value has `data=None`. A missing quality flag, absent bounded age or unavailable required component makes that component ineligible for control. Preserve the raw packet separately. Zero, no measurement, invalid, too old, and unknown uncertainty have distinct representations. A selected profile may use a preregistered conservative uncertainty bound where a covariance is absent. It must never substitute zero variance.

Use the same public mission and centerline for all methods. Structure the reference as `p_i = c + R(theta) A(q) p_i^0` when required by the method. Here `p_i^0` is the slot in `offsets_m`. The controller may compute its own time scaling, deformations and derivatives. No future traffic, disturbance, privileged target solution or learned per-test schedule is part of `Mission`. Public order binds member IDs to slots once. A permutation of network arrivals cannot reassign the leader.

For a central GCS policy each member is a delivered cooperative estimate. For a distributed claim, instantiate one policy per boat, constrain peer delivery to the measured communication graph and use explicit missing samples. A central batch with simultaneous, lossless global state cannot support that claim. `traffic_coverage` refers to the declared sensing domain. An empty cooperative feed says nothing about unknown, uninstrumented vessels.

### 2.2 Command, safety and lifecycle contracts

```python
@dataclass(frozen=True)
class FormationCommand:
    decision_index: int
    member_ids: Tuple[str, ...]
    velocity_en_mps: Tuple[Vec2, ...]   # [N,2], one per member
    request_stop: bool


@dataclass(frozen=True)
class Header:
    schema: str
    session: str                      # orchestrator-generated, hidden from planner
    vessel_id: str
    command_id: int                   # positive and monotone across motion and HOLD
    decision_index: int
    issued_ns: int
    valid_until_ns: int               # exclusive motion deadline


@dataclass(frozen=True)
class WaypointSpeedCommand:
    header: Header
    target_en_m: Vec2
    ground_speed_mps: float
    course_hint_rad: float            # advisory only, no yaw authority


@dataclass(frozen=True)
class ThrusterCommand:
    """Software plant input. Positive values request forward propulsion."""
    header: Header
    port_norm: float
    starboard_norm: float


@dataclass(frozen=True)
class HoldRequest:
    header: Header
    reason: Literal["operator", "fault", "timeout", "complete", "planner"]


@dataclass(frozen=True)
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


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class Snapshot:
    observation: SensorObservation
    links: Tuple[LinkStatus, ...]


@dataclass(frozen=True)
class Receipt:
    command_id: int
    vessel_id: str
    at_ns: int
    status: Literal["queued", "sent", "rejected", "expired", "unknown"]


@dataclass(frozen=True)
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
```

`NavigationAdapter` is the only shared integration boundary needed for a future field gateway. A physical or wall-paced adapter has no `reset`, `advance_to` or `apply`. In a wall-paced run, the passive snapshot uses received events up to the specified local cutoff. An unpaced simulator can move only through its sole clock owner. A run declares one action profile before reset. Reject concurrent direct-thrust and waypoint writers. An end-of-episode signal stops the scheduler before another policy call. The evaluator records contact identity, time and cause separately.

**Mandatory validation at each boundary**

- Reject incompatible schema, duplicate IDs, missing or additional controlled IDs, slot changes, invalid enum values, non-finite values, Boolean-as-integer confusion, wrong dimensions, invalid times, negative uncertainty or non-positive hull size. Require symmetric positive semidefinite covariance when expanded, allowing numerical tolerance fixed in the manifest. For a two-vector use `(EE, EN, NN)`. For a scalar use one variance. Reject a self-intersecting or empty navigable map, an inner region outside the outer polygon, unsafe origins and ambiguous channel paths.
- Require a full, fresh, correctly indexed batch. Prevalidate all members before emit. Transport may partially succeed. Record receipts per boat and request a coordinated stop on a rejected, expired or missing mandatory member. A `sent` receipt establishes only a local transport event. The supervisor manages repeated HOLD and confirmation independently.
- Time, numeric range and validity checks run after serialization as well as before it. Use a single typed serializer, allowlisted fields and version negotiation before movement. JSON integers larger than the exact JavaScript integer range travel as decimal strings. The schema is carried in the internal envelope. The legacy agent expects its own flat JSON and has no version handshake.
- A HOLD latches until an explicit release through the supervisor. An expired motion command cannot become current again after a reset, retry, late computation or clock jump. A HOLD timeout changes the evidence state to unconfirmed. It never grants permission to resume. No planner message can arm a vessel, set a flight mode, select an RC channel or clear a stop.

### 2.3 Process boundary and compatibility

Use a local Unix stream between ROS/Python 3.8 and the planner runtime, or an in-memory implementation with the same message semantics. A proposed v1 stream record is a 4-byte unsigned big-endian length followed by one UTF-8 JSON object, at most 1 MiB. Frame it explicitly because stream reads can split or merge records. The object has exactly three root keys, `schema`, `kind` and `payload`. Kinds `mission`, `observation` and `decision` carry the corresponding dataclasses on the planner channel. Declare the exact v1.0 schema before reset. A reset replaces all local estimator and policy history. A new session uses a fresh stream. Never pass the session ID or backend profile to the policy.

Serialize dataclasses as objects, tuples as arrays, optional absence as JSON null and enumerations as their exact strings. Serialize every integer time, sequence and command-ID field as a decimal string, then parse, range-check and restore its declared integer type. Require any inner schema to agree with the envelope. Reject duplicate keys, unknown fields, extra bytes, mixed sessions, oversized records, duplicate commands and partial arrays. Make a float64 round trip for navigation and map values. Preserve exact source payloads in the recorder only. Bounded reads and writes cannot consume the independent safety watchdog.

A separate adapter channel may use `snapshot`, `waypoint`, `hold`, `thruster`, `receipt` and `advance` with the named typed objects. The orchestrator assembles a complete decision-indexed command batch before commit. The authority profile, single writer and peer identity are established out of band. A safety override supersedes the batch at the final execution boundary. Neither the existing UDP peer nor Rover understands these v1 envelopes. Only their respective adapter translates to those wire formats.

## 3. Coordinates, timing and causality

### Reference frames

Use the same local tangent-plane approximation as [core/geo.py, lines 23–57](../../USV_v4_field/core/geo.py). Freeze the origin and orientation in the run manifest. A change invalidates all current tracks, cached waypoints and the experiment.

| Quantity | Contract and round-trip checks |
|---|---|
| Geodetic origin | Latitude φ₀ and longitude λ₀ in degrees on the interface. Compute differences in radians. `E = 6378137 cos(φ₀) (λ−λ₀)` and `N = 6378137 (φ−φ₀)`. Inverse adds `N/R` and `E/(R cos φ₀)` to the respective radian coordinates. Scope this approximation to the small, surveyed local site. |
| Local world | Right-handed ENU. Positive yaw is counterclockwise from east, wrapped to `[−π,π)`. Compass heading is clockwise from true north, `(90 − degrees(ψ)) mod 360`. Headings 0, 90, 180, 270 map to π/2, 0, −π/2, −π. Record any compass reference, mounting offset, magnetic correction and GNSS antenna-to-hull lever arm separately. Never rotate twice. |
| Channel | For a straight channel, `c = R(−α)(p_EN − p₀)`, with forward along the channel and positive lateral to port. Rotate vectors and covariances as well. A bend uses arclength and the local left normal with continuous segment assignment. Transform the final target back to ENU. Retain absolute east for any explicitly east-projected metric. |
| Body | FLU, forward, port, up. `v_EN = R(ψ)[u_g,v_g]` and `[u_g,v_g] = R(−ψ)v_EN`. Relative flow in the plant subtracts current in the same frame. A water-relative state convention instead adds current once in kinematics. Declare the choice in the plant manifest. GPS gives ground velocity. Speed along bow, course over ground and speed through water cannot be interchanged. |
| Rover boundary | `P = [[0,1,0],[1,0,0],[0,0,−1]]` maps ENU to NED. `B = diag(1,−1,−1)` maps FLU to FRD. If `Q` rotates FLU body into ENU world, use `P Q Bᵀ` for FRD to NED. Transform body angular rates with `B`. Planar `r_FRD = −r_FLU`. At appreciable roll or pitch, compute yaw derivative from full attitude and angular rate. |
| Gazebo / ROS | Specify world-to-ENU, base_link-to-hull, sensor extrinsics, quaternion order and timestamps for every source. A ROS [Odometry message](https://github.com/ros/common_msgs/blob/noetic-devel/nav_msgs/msg/Odometry.msg) expresses pose in its header frame and twist in its child frame. Rotate a body twist once. Reject unsupported frames. A ground-truth odometer is a scoring input. |

### Clock contract

**Proposed standard comparison** uses one 200 ms decision, two 100 ms dispatch opportunities and ten 20 ms physical intervals. Fossen integrates one RK4 interval per 20 ms. Gazebo may take ten 2 ms rigid-body substeps per interval. A sensor has its own clock, delay, noise and dropout process. Do not resample a slow sensor into ten fictitious acquisitions. The historical V6 controller itself runs at 10 Hz. Keep exact V6 reproductions in a distinct 100 ms profile and match all methods within each comparison.

1. Record session, source clock domain, original source stamp, source sequence, arrival ordinal, local monotonic receive time, local cutoff time and time conversion uncertainty. Simulation time and local monotonic mission time use a declared epoch. Retain UTC only for correlation. A monotonic reading from another computer cannot be subtracted from a local monotonic reading.
2. For synchronized acquisition use `age_upper = t_cut − t_capture_est + uncertainty`. Otherwise use a bounded age reported at emission plus its quantization and queue allowance, a validated transport delay bound, and local residence `t_cut − t_rx`. Add each component once. Half an RTT is a historical estimate, insufficient as a guaranteed bound on asymmetric transport. Without a bound mark age unknown. A heading sample and a GNSS fix in the same datagram can have different ages.
3. At a cutoff, drain only arrived events. Process ties by recorded arrival order, then stable ID. Reject duplicate, future, out-of-order or implausible source acquisitions without refreshing freshness. Store reasons. Newer link activity can coexist with old position. If a sequence resets or the source clock jumps, invalidate until a new epoch is established. No acausal interpolation between past and future packets.
4. Freeze one snapshot for the planner. Validate its decision against the latest safety state before every dispatch. An unchanged command can receive a fresh wire ID at 100 ms only while the original decision lease, health and geometric checks still hold. Its validity ends at the next decision boundary at the latest. A delayed computation never backdates an action. A missed deadline invokes the registered stop policy. A new ping or duplicate command never extends a motion lease.
5. Apply commands only after their modeled or measured delivery. At each physical tick update lagged actuation, vessel dynamics, other traffic and swept clearance. Stop the mission clock at the first colliding interval or earlier engine contact. Log the exact terminal substep if available. Keep the final partial interval and its sensor and command history. If a run requires observing the subsequent stop, record a separate post-terminal stream.
6. Unpaced software tests may pause simulation for an answer with a bounded wall-time harness timeout. They must report timing separately. For real-time tests wall monotonic clocks own deadlines independently of paused or reset ROS simulation time. Avoid mixing accelerated `/clock` with an agent using real `time.monotonic()` watchdogs. Test accelerated runs through an injected clock or use wall pace and record missed deadlines.

### Observation firewall

| Information | Allowed use |
|---|---|
| Delivered navigation, cooperative observations, previously issued local decisions, known survey and formation | Estimation and planning, with ages and integrity. Earlier decisions remain policy memory. Missing messages remain missing. |
| GNSS and compass diagnostics, battery, link, RC, actual flight mode and HOLD acknowledgments | Estimator or supervisor as specified in the types. Any unavailable field remains explicitly unknown. |
| Unknown current, wind or disturbance | No exact values in the planner. A causal estimate from available samples and prior requests is permissible with its window, uncertainty and initialization frozen. |
| Other ships | A cooperative boat is a timestamped track. For non-cooperative traffic require an actual detection interface or a separately labeled synthetic sensor study. Associate before filtering. Propagate only for the prescribed coasting duration and increase uncertainty. On required-track loss request a stop. A disappearing track is no evidence of clearance. |
| Hidden tank state, forces, contacts, collision distances, scenario or seed, scripted traffic, future measurements, baseline solutions, reward, remaining steps to impact | Private plant, audit or evaluation streams only. Ground truth may trigger an evaluation stop at impact. It may never preemptively steer the policy. |

## 4. Field audit and legacy interoperability

All local source links below refer to the read-only [USV_v4_field tree](../../USV_v4_field/). This section describes observed code and documents. Sections 2, 3 and 5–8 specify the proposed safeguards and adaptations. Values from a configuration or handoff remain assumptions until independently verified.

### Fleet and launch paths

[HANDOFF.md, lines 10–30 and 66–78](../../USV_v4_field/HANDOFF.md) reports four 0.70 × 0.30 m differential-thrust boats, Pixhawk6C, ArduRover 4.4.0 (`9279df61`), UM982 GNSS/heading and Jetson NX or Nano running Noetic and MAVROS. The file reports only offline V6 regression, no V6 sea trial or Jetson timing. Pending items include vessel 1 connectivity and primary antenna, vessel 4 QGC forwarding, actual rate limits, stopping behavior, survey and deployment revision. No live inventory was attempted.

| Logical ID | Physical label, computer | Configured role | Historical agent UDP port |
|---|---|---|---:|
| `usv0` | Boat 1, NX | formation leader | 15100 |
| `usv1` | Boat 3, Nano | formation rear port | 15101 |
| `usv2` | Boat 4, NX | formation rear starboard | 15102 |
| `usv3` | Boat 2, Nano | separately driven traffic | 15103 |

This inventory supports three formation members plus one cooperative contact. A five-member experiment means five controlled boats **plus** any traffic. The new software manifest accepts variable `N` and `M`. The historical adapter rejects unsupported mappings, including a fifth physical unit. It cannot silently repurpose the intruder or synthesize a missing real boat.

- [start_sim.sh](../../USV_v4_field/start_sim.sh) and [start_hitl.sh](../../USV_v4_field/start_hitl.sh) are thin wrappers passing mode and extra arguments to [main.py, lines 34–170](../../USV_v4_field/main.py). The default is simulation using the classic YAML. Main selects `SimFleetLink`, `HitlFleetLink` or `RealFleetLink`, loads the mission and geofence, initializes virtual poses where allowed and starts the controller and GCS. A locked experiment suppresses saved geofence and origin overrides. Otherwise saved local state can change the geometry.
- Non-simulation paths can start the bidirectional [QGC relay](../../USV_v4_field/core/qgc_bridge.py). It selects one boat at a time between the 14560–14563 inputs and a local 14550 client because the fleet shares a system ID. The historical HITL link inherits real network discovery **and transmits commands to field endpoints**. Neither wrapper was run. Offline tests use separate private namespaces, explicit peers and no relay, broadcasts, serial devices, deployment utilities or field endpoints.
- [gcs/server.py, lines 113–212 and 920–1040](../../USV_v4_field/gcs/server.py) supplies local Flask/Werkzeug state and preflight APIs, staging, start, pause, stop, emergency HOLD, return to dock, simulation reconfiguration and recordings. Both YAML files set the web UI to loopback port 8090. The motion path is internal controller to fleet link. The main read endpoints are `/api/state` and `/api/preflight`. Mission operations are under `/api/mission/` and record retrieval under `/api/records`. The web API and [3D viewer](../../USV_v4_field/gcs/static/viewer3d.js) belong to presentation and supervision. A replay of their data cannot test newly computed actions.

### Configuration and control path

| Property | [config.yaml](../../USV_v4_field/config.yaml) | [config_v6_field.yaml](../../USV_v4_field/config_v6_field.yaml) |
|---|---|---|
| Default task | `classic`, head-on 3+1 avoided-trajectory CSV `combined_3plus1_avoided_50hz.csv` and 5 × 25 m fence template | `v6_online`, `v6_head_on`. Additional presets `v6_nominal`, `v6_oblique` and `v6_braking_weave`. |
| Timing | 20 Hz simulation, 10 Hz controller and command configuration | 50 Hz virtual-clock simulation, 10 Hz controller and command configuration, seed 1218, common forcing and speed gates |
| Stage | 0.60 m tolerance, 0.55 m/s | 0.20 m tolerance, 0.35 m/s |
| Navigation | Position gain 0.80, lookahead 0.55 s, controller cap 1.15 m/s | Same configuration, plus provisional V6 witness parameters |
| Safety | 1.05 m inter-USV distance, 0.48 m intruder margin, 0.50 m fence inset, enforced HOLD, fleet-wide fault response, 9.8 V low battery, 5 s link timeout | Same. The V6 online freshness gate is tighter. |
| Scene | 0.02 m simulated position noise | 0.02 m simulated position noise and current (−0.020, 0.015) m/s EN. Fixed eastbound **25 × 8 m** outer rectangle `[0,25] × [−4,4]`, inner `[0.5,24.5] × [−3.5,3.5]`. |

Both use the template origin `(22.3705900, 113.5315900)`. The UI preview’s separate −30° reference is unsuitable as a surveyed heading. The V6 lock ignores saved origin and geofence. Always record the actual geometry and transformation used.

[core/mission_loader.py, lines 509–559](../../USV_v4_field/core/mission_loader.py) builds a 36 s eastbound reference sampled at 10 Hz. The centroid runs from 2.50 to 21.95 m. Nominal 1.25 m radius offsets are `(1.25,0)` and `(−0.625,±1.082532)`, putting the leader at 23.20 m at the end. The head-on vessel starts at `(22.7,0)` heading west. Its separate script is hidden from the three-boat governor. The classic pre-avoided CSV must stay outside a causal online comparison.

[core/v6_online.py, lines 19–29, 81–148, 181–226 and 349–430](../../USV_v4_field/core/v6_online.py) accepts the three fixed formation IDs and optional live `usv3`. `Decision.refs` holds per-boat references, `commands` maps member IDs to `(vx,vy)` ENU velocity pairs, and `status` controls termination. The following historical definitions are valuable regression fixtures.

- Capture requires each specified slot error ≤ min(`E`, 0.20 m), speed ≤0.12 m/s, absolute yaw rate ≤5°/s, heading error ≤12°, connectivity, freshness, wall clearance and a nonnegative stopping witness. V6 uses `E=0.25 m`. The provisional stopping model is `d(v) = v(0.55+1.25) + v²/(2×0.55) + 0.08` m for nonnegative v. These delay, ramp, braking and drift assumptions have no field certification here.
- V6 rejects disconnected, invalid or over-age input. Its real-mode age is `max(gps_age_s, link_age_s) + 0.0005 rtt_ms`. Other modes use link age. Maximum is 0.50 s. A reversed shape orientation, speed above 1.15 m/s, absolute yaw rate ≥45°/s or failed fallback witness can abort. This age test alone does not validate fresh heading, rate or velocity.
- Per-vessel braking latches at projected east `x_i − q_ix ≥ 21.95 − 0.14`. Progress requires the minimum projection ≥ `21.95 − 0.25`. Completion also requires max slot error <0.30 m, all latched with maximum speed <0.06 m/s and shape spectral error <0.12 with no active passing side for at least 2 s. Deadline is 44 s. Preserve `COMPLETED`, `ABORTED`, `TIMEOUT` and `UNRECOVERED` separately.
- [core/formation_controller.py, lines 1213–1234 and 1289–1357](../../USV_v4_field/core/formation_controller.py) dispatches these vectors and drives the intruder separately. Terminal decisions request HOLD. The fixed IDs and V6 triangle tests cannot be used unmodified for five members.

### Wire codec and vessel state

The key read paths are [core/fleet_link.py, lines 37–127, 881–970, 1090–1243](../../USV_v4_field/core/fleet_link.py) and [onboard/usv_mavros_agent.py, lines 285–417, 454–510](../../USV_v4_field/onboard/usv_mavros_agent.py). The historical GCS listens on all interfaces at UDP 15000 in its networked modes. The agent listens on its configured port. Each datagram is one UTF-8 JSON object. The GCS reads up to 8192 bytes and the agent 4096. There is no v1 envelope, transport acknowledgment, authentication or session expiry in this codec. Discovery learns addresses from received traffic. Do not reuse discovery in an offline adapter.

| Direction and message | Exact fields and meaning |
|---|---|
| GCS → agent `goto_global` | `cmd, boat_id, ts, command_id, lat, lon, speed_mps, heading_deg`. Unix seconds, command ID as a decimal string, position in degrees, speed rounded to three decimals, compass heading to two. Pre-send requires a connected, armed, GUIDED state on the real link. |
| GCS → agent `hold` | `cmd, boat_id, ts, command_id`. Retry the same ID. A HOLD command clears the active goto. |
| GCS → agent `ping` and return `pong` | Ping includes `cmd, boat_id, ts, ping_ts`. Pong includes `type, boat_id, agent_port, ping_ts`. GCS ping period 0.5 s with offline discovery at 1.5 s intervals. Agent can broadcast after 3 s of GCS silence at most once per second. Ping does not refresh the navigation watchdog. |
| Agent → GCS `telem`, identity and supervision | `type, boat_id, agent_port, ts, hold_ack, fc_age_s, gps_age_s, heading_age_s, fc_connected, armed, mode, rc_ch1, rc_ch3, rc_ch5, rc_ch6, rc_out, battery_v` |
| Same `telem`, navigation and speed | `lat, lon, gps_fix, satellites, hdop, heading_deg, speed_mps, vx_enu_mps, vy_enu_mps, vel_valid, gps_stamp_s, gps_seq, imu_r_radps, sent_speed_mps`. Agent sends at 10 Hz. Reported ages round to 0.001 s and GPS time, ENU velocity and IMU rate to four decimal places. |

`next_command_id()` computes `max(last + 1, time.time_ns())`. The agent requires a strictly newer integer for motion. It allows a repeat of the latest HOLD, rejects older positive HOLD IDs and has a legacy missing/zero HOLD exception. Use only positive IDs and unique command meanings in the new boundary. The sequence check happens **before** navigation readiness. A new goto may therefore consume its ID without becoming active. It has no per-command positive ACK. A later higher ID can supersede a HOLD if the supervisor fails to suppress it. On an epoch change, flush old queues, preserve a monotone high-water mark and require explicit resynchronization. A legacy packet lacks the v1 lease, so end-to-end expiry cannot be claimed from the GCS alone.

GCS `BoatState` combines identity, source mode, radius, endpoint, RC, link stats, navigation, simulated attitude, speed, PWM and the most recent command metadata. Use `get_states()` or `get_state(id)` snapshots as compatibility inputs, with the raw ingress packet for validity. `to_dict()` rounds positions, angles and velocities for the UI. Defaults such as satellite count, battery, PWM and a nominal radius cannot establish an observation.

- Accepted telemetry refreshes contact time and the learned endpoint. A valid increasing echoed ping with RTT in [0,5] s updates the smoothed RTT. The three-second loss statistic compares the received count with 30 expected packets. It cannot identify missing sequence numbers. Snapshot code adds link residence once to sensor and FC ages.
- A missing or non-epoch `gps_stamp_s≤10⁶` falls back to GCS wall time. Small simulated ROS stamps lose their meaning. The decoder increments a synthetic sequence if missing. Positions with `|lat|≤0.1°` or `|lon|≤0.1°` are rejected under site-specific checks. A jump >6.5 m in `0≤Δt<0.65 s` is suppressed for up to three consecutive observations. A fresh telemetry packet can therefore still contain an old accepted position. Track freshness by accepted measurement.
- Valid finite ENU velocities take precedence. For new fixes 0.04–1.2 s apart the fallback clips each finite difference to ±2.5 m/s and blends 55% previous velocity with 45% new. Mark this `derived`. The last fallback projects scalar speed along heading with `vel_enu_valid=False`. Exclude that vector. A stale, non-finite or repeated velocity pair must never inherit an earlier validity flag.

### Onboard sensors, guidance and recorded outputs

[onboard/usv_mavros_agent.py, lines 104–235 and 454–510](../../USV_v4_field/onboard/usv_mavros_agent.py) subscribes with queue size five. All names in the table have the absolute prefix `/mavros/`. Multiple instances require complete remapping or independent ROS masters. The source comments about velocity and IMU are consistent with the candidate MAVROS 1.20.1 [GPS velocity publisher](https://github.com/mavlink/mavros/blob/1.20.1/mavros/src/plugins/global_position.cpp#L201-L215) and [IMU transform](https://github.com/mavlink/mavros/blob/1.20.1/mavros/src/plugins/imu.cpp#L163-L183). The installed boat version was not verified.

| Topic and ROS type | Agent behavior | v1 handling |
|---|---|---|
| `state` · State | Receives connected, armed and mode with local monotonic callback time. `fc_mode` defaults to `mode` in the GCS. | LinkStatus only. No inferred mode from an RC switch. |
| `global_position/global` · NavSatFix | Valid position increments `gps_seq`, uses header stamp or Unix fallback. | Convert to ENU after checking time, validity, origin and lever arm. |
| `global_position/raw/satellites` · UInt32 and `gpsstatus/gps1/raw` · GPSRAW | Fix type and visible satellites from GPSRAW. HDOP is valid `eph/100` when 0 < eph < 65535. Reported GPS age uses the older of position and fix callbacks. | The GPSRAW import is optional in code but a valid fix ≥3 and fresh fix callback are required for navigation. Never create a good fix when the topic is absent. |
| `global_position/compass_hdg` · Float64 | Heading degrees modulo 360, separate age. | Convert once to ENU yaw. Distinguish compass heading from GPS course. |
| `local_position/velocity_body` and `global_position/raw/gps_vel` · TwistStamped | Body horizontal magnitude can update scalar speed. GPS provides ENU velocity, marked valid through 1.5 s. | Prefer verified fresh vector. For MAVROS 1.20.1, `vE = speed sin(course)`, `vN = speed cos(course)`. A true flag gives no exact age. Use a bounded estimate from accepted fresh fixes or mark unknown if tighter timing is needed. |
| `imu/data` · Imu | Reports angular velocity z in rad/s. Above 1 s age it emits 0.0. | A reported zero is ambiguous. Require explicit age/validity or a validated causal estimate from independent fresh heading samples. Never convert unknown into stopped. |
| `rc/in` · RCIn and `rc/out` · RCOut | CH1 steering, CH3 throttle, CH5/CH6 authority. Invalid or stale (>2 s) switches become zero. Retains up to four output channels without source age. | Authority and diagnostic output only. Preserve full array and the profiled channel map. Output samples cannot establish actual propeller thrust or time-resolved HITL input. |
| `battery` · BatteryState | Voltage, zero after 5 s. | Supervisor treats absent/stale voltage as unknown. |

No sonar, AIS, obstacle tracker, water-speed log or direct disturbance sensor appears in this agent. Cooperative telemetry from boat 2 is the historical live traffic path. Claims for unknown vessels require a separate sensing capability. To support tighter constraints, a future backward-compatible transport extension should add source epoch, per-signal sequence, acquisition stamp, age, frame and validity for velocity, heading, IMU, RC output and battery, plus an explicit accepted motion ID. Until then the strict profile must refuse missing evidence.

[Agent lines 249–368 and 420–453](../../USV_v4_field/onboard/usv_mavros_agent.py) implement two different navigation setpoints.

1. **Positive movement request.** The wire decoder requires finite latitude, longitude, speed and heading with coordinate ranges and speed 0–3 m/s. The agent publishes `GlobalPositionTarget` on `/mavros/setpoint_raw/global` in `FRAME_GLOBAL_INT`. Only latitude/longitude are active. Altitude, velocities, accelerations, yaw and yaw rate are masked. The wire heading is required but gives **no independent yaw control**.
2. It then considers asynchronous `CommandLong` through `/mavros/cmd/command`, command 178, ground-speed selector 1, speed clipped to [0.2,3] m/s, unchanged throttle −1. The trigger compares the requested speed to the last successful speed, requiring a difference ≥0.07 m/s, at least 0.4 s since the last request and no live worker. Only a success updates the cache. `sent_speed_mps = −1` denotes unknown. No acknowledgment ties this value to a specific waypoint or guarantees achieved speed.
3. **Idle or ≤0.02 m/s.** While appropriate in GUIDED, `PositionTarget` on `/mavros/setpoint_raw/local` uses `FRAME_BODY_NED` with zero velocity and zero yaw rate, at least 0.5 s apart. This clears waypoint tracking in the agent’s intended behavior. Treat a zero target, a pending HOLD mode request, observed HOLD and observed physical rest as separate events.

### Legacy simulation paths and gaps

- [core/hydrodynamics.py, lines 80–310](../../USV_v4_field/core/hydrodynamics.py) implements a planar coupled Fossen-like step with first-order propeller lag, current-relative nonlinear damping, wind and wave slope loads, plus three independently restored heave/roll/pitch oscillators. It numerically updates velocities and then positions with explicit finite steps and clamps. It has no Gazebo rigid-body contact solver. The virtual guidance uses internal surge and yaw rate in its PI/PD surrogate.
- [SimFleetLink, lines 421–479 and 596–701](../../USV_v4_field/core/fleet_link.py) supports virtual time, delayed delivery, loss and position noise. With zero delay and loss, `_snapshot` returns the current simulated state, even between the 10 Hz radio samples. Attitude, speed and yaw rate can be exact plant values. Simulated goto expires at 2.5 s, simulated HOLD clears a queue immediately. Optional speed gates approximate the 0.4 s, 0.07 m/s and 0.20 m/s agent behavior plus a 0.5 s navigation update and a 0.65 m/s² ramp. This is a useful regression target with different observation and loss semantics from the networked case.
- [sim_bridge/gazebo_vrx_bridge.py, lines 52–181](../../USV_v4_field/sim_bridge/gazebo_vrx_bridge.py) actually subscribes to `<ns>/odom` and publishes `Twist` on `<ns>/cmd_vel`. It extracts pose yaw and speed magnitude, ignores source frames and stamps and applies a 10 Hz proportional waypoint controller. For distance >0.2 m the linear request is `min(speed,1.2 distance) max(0.25,cos(min(1.8,|yaw_error|)))` and turn rate clips `1.8 yaw_error` to ±1.2 rad/s. A zero speed can still request yaw. Odometry or goto age >2 s cancels the target. The bridge synthesizes armed, mode, switches, GPS quality and battery. It omits velocity components, rate, per-fix timing and sequence, speed ACK and actual PWM. Its [README](../../USV_v4_field/sim_bridge/README_HITL_GAZEBO.md) is a deployment sketch. The script alone has no MAVROS feedback, propeller allocator or hydrodynamic plant.
- [HitlFleetLink, lines 1276–1451](../../USV_v4_field/core/fleet_link.py) merges real connectivity, switches, armed and battery reports with synthetic GPS quality and a local 20 Hz virtual hull. It can infer GUIDED from switches even when the FC reports a different mode. It copies `fc_rc_out` but drives the virtual plant from a CH3/CH1 mix or its own `compute_guided_thrusters`. Reported PWM is then generated by the virtual plant. There is no simulated sensor return to the controller. This is hybrid communications and RC integration with parallel virtual motion. It cannot establish a sensor–firmware–actuator closed loop.

## 5. Common actuation and stop behavior

### Shared dispatcher

Apply the same dispatcher and timing limits to all methods in the transferable profile. Keep the V6 compatibility version hash distinct from any new controller logic.

1. For each fresh member estimate `p` and velocity proposal `v`, limit `||v||` to the mission cap (historical 1.15 m/s). Compute `w = p + 0.55 v`. For `||v|| > 0.05 m/s` clamp the length of `w−p` to [0.75,1.05] m along its direction. The V6 path uses no future reference blending.
2. For non-staging V6, [core/geofence.py, lines 378–390](../../USV_v4_field/core/geofence.py) clips the forward segment against the convex inner half-planes. An outside start returns the start. If resulting distance ≤0.10 m or speed ≤0.02 m/s, request zero at the present position with current yaw. Otherwise use `atan2(ΔN,ΔE)` as the course hint. For a non-convex map use a tested connected safe segment in the current corridor cell. A waypoint inside a polygon cannot alone certify a safe hull sweep or braking path.
3. Map to `send_goto(boat_id,target_e,target_n,speed_mps,yaw_rad)` and the `goto_global` codec. For a stop use `send_hold(boat_id,command_id)` under supervisor ownership. Retain both pre- and post-clipping requests. A zero-motion member may coexist with moving peers during ordinary slot capture. A fleet HOLD overrides every motion proposal.
4. Model the **effective speed floor and delayed speed updates** inside the safety calculation. For instance, a 0.10 m/s requested move can produce a 0.20 m/s service target, a 0.06 m/s increase can be suppressed, and a previous higher speed can remain in effect while ACK is pending. Evaluate the old, attainable and uncertain speed envelope. A point-only safety calculation at the desired velocity is insufficient. If its admissible set is empty, stop and flag the infeasible condition.

**Offline mapping fixture.** For `p=(3.75,0)` m and `v=(0.30,0.40)` m/s, speed is 0.50, the 0.275 m lookahead expands to 0.75 m, the unclipped waypoint is `(4.20,0.60)` m and the compass hint rounds to 36.87°. With `p=(24.45,0)` and an eastward velocity, at most 0.05 m remains to the inner edge, so the dispatcher returns a zero-speed anchor. This second case is a clipping unit test and fails the full hull-clearance gate.

### Propeller allocation and monitoring

Use `L` for port and `R` for starboard. The software-only pair `(a_L,a_R)∈[−1,1]²` requests normalized motor effort. Record the effort-to-newtons curve, forward/reverse limits, dead zone, slew limits, latency and lag per side. Separate physical thrust from a speed setpoint, raw PWM and normalized actuator input.

- With FLU lateral offset `+b` on port and `−b` on starboard, `τ_u=T_L+T_R` and `τ_r=b(T_R−T_L)`. For desired generalized force, `T_L=(τ_u−τ_r/b)/2` and `T_R=(τ_u+τ_r/b)/2` before feasibility limits. Sway force is passive. A constrained allocator must report residuals after limiting. When applying forces at points in Gazebo the engine already supplies the lever-arm moment.
- At radius 0.38 m the legacy simulator sets `b=0.14 m`, `M=diag(7.2,12,0.88)` in planar SI units, screw limits +26/−16 N and lag 0.095 s. Its normalized command path goes directly to scaled force. The PWM diagnostic is `round(1500 + 400 a)`. The legacy **input** conversion is `sign(d) clip((|d|−25)/375,0,1)` with `d=pwm−1500`. Consequently 0.5 → 1700 → 0.466667. Do not treat those functions as inverses or as identified ESC response.
- The documented channel functions are SERVO1=73 port at array index 0 and SERVO3=74 starboard at index 2. The historical decoder falls back to index 1 unless index 1 is zero and index 2 exists and is positive. Use a verified per-profile mapping and reject missing, ambiguous, stale or out-of-range samples. Preserve the raw array. Never assume PWM equals measured thrust. A diagnostic output sample cannot establish 50 Hz actuator behavior.

### Fault and confirmation state machine

The following thresholds are **historical software behavior**, sourced from [formation_controller.py, lines 429–516, 747–798 and 847–970](../../USV_v4_field/core/formation_controller.py) and [agent lines 285–417, 513–529](../../USV_v4_field/onboard/usv_mavros_agent.py). They are regression fixtures, without a guarantee of physical safety.

| Layer | Observed checks |
|---|---|
| Agent | Connected FC, reported armed and GUIDED, no pending HOLD, FC age ≤2.5 s, RC/position/fix/heading age ≤2 s, fix ≥3, CH5 in [1750,2200], CH6 in [800,1250]. Loss of readiness or goto age greater than the watchdog clears active guidance. Source default **3.5 s**. The handoff reports **2.0 s** still deployed. Model both separately. |
| Agent fallback | Clears cached speed and requests HOLD when applicable. While waiting in GUIDED it emits zero anchors under the stated RC guards. `/mavros/set_mode` HOLD uses one worker with ≥0.4 s between attempts. A valid manual CH5 takeover cancels pending mode requests. This mechanism cannot guarantee a physical stop on controller or power failure. |
| GCS | Latest telemetry contact ≤5 s. Strict FC freshness ≤2.5 s for real and HITL. Real GPS fix ≥3 and GPS/heading ages ≤2 s. Strict RTT >600 ms fails. Runtime FC and real navigation freshness limits loosen to 4 s, independently of the V6 gate. Real voltage ≤1 V is unknown. Below 9.8 V fails strict checks. Runtime below approximately 9.2 V trips immediately, otherwise a sustained low ≥3 s trips. |
| Fence, interruption | During applicable monitoring, raw-fence excursion >3.5 m trips immediately. Excursion >1.2 m accumulates toward 1.5 s. Smaller outside excursions decay the timer, reentry resets it. These are fault thresholds, never extra navigable space. Failure yields fleet HOLD under both YAML files. RC interruption pauses for manual resume. |
| GCS HOLD tracking | Send one ID per boat. While pending in GUIDED retry at ≥0.4 s to five total attempts. At 3 s mark timeout. Offline is separate. Standard confirmation needs fresh connected FC ≤2.5 s, matching `hold_ack` and either `fc_mode=HOLD` or reported disarmed. The historical IDLE/disarmed shortcut and simulated status are weaker evidence. |

**v1 supervisor rules**

- Start inhibited. Validate version, capability profile, membership, map, freshness and capture before admitting a software episode. In active operation enforce the tightest applicable bound independently for each required signal, including contacts. A missing decision, non-finite action, deadline miss, authority loss, safety violation, link fault, configuration change, failed required sensor, emergency input or terminal outcome cancels queued motion and latches a stop. No automatic resume after reconnect.
- Preserve manual authority. Inhibit autonomous outputs on the affected ID. Request a coordinated hold on the remaining authorized writers and report takeover separately. Where the agent is unreachable, record the last valid contact, model its independent watchdog and report **unconfirmed**. A GCS request alone cannot guarantee delivery or stopping. Test simultaneous motion loss and continuing ping traffic, one-way loss and asymmetric recovery.
- Track `requested → acknowledged → mode_confirmed` and `rest_observed` independently per member. Require the matching positive ID, evidence after the request, true fresh FC mode and connectivity. A failed retry budget, missing link or stale FC is never a successful stop. Require a fresh ground-speed upper bound below the registered threshold throughout a registered dwell for measured rest. A drifting hull can be in HOLD. Position safety and uncertainty remain separate checks.
- For **software conformance fixtures only**, use a 500 ms upper age on required navigation and tracks, 2.5 s FC age, 5 s outer link ceiling, 200 ms decision lease, 400 ms retry, five attempts, 3 s timeout and speed below 0.06 m/s for 2 s as an extra rest check. The 2 s rest dwell is a proposed test value distinct from V6’s shape-recovery dwell. The measured delay budget, braking and per-vessel authority bounds need separate identification before any physical applicability. A legacy packet that cannot support those bounds fails closed.

## 6. Backend adapters

### A. Fast Fossen simulation

Use a vectorized Python implementation with an optional C++ kernel behind `SimAdapter`. For batch size `B`, fleet size `N` and `M` external contacts, private state has shape `[B,N,8]` in order `[x,y,ψ,u,v,r,τ_u,τ_r]`. Here x/y are ENU position, u/v are body components of ground velocity and r is positive CCW. Last two states are lagged surge force and yaw moment. Generalized command shape is `[B,N,2]` with only surge and yaw authority. For identical propeller lag and symmetric arms the two lagged generalized states are equivalent to left/right lagged forces. For different motors use the inverse above to evolve the two underlying force components consistently. Keep auxiliary controller, allocator, slew and delay history outside these eight physical states.

- Preserve rigid-body and added mass, Coriolis, relative-flow nonlinear damping, actuator saturation, dead zone, lag, external loads, kinematics and a differentiable RK4 path. Check sign, dissipation, dimensional consistency and timestep refinement. Preserve numerical gradients through the full imagined trajectory. Keep training-only privileged labels out of inference and outside the experimental action selection loop.
- The software tracker consumes sensed estimates and prior commands. Private dynamics integrate actual applied commands. At 50 Hz record the raw command, pre-saturation additive correction, clipped applied command and physical generalized loads as separate arrays `[B,T,N,2]`, with units and channel order. Store the two most recent applied commands per vessel through collection, imagination and reset initialization. Reset the two correction-history samples to zero. Never inherit momentum or commands from another episode. Preserve the registered filter and correction bounds of any named legacy comparison in its own profile.
- Give traffic its own causal controller or dynamics, with explicit exogenous scripts visible only to its driver. Use consistent disturbances. For generated obstacle experiments require spawn reaction time and a complete RK4 bypass check before accepting the layout. Preserve rejection counts. Advance traffic and test swept hull–hull and hull–bank clearances at each physical tick. Use actual partial exposure through first impact.

### B. Native Gazebo Classic 11 / Noetic

Gazebo owns six-axis rigid-body motion, gravity, friction and contacts. The C++ marine plugin applies forces at the hull, distributes buoyancy, evaluates relative-flow drag, wind/wave/current loads and motor lag. Do not forward-integrate poses in the bridge. The controller process can use the same guidance surrogate as the fast simulation, driven by noisy estimated state. The marine force implementation must remain independent. The [platform report](platform_feasibility.md) details validation and added-mass considerations.

**Suggested local interfaces** use scoped names such as `/tank/<id>/nav/fix` (NavSatFix), `nav/ground_velocity` (TwistStamped in ENU), `nav/heading` (stamped heading), `nav/imu` (Imu in FLU), `nav/quality`, `actuation/pair` and `actuation/receipt`. Use a single paired message with session, ID, sequence, timestamps and both normalized demands. Keep ROS 1 and simulator ABI dependencies in the sidecar. Exchange v1 messages with the planner host over a process-local channel. An offline UDP codec emulator can exercise the legacy wire format inside a namespace containing only loopback. No field host or discovery is permitted.

The production step gate batches all delivered observations at a timestamp, validates the whole command set and commits at an update boundary. Use bounded queues in wall-paced mode. Discard late or mismatched outputs and log misses. A rendering or encoding stall must be visible in the timing log. The planner has no access to model states, camera observers, contact sensors or world services. The existing [small tank](offline_probe/tank.cc) proves software feedback, force-driven motion and contact detection only. Its toy sensor and direct-thrust protocol are separate from this v1 design.

### C. Autopilot SITL

The proposed chain is `planner → dispatcher → isolated legacy codec → agent/MAVROS → pinned Rover SITL → servo frames → software plant → simulated sensor state → Rover estimator → MAVROS → telemetry`. The planner sees only the returned estimates. A Python imitation of the speed gate cannot count as firmware SITL. No matching Rover or MAVROS executable was available here.

Use the tagged [Rover 4.4.0 JSON header](https://github.com/ArduPilot/ardupilot/blob/Rover-4.4.0/libraries/SITL/SIM_JSON.h#L47-L126) and [implementation](https://github.com/ArduPilot/ardupilot/blob/Rover-4.4.0/libraries/SITL/SIM_JSON.cpp#L92-L305) for the candidate interface. The [general JSON overview](https://ardupilot.org/dev/docs/sitl-with-JSON.html) is useful background. Verify the exact firmware commit, configuration and ABI before adopting any newer packet variant.

| Direction | Proposed integration check |
|---|---|
| Rover to plant | One native servo packet, `uint16 magic=18458`, `uint16 frame_rate`, `uint32 frame_count`, `uint16 pwm[16]`. On this x86-64 ABI, 40 bytes, PWM begins at byte 8, little-endian `<HHI16H`. Default control port is 9002, subject to instance configuration. Maintain a separate private endpoint and home per simulated vessel. |
| Plant to Rover | One compact UTF-8 object with a preceding and trailing newline. `timestamp` in simulated seconds, `imu.gyro` [3] FRD rad/s, `imu.accel_body` [3] FRD specific force in m/s², `position` [3] home-relative NED metres, `velocity` [3] NED m/s and `attitude` [3] roll/pitch/yaw radians or the validated quaternion convention. A stationary level fixture has body specific force approximately (0,0,−9.81). Convert gravity once. Include sensor lever arms in dynamic tests. |
| Synchronization | Reply from a common physical epoch. Validate the actual rate and frame counter, advance the shared world only once per accepted interval and return each hull’s corresponding data. Repeat the cached reply for a repeated frame. No duplicate force integration. Fail the run on unhandled gaps, channel ambiguity, clock regression or loss of lockstep. Record firmware sample rate and every servo frame separately from the 50 Hz analysis grid. |

**Host parser check.** I compiled the unmodified `parse_sensors` function, key table and servo structure from the tagged files in a stand-alone C++17 harness with plain vector storage. No network or firmware ran. The sample below parsed all six intended fields (mask `0x5f`). Python’s default spaced JSON failed on `imu/gyro` (partial mask `0x03`). The fixed scanner expects the array bracket immediately after the key’s colon. Use `json.dumps(message, separators=(",", ":"), allow_nan=False)` and add newline framing. Validate the resulting numeric values as well as JSON syntax. This validates the parser fixture and native layout only.

```json
{"timestamp":0.002,"imu":{"gyro":[0,0,0.25],"accel_body":[0,0,-9.81]},"position":[0,1.2,0],"attitude":[0,0,1.57],"velocity":[0,0.5,0]}
```

The JSON exchange supplies plant state to the firmware simulation. Document which layer adds GNSS and IMU errors. Avoid double injection. Require one isolated instance per vessel with complete topic and service remapping, explicit transport routing and no route to field devices. Freeze the firmware, model, MAVROS and parameter hashes. Test an isolated single instance before testing the multi-instance barrier. Cross-routing between equal system IDs is a failed run.

### D. Future controller HITL and field adapter

| Profile | Evidence required before using the label |
|---|---|
| Companion or shadow integration | Log the real transport path and distinguish every synthetic mode, switch and position. A real computer or RC path with local virtual guidance earns this label only. |
| Full flight-controller HITL | Requires a separately authorized, independently isolated bench, a supported simulated-sensor interface for the exact controller/firmware, verified time bases, actual estimator return and independently captured actuator outputs driving the plant exclusively at the required rates. Demonstrate that perturbing a synthetic sensor changes the corresponding controller output and that removing its feedback stops the test. Prove physical propulsion isolation independently. A SITL JSON interface does not establish hardware support. |
| Field integration | Use a separately authorized `NavigationAdapter` with the same estimates, safety gate, waypoint codec and telemetry decoder. Establish actual firmware and deployment revision, mission survey, sensor origins, communications delay, channel map, identification data, operator controls and hold evidence. No simulated sensor injection, software-world state or direct propeller authority belongs in this adapter. |

These last two profiles remain unqualified. This document supplies no live activation procedure. The historical GCS restricts arming outside simulation. The proposed interface excludes that operation altogether.

## 7. Logs, replay and comparison

[core/recorder.py, lines 13–225](../../USV_v4_field/core/recorder.py) writes a 151-column CSV for four fixed IDs and a `.meta.json` with mission, geofence and telemetry semantics. It records `wall_ts, sim_time_s, state`, per-vessel navigation, synthetic or reported PWM, references, errors, health, distances, command metadata and V4/V6 diagnostics. Sampling is at most 10 Hz by wall time, or mission time in fixed-step mode. It flushes every 20 rows. `command_ts` denotes the last transmit **before** the snapshot. A blank speed ACK is unknown. The V6 absent-traffic sentinel 999 must be decoded as absent. Emergency handling can close recording before subsequent HOLD confirmation.

[GET /api/records/<name>/replay](../../USV_v4_field/gcs/server.py) reconstructs a display subset. The archived CSV cannot recover precise source arrival order, full actuator traces, first swept impact, or the unrecorded interval after emergency shutdown. Retain it as a compatibility export. Use an append-only event record for new studies.

| Stream | Minimum retained data |
|---|---|
| Run manifest | Schema and backend, software and configuration hashes, sensor and channel profiles, role map, survey and extrinsics, initial conditions, plant coefficients and uncertainty, disturbance generator, seed streams, action profile, timing and stop definitions. Keep private fields outside the planner process. |
| Ingress and estimator | Original payload, source domain and stamp, source sequence, receive time and ordinal, drop reason, validity, translated times, uncertainty, full accepted snapshot and exact policy input hash. Record raw and inferred values separately. |
| Decision and dispatch | Cutoff and deadline, start/finish, member order, intent, references and diagnostics, feasibility margins, guard reason, clipped waypoint, wire ID, send and delivery events, rejection, speed acceptance and effective target where observable. |
| Motors and dynamics | Every physical interval and duration, raw, pre-saturation correction, applied action, latest two prior commands, output units, force/torque, state truth and engine contacts if available. Separate native-rate PWM from derived effort and synthetic PWM. For hardware, mark unavailable quantities explicitly. |
| Safety and terminal | Operator authority, link transitions, stale gates, fault, HOLD ID and attempts, ACK, actual mode, sustained low-speed evidence, unresolved state and timeouts. Keep logging until confirmation or declared timeout, with scoring stopped at the first terminal event. |
| Media and reporting | Common run identity, per-camera acquisition times, dropped/duplicate frames, observer transforms, simulation-to-wall mapping, replay labels, paired seeds, failure reasons, survival, progress and actual common exposure. |

Replay has three distinct uses. **Policy replay** feeds recorded delivered events at their recorded cutoffs into a fresh planner and compares command sequences. **Plant replay** integrates the actual micro-command history, including incomplete intervals, to test prediction error. **Visual replay** animates recorded states only. A new closed-loop trial requires new measurements generated in response to its own new actions. Never count command playback or footage as extra trials.

## 8. Qualification tests and findings

### Executed on this host

The field check used synthetic values, no sockets, no subprocesses, disabled bytecode, file-write denial and a private network namespace. It used an unstarted `SimFleetLink`, pure calculations, a decoder invoked against an in-memory holder, and just the command-order predicate extracted from the agent’s syntax tree. No real fleet link or agent was constructed.

The [field fixtures](offline_probe/check_field.py) and [parser-only harness](offline_probe/check_sitl_codec.py) are reproducible from the engineering directory. The second command expects an offline folder containing the tagged [SIM_JSON.h](https://github.com/ArduPilot/ardupilot/blob/Rover-4.4.0/libraries/SITL/SIM_JSON.h) and [SIM_JSON.cpp](https://github.com/ArduPilot/ardupilot/blob/Rover-4.4.0/libraries/SITL/SIM_JSON.cpp) files. The harness verifies their hashes and compiles only the packet structure and parser in a temporary directory. Neither command launches flight software or a ROS service.

```sh
OPENBLAS_NUM_THREADS=1 unshare -Urn ../../.venv/bin/python -I -B offline_probe/check_field.py
unshare -Urn /usr/bin/python3 -I -B offline_probe/check_sitl_codec.py "$ROVER_440_SITL_SOURCE"
```

| Test | Observed result |
|---|---|
| Four compass cardinals, three local ENU round trips | All cardinal conversions correct. Errors below 10⁻⁷ m at (3.75,0), (23.2,−3.5), (24.5,3.5). This checks inverse consistency, without claiming survey accuracy. |
| V6 mission and snapshot | Four initial poses match the documented 3+1 geometry. At 20 ms the zero-delay, zero-loss virtual snapshot already reported 0.02 s. Link age 0.501 s produced `ABORTED`. |
| Legacy thrust sign under zero waves and wind | One 20 ms step with (port, starboard) = (1,0.1) gave r ≈ −0.015675 rad/s. Reversing the pair gave +0.015675 rad/s. Both gave positive surge. |
| Legacy PWM and clock ambiguity | Arrays `[1600,0,1750]` and `[1600,1500,1750]` decoded to (1600,1750) and (1600,1500). A supplied GPS stamp of 1.0 was replaced by an epoch-sized clock value. |
| Ordered command predicate | Goto 10, duplicate 10, older 9, HOLD 11, repeat HOLD 11, older HOLD 10 returned accept, reject, reject, accept, accept, reject. This exercises ordering only. |
| In-memory dispatcher | The 0.50 m/s fixture emitted (4.20,0.60) m and 36.87°. The clipped 0.05 m edge case returned zero speed at the current point. |
| Legacy recorder and Rover structure | 151 header fields. The separate Rover parser harness verified the compact sensor fixture and servo struct size and offset in section 6C. |
| Independent motion and cameras | Three- and five-hull feedback, sensor intervention, additional 3+1 and 5+1 passing and forced-contact cases, and three synchronized camera views were tested in the [bounded software tank](platform_feasibility.md). The production v1 planner and firmware were outside this test. |

### Required before a production claim

1. **Conformance and isolation.** Round-trip every message across Python 3.8/3.11 and C++ with identical semantics. Reject marker fields, NaN, wrong units, invalid tuples, stale sequence, epoch changes, reversed frames and partial batches. Verify no planner handles to plant or evaluation services. Hold the entire delivered input history fixed while changing hidden traffic scripts, current and truth. Policy outputs must remain identical, with declared tolerance for nondeterministic solvers. Perturb a delivered observation and show a corresponding action and downstream trajectory change in a responsive fixture.
2. **Time and failure.** Inject out-of-order fixes, unchanged GNSS during fresh pings, silent velocity, stale IMU encoded as zero, one-way loss, delayed speed ACK, legacy 2.0/3.5 s watchdogs, dropout mid-turn, paused simulation clock, manual takeover and a late pre-HOLD waypoint. Assert no invalid motion renewal and no false stop confirmation. A controller restart or map change must invalidate prior commands and pending worker results.
3. **Physics.** Check straight-running symmetry, screw and rotation signs, opposing and beam currents, passive sway, work and damping, motor response, braking and timestep convergence. First impact with another hull or a bank must end scoring on the first physical tick or engine substep. Keep collision identity, clearance and terminal exposure. Use independently measured maneuver data before claiming a calibrated hull.
4. **Scalability and fairness.** Exercise 3+0, 3+1, 5+0 and 5+1 with actual independent traffic where specified. Run the same planner, nominal geometry, authority, dispatch, observation information, safety rules, timing and paired seed protocol across comparisons. Preserve every seed in common-prefix calculations, failures, mission survival and progress. Report latency percentiles and deadline misses under load. Separately identify the stricter transfer profile and any idealized diagnostic profile.
5. **Evidence gate.** Confirm the chain at each claimed layer with input perturbation and actual downstream output. Retain the field source revision, firmware version, sensor logs, decoded messages and configuration evidence. The current findings establish host feasibility and several legacy semantics. Independent algorithm validation, firmware SITL, full controller HITL and sea-trial evidence remain open.

