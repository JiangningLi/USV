# External baseline protocol

This is the preselection protocol for six **software-only** comparators under
[usv-stf/1.0](../engineering/unified_interface_spec.md). The
[frozen experiment protocol](../experiments/experiment_protocol.md) supplies
the case assignment, clocks, scoring thresholds and confirmatory families.
Validation here is a selection exercise. It provides no confirmatory evidence
of relative safety or effectiveness.

## Equal information, control and time

Each call starts with a new object from [BASELINES](./__init__.py). The sole
stateful methods are `reset(Mission)` and `decide(SensorObservation)`. The response is
one complete `FormationCommand` with its original label order. All six controllers
see the same chart, timed-gate convention, labelled offsets, public limits and
freshly delivered navigation and cooperative tracks. There is no access to
scenario names, seeds, scoring, private admission paths, future braking times,
true contact positions, load states, hydrodynamic parameters or service ACKs.
The [common front end](./common.py) aligns delivered fixes to cutoff, filters
unresolved velocity components using the reported covariance, smooths small
velocity changes by track ID and extrapolates observed velocities only.
The survey is the straight, station-monotone benchmark. Static exclusions use
enclosing circles for planning and their actual polygons for dispatch and
physical scoring. Stale, incomplete, lost, future or out-of-order required
information latches a stop.

The benchmark decision interval is 200 ms. A common 0.115 m/s vector slew
step outside final capture and a nearest idle / 0.20 m/s service-floor
projection precede velocity dispatch. Arrival, receiver, allocator, actuator
lag, quantization, 200 Hz Fossen RK4, 50 Hz commands and impact adjudication
are all owned by the [same harness](../sim/harness.py). No policy receives
exceptional yaw, sway, torque, position reset or speed authority. Ordinary
zero-speed commands are reversible. A latched stop is ineligible for success.
No baseline receives positive credit for a protected wait. Every contact is
adjudicated through the last exposed substep, including idle time and the
full 240 s exposure in the braking family for survivors.

The common final capture begins in the last 3 m, provided all obstacles are
more than 6 m from the measured centroid. A 0.16 m/s² slowdown with a
proportional cap accounts for the speed-service lag. A stopped fleet drifting
out of the berths can turn upstream together using the same velocity requests.
Only the measured drift can trigger this correction. All methods recover the
original labelled offsets. The publicly announced four-metre narrow gate has
a 7.4 s centre window. Queue-based initializations reserve 0.07 m/s below a
0.96-cap speed and at least 0.22 m above the peer floor. If the predicted
straight queue cannot meet that reserve, it retains ordinary spacing.
This rule grants no pass and changes no physical threshold.

The physical clock is the fixed-delay offline profile. Count all decide
times above 50 ms, keep setup, transaction and dispatch times separately
and pool **all individual calls** within each reported group. Do not remove
cold decisions or missed deadlines. Transaction timing covers observation
preparation and validation, the decision and command acceptance. Encoding
the evaluator trace occurs outside that clock. Deadline enforcement and
isolated IPC timing are separate profiles in the main protocol. No
end-to-end deadline claim follows from these measurements.

## Registered arms

| ID | Decision family | Search or feedback scope |
|---|---|---|
| B1_RigidOpt | Rigid pose optimization | Full-circle orientation grid and refinements, free lateral translation, speed search, upstream staging and a two-arrival lane change. No change to inter-slot distances in the reference. |
| B2_ImprovedAPF | Velocity-sensitive cooperative field | Sigmoid bank, encounter and peer forces, labelled adaptive targets, inner tangent / outer circle escape and persistence of the selected side. |
| B3_NMPC | Joint nonlinear receding-horizon control | Multi-start direct shooting with 20 prediction nodes, time-varying speed and course, a shifted incumbent, separate label perturbations and coupled separation constraints. |
| B4_AffineIFDS | Affine stress guidance, interference vector field and two QPs | Three virtual anchors and N physical followers, affine narrowing, speed and course optimizations, and underactuated waypoint adaptation. |
| B5_APF_LTV_MPC | Cooperative field and distributed LTV tracking | Cubic B-spline preview, observer, ten prediction and five control steps, simultaneous local incremental QPs and nonlinear peer recheck. |
| B6_SerialSIPP | Serial switching and time-window search | Both tied-rank orders, continuous safe departure intervals across swept label paths, acceleration-limited speed primitives, staged braking, waiting and restoration. |

No arm uses the proposed planner, its trajectory, operator selection, clairvoyant
solver or admission witness as a fallback. Numerical feasibility of a planner
model is distinct from measured clearance. B3's elastic iterations, B5's
unresolved residuals and separation slacks, and B6's empty searches are retained
as controller diagnostics. A feasible trajectory on the reduced prediction
model carries no collision certificate on the physical plant.

## Frozen selection procedure

1. Use development fixtures for engineering, numerical consistency and
   causal regressions. Use the **validation split only** for choosing any
   hyperparameter combination. No per-scenario, per-layout, per-seed or
   per-fleet-size selection. No additional fitted variants after inspection.
2. Parse the validation array only, ending at its closing line. Its 144
   record lines including line endings have SHA-256
   `b3339eae6002857d3595d5e2b055406d75c58295321f8ef2e6e7a77097170017`.
   They cross six roots 2000001–2000006, twelve scenario families and two fleet
   sizes. The selection program accepts neither a split nor a seed argument.
3. Run every alternative in [presets.py](./presets.py), indexed from zero,
   for all 144 cases. This gives 576 attempts per arm, 3,456 in total.
   Each case has a single pinned worker for all arms and settings, with a
   cyclic order by case ordinal. Use 16 workers on distinct physical cores
   and one BLAS, OpenMP and MKL thread per worker. Freeze source hashes,
   validation assignment, budget and parameter grid before running.
4. Select the lexicographically smallest tuple of negative margin-complete
   count, impact count, negative recovered count, summed restricted seconds
   and preset index. Each quantity pools all 144 attempts equally. Restricted
   seconds are the actual scoring endpoint for margin completion and the
   whole mission horizon for every other outcome. Recovered means the
   protocol's success flag, including the timed window and minimum exposure.
   Keep solver failures, stops, timeouts and all first impacts in the denominator.
   Wall times are recorded separately and do not break ties.
5. Save every row, raw call times in ns, setup, host, selection and detached
   hashes. Independently rebuild the ranks and latency percentiles from these
   files. Re-run the six winners on the same validation roster and check every
   physical, command and public-input digest. This replay is a reproducibility
   check with zero additional independent cases. It cannot alter the choices.

## Reproduction

Run in the isolated project directory with the existing Python 3.11 environment
and g++ supporting C++17. The first command requires a fresh output directory
and refuses to replace the registered archive. Verification and replay read it.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
../.venv/bin/python -m experiments.tune_baselines --jobs 16 --out experiments/baseline_validation
../.venv/bin/python -m experiments.tune_baselines --verify
../.venv/bin/python -m experiments.tune_baselines --replay --jobs 16
```

For a fresh replication, give all three commands the same new output path.
The locked [selection module](./selection.py) is a byte copy of the generated
module in the original evidence directory. No historical repository,
protected result directory, physical network or vehicle is needed.

