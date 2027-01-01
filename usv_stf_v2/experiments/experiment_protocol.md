# Frozen multi-USV experiment protocol

Version 1, 2027-01-01 UTC, software simulation only. The manifest was drawn before
any baseline tuning. Hold test outcomes until the implementation hashes, tuned
parameters, planning budgets and comparison roster are archived. No controller
has been evaluated on test as part of the preparation or validation job.

## Units, allocation and release

One attempted mission is one labelled fleet and one draw. Reuse the same draw,
bounded acquisition errors, clock, initial state and plant for every method.
One physical trajectory is a repeated measurement, regardless of its number of
hulls, ticks, rate refinements or renderings. Methods never receive the split,
seed, file path, scenario ID, variant, evaluator, qualification or driver.
All inference is paired within case. Use exactly the released roster, including
nonstarts, bad solves, no command, deadline faults, refusals and collisions.

| Split | Root seeds inclusive | Per S and N | Cases | Allowed use |
|---|---|---:|---:|---|
| dev | 3000001–3000144 | 6 | 144 | implementation, profiling, numerical diagnostics |
| val | 2000001–2000006 crossed with 12 scenarios and two fleet sizes | 6 | 144 | one equal-budget parameter search per method |
| test | 1000017–1002320 | 96 | 2304 | sealed paired confirmation, 1152 independent cases per fleet size |

The validation roots are the six specified in AGENTS.md. A case key includes
scenario, N, layout and root. Validation uses disjoint scenario and N streams
within each root. No test root is shared across cases. The assignment uses
PCG64 via NumPy SeedSequence. Scene draw entropy is [seed, scenario number, N,
rejection count, 829], spawning separate survey, traffic, hydrodynamic and
initial-pose streams. Sensor entropy is [seed, scenario number, N, 57], split
into navigation and cooperative reports. Fresh measurement errors use the same
underlying numbers across methods even when their states diverge. The variant
index and layout are fixed in the manifest. Five-hull templates cycle through
V, trapezoid and staggered slots, with 32 of each per test scenario. Every
three-hull template is an equilateral triangle of circumradius 1.25 m.

Run `../.venv/bin/python -m experiments.manifest` in the project directory.
The canonical payload digest is
`55a52bcfe6cae006d13ff758434f2df9a08a3ba1a0ce3d81397e7a30d7907710`.
The detached byte digest is
`ea56d309f5f3b3b4169d00fcd123a3dada445516014d3b2b7f0b253a3a0c3b35`.
Verification also regenerates every record and checks case uniqueness and
split disjointness. Creation is exclusive. An outcome-dependent change after
release requires a new labelled study and fresh cases.

The primary population is the equally weighted mixture of 12 scenarios at each
N. At n=1152, discordance .20 and two-sided alpha .05/12, a normal approximation
gives roughly 80% power for a paired improvement of 4.9 percentage points
((2.865 + .842) sqrt(.20/1152)). Actual power depends on discordance. Per-scene
n=96, subgroup and rare-event estimates are descriptive. Zero events cannot
establish deployment safety.

## Scenario contracts

The chart and scripts in [scenarios.py](../sim/scenarios.py) define the
numerical draws. The nominal speed is .70 m/s except S3, S6 and S7 at .575,
and the timed strip at .75. Start and finish denote centroid stations in
metres, including the fixed centred labelled offsets. The deadline is
ceil(1.36 times nominal duration + 14 s), except S7 at 240 s. The nominal
duration is route length divided by cruise. Every scenario admits N=3 and 5.

| Family | Variation and predeclared purpose |
|---|---|
| S1 | Open reach and quiet trim. A simple controller can tie or win on cost. |
| S2 | Central anchored disk and 6.5 by 14 m or 7 by 9 m flat reach with approaches. Retain both orders of width and available length. The end staging regions differ from a finite closed rectangle proof. |
| S3 | 1.10 m short throat with 1.90 m tapers. Half the charts use stations 35.55, 37.45, 38.55 and 40.45 m, widths 9.4 and 7.5 m and the historical westbound track at 72 + 1.25 sqrt(3) m. The +40 degree free-angle witness challenges fixed-orientation claims. Other throats vary from 6.3 to 8.1 m. |
| S4 | Head-on traffic, random centre offset and closing speed. |
| S5 | Crossing from either bank with random phase. A speed-only delay can suffice. |
| S6 | Opposing successive arrivals at 67.4–68.6 m and another 4–20 m downstream, speed .60–.80 m/s, absolute opposite offsets 1.051–1.20 m. Include close gaps. The historical switch necessity applies to a specific fold. Other families may avoid switching. |
| S7 | Same observations before a private 4 s ramp, 4 s low-speed plateau and 4 s restoration on one or both tracks. Include bank and axis refuge diagnostics. Continue every survivor including HOLD and early arrivals until 240 s. |
| S8 | Two surveyed solid polygons and two independently moving contacts. |
| S9 | Spatial wave phase, wind, uniform inertial current and derivative. Half the cases add head-on traffic. |
| S10 | Bounded uniform coordinate error 5, 13, 21, 29, 37 or 45 mm. Source period 100 ms, link delay 100–200 ms, small velocity, yaw and rate errors. Synchronized launch fix. Half have traffic. |
| S11 | Independent per-hull mass/inertia .83–1.18, damping .78–1.23, and lag .72–1.32 multipliers. Half have traffic. |
| S12 | Compact reach, synthetic narrow strip and open scaling. Test all three five-hull shapes. The timed strip has 4 m station length, .60 m available centre width, 1 m peer floor, 1 m/s limit and 7.4 s first-centre-in to last-centre-out. This rule is announced for the unique public .60 m by 4 m eroded straight gate. |

Offline admission needs at least 2 s worst closing time to any obstacle and a
full-fleet collision-free 200 Hz RK4 bypass with more than 5 mm reserve through
the final obstruction. The separate direct software witness uses ideal local
feedback and the same mixer, lags, currents, physical contacts and full
exogenous script. Its timing may exceed the scored window. Rejection counts
are retained. Up to eight predetermined draws are permitted for layout
admission only. Exhaustion is a generation failure, never a replacement based
on an algorithm outcome. No admission tape or fitted witness is shared.

The independent preformed strip calculation uses an axial cap per label and
free staging. At N=5 the affine-V lower duration is 7.8157568057 s, the
unrestricted duration 7.2 s. The 7.1 s negative control is infeasible even
without the affine restriction. At N=3 these extrema coincide. The calculation
and the deployed closed loop have different initial and final conditions.
Report both separately. The public high-offset test and changing reports
challenge commitment and protection. Open water, the angle regression,
crossing and long arrival gaps challenge the need for CFP. These are
hypotheses. Keep all counterexamples and losses.

## Clocks, physics and endpoint rules

Use the [v1 contract](../engineering/unified_interface_spec.md) and the
[shared receiver](../theory/method_design.md). Equal CPU budget, single-thread
BLAS, one pinned logical CPU per worker and up to 32 independent processes.
Register CPU model, affinity, library versions, worker count and host load.
Do setup outside the decision clock and report it separately. Decision cutoffs
every 200 ms, sends at +40 and +100 ms, arrivals at +100 and +160 ms with
exclusive cutoff+200 ms leases. The last delivered setpoint remains effective
until a fresh delivery or supervisor stop. Use confirmed trim at launch.
Speed requests have a .20 m/s service floor, .07 m/s change threshold, .40 s
gate and one pending worker. Nominal ACKs succeed at delivery. HOLD latches
and cancels pending motion. Supervision can veto but cannot steer. Record
graceful zero-speed station capture separately from an abort.

For deterministic offline development and tuning use frozen simulation times,
charge wall-clock tails separately and count every decide call above 50 ms.
Use the same fixed-delay profile for primary physical reproducibility. Repeat
the locked policies with deadline enforcement, including validation,
transport and decision in the 50 ms budget. Skip the first send for a result
after +40 ms. A miss triggers a latched stop. A wall-time P95 below 50 ms by
fleet size, no extra first impacts and no uncovered protection claims are
additional gates on any real-time utility claim. Do not combine clock profiles.
Use separate allowlisted processes on confirmation, verify matched streams
against the in-process v1 code and charge serialization and IPC. No distributed
network, firmware, physical boat or real-time operating-system inference follows.

* Integrate lagged eight-state Fossen dynamics at 200 Hz with held 50 Hz
  commands. Recheck a declared rate subset (variant indices divisible by 12)
  at 400 Hz with the same physical-time input seed. Check every simultaneous
  swept disk chord against all peers, scripted contacts, exclusion segments
  and outer survey segments. Touch fails. End at the first colliding physics
  tick, retain both endpoints and the exposed fraction of the control interval.
* Record proposal, dispatched and accepted targets, requested surge/yaw,
  pre-clip raw screw pair, separate zero additive correction, clipped pair,
  prior two applied samples, ties-to-even counts, issued screw forces,
  generalized loads and lagged state. Jerk is the second backward difference
  of each normalized pair divided by .02², RMS over both screws and all hulls
  weighted by actual interval length. It is a command smoothness proxy.
  The effort proxy integrates abs(F_L u_r)+abs(F_R u_r)+.015(F_L²+F_R²)
  by RK4 stage quadrature using delivered lagged screw forces and water-relative
  surge. The coefficient has units s/kg. This is not a battery measurement.
* Physical entry and tail exit use the front and rear disk extremes at the
  registered planes. Report the common timed-strip centre window separately.
  Count a recovery only with every nominal labelled endpoint within .30 m,
  every ground speed at most .06 m/s, fitted map spectral error at most .12,
  all peers at their floor, and the full rear hull downstream for 2 continuous
  seconds of physics samples. Require the dwell at the scoring endpoint and
  no latched stop. Check terminal eligibility every decision boundary and at
  deadline. Continue survivors through the required exposure. Measure formation
  RMS and peak relative to centred nominal slots, and the distinct RMS and
  maximum row residual after full least squares on centred slots plus translation.
* A protected wait requires independently checked approach and persistence,
  a finite declared expiry and measured occupancy of every eroded per-hull
  box through the required horizon. Score lost, truncated and expired evidence
  separately. No proof is passed through the policy wire. Without external
  verification, report refusal or stop, with no positive protection credit.

## Endpoints and statistical decisions

**Primary utility** is the fraction of all attempts with in-time labelled
recovery, no swept impact, peer centre floor 1.05 m (1.00 on the strip),
traffic and solid exclusion gaps at least .48 m, positive bank gap, physical
speed at most the mission limit and absolute yaw rate at most pi/4 rad/s.
**Primary safety** is the first-impact fraction on each method's actual
endpoint. Report both individually, plus deadline misses, no-credit refusals,
protection violations and right-censored stops. A conditionally certified
in-envelope collision or an admissible witness in an excluded family suspends
the associated soundness claim independent of a p-value.

For each pair, keep both own endpoints and the minimum of the two times.
At the common time count impact at equality as failure and compute minimum
labelled station advance divided by route length, clipped to [0,1]. Failure
is never filtered before pairing. Secondary endpoints include margin and
physical clearances, completion without margins, last-hull passage, recovery
time, restricted time to margin recovery (charge the horizon on failure),
effort, jerk, formation errors and unresolved time. Mutual-success transit
comparisons require their own denominators. Report the planning latency P50,
P95, P99, maximum, setup, transaction, dispatch and deadline miss rate per
method and N. Retain raw decision times. Never use ticks as independent trials.

Use [paired.py](paired.py). Two separate Holm families each contain the
12 two-sided comparisons of CFP against B1–B6 at N=3 and N=5. The families
test primary utility and first impact separately at .05 FWER with exact
two-sided McNemar tests on discordant independent cases. Report paired
differences, discordance in both directions and stratified paired percentile
bootstrap 95% intervals (10,000 resamples, seed 47471, resample whole cases
within scenario, same indices for both methods). Also give simultaneous
Bonferroni intervals per family. Report effect sizes on all pairs and
Pratt two-sided Wilcoxon signed-rank tests for continuous endpoints,
rounding differences to 12 decimals and assigning p=1 to all ties.
These secondary tests are exploratory. Keep paired rate, tracking and
timing variants inside a case block, never additional independent cases.
Only declare a utility advantage over the field when every registered rival
is beaten under the simultaneous rule at the stated fleet size and the
additional engineering and safety gates hold. A tie does not establish
equivalence. Do not infer a superiority claim from validation.

