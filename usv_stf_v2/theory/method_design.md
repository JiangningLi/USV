# Causal Fleet Passage | Two-layer design lock

**Decision for implementation.** Adopt **Causal Fleet Passage (CFP)**. Layer 1 solves one shared-prefix geometric and temporal planning problem. Layer 2 is a conventional underactuated surge/yaw tracker for a twin-screw hull. The analysis supplies tests inside the search and determines which first command is eligible. There is no learned component, independent angle selector, separate avoidance controller, residual control channel or five-hull override.

[Scope and scores](../docs/research_direction.md) · [Equations](mathematical_formulation.md) · [Proofs](theoretical_analysis.md) · [Implementation order](algorithm_pseudocode.md)

## Figure 1. One decision, one actuator owner

```text
 Public chart, slots, limits       Delivered own navigation and contacts
             └──────────────────────────┬────────────────────────┘
                                        ▼
 ┌──────────────────────────────────────────────────────────────────────┐
 │ 1    CAUSAL FLEET PASSAGE                          200 ms decision   │
 │                                                                      │
 │ Search common prefixes and continuations over time, geometry, signs  │
 │ and refuge occupancy.  One candidate includes every physical label.   │
 │                                                                      │
 │ Per cell   applicable family cuts → shared-history rate and side test │
 │ Per leaf   smooth witness → full sweep, dynamics and expiry checks    │
 │ Select     pass and recover  |  verified wait  |  no covered option   │
 └──────────────────────────┬───────────────────────────────────────────┘
                            │ one FormationCommand, N × 2 ENU m/s
            Shared dispatch │ revalidate each 100 ms, lease ≤ 200 ms
                            │ geofenced waypoint and accepted speed
                            ▼
 ┌──────────────────────────────────────────────────────────────────────┐
 │ 2    UNDERACTUATED TRACKING                         20 ms software   │
 │ Receiver feedback → surge and yaw → coupled twin-screw allocation    │
 │ One hardware owner replaces the software surrogate in waypoint mode. │
 └──────────────────────────┬───────────────────────────────────────────┘
                            ▼
   Lagged hull and traffic • first swept contact • causal sensors ↺
```

The common dispatcher, independent veto and evaluator are comparison infrastructure. They cannot select a route or add a corrective steering signal. The diagram has two control laws. The Fossen plant, traffic generator, scoring truth and memory of failed trials stay outside the policy.

## 1. Layer 1 owns one joint decision

A label is a member ID bound once to an entry of the public nominal offsets. Normalize around the centroid and compute $B=[P^0,\mathbf1]$ and $Q_\perp=\operatorname{orth}(\ker B^\top)$ once at reset. On each observation-tree edge parameterize

$$
p_i(t)=c(t)+R(\theta(t))A(q(t))p_i^0+\delta_i(t),\qquad
c=\gamma(s)+b\hat n,\qquad \dot s=v,\qquad
Z=Q_\perp Y,\quad B^\top Z=0 .
$$

The intervention $Y=0$ is an exact ablation. Retain a full linear map $F=R(\theta)A(q)$ across singular charts. Use the same unknown arrays, constraint loops, root tolerances, solver settings and fallback eligibility for every $N$. For a noncollinear triple `Y.shape == (0,2)` per independent coefficient. At five it is `(2,2)`. A row residual is a planned degree of freedom. Measured slot error is a separate quantity.

At each cutoff build a common state set that includes any held command and delivery uncertainty. Construct the admissible contact histories from received observations. Do not choose a single scripted future. Partition the joint schedule by entry, event and release times, station, $F$, residual and refuge options. A branch cell may carry an identical upstream prefix followed by different scheduled changes. Two schedules with different information sets are different problems.

1. **Remove only impossible families.** Use the strip bound, simultaneous footprint tests, common-time cap or bank conflicts and best-case rate on each applicable cell. Preserve assignments and cells not covered by a proof. Log a cut with source bounds, guard identities, vessel and track IDs, times, positive deficit, uncertainty set and numerical enclosure. The width of a surviving interval is unresolved until constructed.
2. **Test usable information.** For fixed non-lateral histories form the exact scalar problem on the observation tree. Generate the binary conflicts and solve the side word. In two worlds retain the limiting split weight of every applicable pair. Compute the largest split time with a satisfying assignment. Compare it to the first action that can actually differ. A late required branch deletes the corresponding passing option. A potentially late **optional** report needs a valid no-report continuation. No claim of guaranteed observation follows from a nominal schedule.
3. **Construct one smooth policy.** Use the cone envelope for feasible bands and initialization. Optimize the lateral spline subject to common jets, bounds and incoming motion. Vary station, geometry, timing and release in the same parent search. Handle rejected smooth choices by changing the assignment or refining that cell. No second controller can repair them. Smoothness failure of the current candidate leaves the parent open unless a necessary acceleration cut covers it.
4. **Admit a complete continuation.** Check every swept chart segment, peer, track and derivative through the final hull, recovery dwell or protected wait expiry. Check the old action until delivery, all allowed speed gates, steering, low-speed and hold envelopes. Require any promised backup to have a feasible approach and persistence through the required exposure. Store the verified plan and the actual validity assumptions in a private, decision-indexed audit record. Never write a solver timeout as a physical exclusion.
5. **Choose and issue.** Among eligible alternatives prefer robust recovery, then protected deferral. Use the [lexicographic order](mathematical_formulation.md#7-joint-decision-and-evidence-levels). Recheck any retained policy from the current state against time-aligned supports. When evidence is lost, refuse to claim protection. The supervisor can always inhibit, and its mandatory stop conditions apply even when there is a cached plan.

The scalar proof is exact only for its declared relaxation. The search can use a verified outer relaxation to reject a harder problem. The model may grant passing authority only after its stricter inner checks. Development fixtures deliberately run at multiple evidence levels. The current code comprises small experiments. The full anytime solver over free histories, all uncertainty branches and identified physical envelopes is Phase 4 work.

### A cut that changes the first issued force

In the public two-world test all labels must be in the gated region $12\le x_i\le20$ throughout 12–13 s and satisfy $y_i\ge1$ in one future or $y_i\le-1$ in the other. Require $|\dot b|\le.32$ and start at centroid $(7.4,0)$ in straight .70 m/s trim. Each hull has axial offset $1.5(i-\bar i)$ and alternating $.08(-1)^i$ m lateral offset, re-centred. The gate and information schedule are synthetic, held fixed for the three competitors, with no alternate exit or hidden world flag. In the early case a distinguishing signed contact velocity arrives for the 4.8 s snapshot. In the late case only a 9.0 s snapshot is promised. The nominal software timing makes these usable at 4.9 and 9.1 s respectively.

At $t=12$ the opposed all-hull bounds imply the centroid inequality $2\le 2(.32)(12-r)$. Therefore $r_*=8.875$ s for the centroid relaxation. At 9.1 s the .144 m violation is independent of the orientation, affine fit and slot residuals. This is an exclusion of the stipulated timed gate. It does not validate the brake. Independently test a uniform .175 m/s² deceleration to station 8.8 in four seconds, then stationary occupation to 30 s. The reference foremost five-hull station is 11.8 m.

For the early split keep $b=0$ until 4.9 s. Use $\pm1.12 S((t-4.9)/7.1)$ to 12 s, a one-second plateau and a reverse smoothstep to recover by 21 s, where $S(z)=10z^3-15z^4+6z^5$ on $[0,1]$ with constant extensions. The tail clears by 23 s, then brake to rest by 27 s and observe through 30 s. With the same construction at an effective 8.8 s the rate bound fails. The scalar outer test alone cannot decide that smooth case. The recorded answer is unresolved.

| Quantity | Early split | Late split |
|---|---:|---:|
| Initial proposed velocity per hull, ENU m/s | $(.700,0)$ | $(.665,0)$ |
| Accepted speed at .10 s | .700 | .700 |
| First distinct issued surge at .30 s, N | 6.240 | 5.547 |
| First world-specific issued yaw, N m | $\pm.02912$ at 4.90 s | No split needed for waiting |
| Five-hull nominal result | Both signs cleared the gate | Stopped upstream with over .10 m observed reserve |

The first two early trials have identical received histories before 4.8 s and identical issued inputs through the tick ending at 4.90 s. The proposed speed change in the late trial initially falls under the .07 m/s service threshold. This is why the decision clock alone is insufficient. These are single nominal software probes with ideal navigation, fixed latency and successful acknowledgments. A guaranteed event schedule is **not** an extra v1 field. Without an application-level timing premise common to all methods, include the no-report branch. Do not encode the future in a track ID, seed, message count or mode flag.

## 2. Physical inputs and fixed comparison settings

Keep fourteen scalar task or calibration inputs to the geometric core. Each input is a physical constraint or uncertainty premise. Values below describe development fixtures. A different physical deployment needs independently identified bounds.

| # | Input | Meaning and provenance | Development value |
|---:|---|---|---|
| 1 | $a_i$ | Member enclosing radius from the public profile | .381 m where the historical disk is used |
| 2 | $a_m^o$ | Per-track radius upper bound | .381 m for T8 |
| 3 | $D$ | Effective reference centre floor after erosion | 1.41 m for the matched fold, 1.00 m in the strip, 1.05 m for the hidden-error test |
| 4 | $\mu_o$ | Additional hull–traffic margin from the mission | .48 m |
| 5 | $E_i$ | Conditional position-error allowance by motion regime | .18 m in the historical reference audit, unproved for a real boat |
| 6 | $\epsilon_m^p$ | Capture-position bound, per coordinate in rectangular mode | .0555 m including quantization in the delayed example |
| 7 | $\epsilon_m^u$ | Capture-velocity bound, per coordinate in rectangular mode | .035 m/s there |
| 8 | $\Lambda_m$ | Allowed eastward displacement under the delayed-brake hypothesis | 0 or 6 m. For generic acceleration forecasts substitute the specified acceleration support model |
| 9 | $U$ | Individual axial cap when a strip theorem applies | 1 m/s in the analytic strip |
| 10 | $V$ | Centroid lateral rate | .32 m/s in marine examples |
| 11 | $A_b$ | Centroid lateral acceleration | .18 m/s² |
| 12 | $u_{\max}$ | Reference ground-speed cap | .95 m/s for the historical cruise checks, 1.15 m/s software receiver ceiling |
| 13 | $a_{\max}$ | Reference vector acceleration norm | .18 m/s² in the smooth development probes |
| 14 | $\omega_\chi$ | Reference course-rate cap in transit | $\pi/4-.43$ rad/s above .30 m/s in the historical checks |

Mission chart, starting condition, template, opening, terminal dwell, expiry, required clearances and sensor clock belong to the public task or to a registered shared profile. They are never tuned from the realized traffic. If starting from physical peer clearances, compute $D$ once as specified in the formulation. A stored eroded input is used once. Reference speed .575 m/s denotes a prescribed station rate in F1 and T8. The scalar falsifier and synthetic strip have their own explicitly different units and caps. Fixed plant coefficients and feedback gains are given separately to make the true parameter count auditable.

## 3. Transfer contract and clocks

Follow [`usv-stf/1.0`](../engineering/unified_interface_spec.md) exactly. The planner's callable surface is `reset(Mission)` and `decide(SensorObservation) -> FormationCommand`. One output holds `decision_index`, `member_ids`, `velocity_en_mps` of shape $[N,2]$ and `request_stop`. The planner sees surveyed geometry, public limits, labelled offsets, delivered navigation, timestamped cooperative/detected tracks, bounded age and its own prior local decisions. It cannot read FC internals, ACKs, raw link state, exact current, contact truth, future traffic, hidden scenario IDs or a baseline solution. Missing required critical data or degraded coverage triggers a stop request. Any causal actuator estimate is an uncertainty set over prior permissible decisions and identified delivery models.

| Owner and clock | Requirements |
|---|---|
| Planner every 200 ms | Snapshot only received and validated events, preserve per-channel age and capture, compute within the registered budget and never backdate. Lease ends at the next boundary even after a delayed solve. Use a 100 ms decision period only in the separate matched 10 Hz profile. |
| Dispatcher at two 100 ms opportunities | Freeze the same proposal. Revalidate latest supervisor, geometry and lease before each delivery attempt. If the first send waits for the solve, charge that delay and keep the original expiry. A new wire ID cannot renew an old decision. |
| Receiver and physical engine every 20 ms | Apply only delivered targets. Run software tracking, update lagged dynamics and traffic at matching absolute time, check simultaneous swept footprints. Preserve both endpoints and stop at first contact including a partial terminal decision. |
| Independent supervisor | Manual priority, single writer, watchdog, active override, inhibit on missed deadline, stale required sample, failed integrity, authority loss or terminal event. Stop latches. Distinguish requested, acknowledged, mode-confirmed, rest-observed and physically protected. No autonomous reconnect resume. |

**Velocity projection.** In the software demonstration the prior command remains effective for .10 s after a cutoff. With an already verified reference and estimated ENU position $\hat p_i(t)$, use
$$
\bar u_i=\frac{p_i(t+.30)-p_i(t+.10)}{.20},\qquad
w_i=\bar u_i+.82[p_i(t)-\hat p_i(t)] .
$$
The position gain has units s⁻¹. The interval is the next period of delivered motion. For a different latency, recompute the identified timing envelope and verify all possibilities. A future point used in a calculation must be available on the common prefix or be the output of the same causal policy for every still-indistinguishable history. No implicit preview of a future observation is allowed. A schedule branching inside this commitment interval must use a common candidate command throughout that interval, or be retimed.

Project $w_i$ onto $\{0\}\cup\{u:.20\le\|u\|\le u_{\rm cap},\ u^\top\bar u_i\ge0\}$ for forward motion. First project onto the half-plane, then use its direction with length clipped to the permitted interval, or zero if the projected norm is at most .10 m/s. The threshold follows by equating squared distance to zero and to the .20 m/s floor. With a zero reference at rest choose zero. For mission caps below the floor there is no positive feasible service target in this profile. A protected stationary terminal must include actual drift and speed-service behavior. A zero command alone cannot maintain a prescribed position.

The dispatcher clips the proposed ENU norm to the mission cap, uses $\hat p+.55u$, extends or shortens its ray to [.75,1.05] m when $\|u\|>.05$, then clips along the connected inner fence. If distance is at most .10 m or speed at most .02 m/s send the zero-speed anchor. A positive waypoint has a course hint and no independent yaw command. The agent model allows a speed update only after .4 s, with change at least .07 m/s from the last successful target and no worker in flight. Model a delayed or missing ACK, service floor, old target, clipping and any firmware gate in the admitted continuation. The offline comparison uses send times +40 and +100 ms with delivery +100 and +160 ms, instantaneous successful speed-service ACK at receipt, and .70 or .575 m/s initial confirmed straight trim. These timing assumptions belong only to the test harness.

There is no wire slot for reference derivatives, internal branches, refuge certificates or expiry extensions. The private audit stream logs these separately. The supervisor recomputes its own eligibility checks from accessible state. The normal feedback path sees the delivered waypoint, available speed target and local navigation only. An installed autopilot remains the sole hardware actuator owner. No field PWM output or actual firmware validation is asserted. The historical platform inventory describes four boats, so a five-hull hardware experiment requires additional verified resources.

## 4. Layer 2. Conventional underactuated feedback

The software receiver transforms measured ENU ground velocity into body $(u_g,v_g)$ and computes the bearing error $e_\psi$ from the delivered waypoint and bow. With accepted speed $u_a$ and rate $\varrho$ use
$$
\begin{aligned}
\beta&=\operatorname{atan2}(v_g,\max(.22,u_g)),\\
u_d&=u_a\max(.28,\cos e_\psi),\qquad
\varrho_d=\operatorname{clip}(3.3\sin(e_\psi-.65\beta),-.70,.70),\\
a_d&=\operatorname{clip}(3.6(u_d-u_g),-.53,.46),\\
F_u&=m_1a_d-m_2v_g\varrho+D_u(u_g),\\
N_\psi&=I_z\,4.8(\varrho_d-\varrho)+(m_2-m_1)u_gv_g+D_\varrho(\varrho).
\end{aligned}
$$
At a delivered idle target or captured waypoint set $u_d=\varrho_d=0$ before evaluating the last three lines. This software convention requests active speed regulation. The actual firmware response to idle and HOLD still needs identification. Gains are fixed feedback constants. Surge and yaw cancel nominal still-water coupling and damping. The passive sway equation, lag, saturation, dead zone and environmental disturbances remain present. There is no exact disturbance cancellation claim. A known set of possible tracking deviations must be identified and checked for each regime before claiming conditional execution protection. At large heading errors, near reversal or excessive drift, require a verified capture path or decline movement.

Execute the [coupled mixer and full RK4](mathematical_formulation.md#3-low-level-physics-and-authority). Store previous common effort and the two latest applied normalized pairs separately. Every 20 ms write raw efforts, pre-saturation additive correction (zero), applied efforts, issued screw forces and moment, lagged loads in the evaluator and achieved motion. Never infer hidden forces from an ideal plant query. A pulse-based test uses a coarser direct software profile for **all** routes and cannot substitute for this waypoint comparison.

### Development choices that matter

A separate [direct-actuation stress check](contingency.py) recovers the exact 0.8 s effort prefixes from the benchmark, then runs an ideal own-kinematics servo at 50 Hz through the remaining two-contact refuge. This software-only profile uses its reference inside the controller. No derivative crosses the field interface. It checks 11,000 actual ticks per branch through 240 s, including the stationary phase and rectangular traffic supports. Primary and brake prefixes for both inverse dynamics and multiple shooting pass this finite nominal check. Extending the coarse held-input rule instead produces first bank contact at 39.46–39.52 s. The required actuation continuation is therefore part of the claim. A successful short shooting interval cannot stand in for it.


A negative-control receiver used a 1.25 s⁻¹ position gain, no forward speed projection and coast at idle. In the five-hull late trial it overran the upstream limit by .1133 m. On the chosen delayed-arrival bank trial its sampled error hit .1944 m despite survival. The common .82 s⁻¹ position feedback, feasible service projection and active zero-speed regulation were selected after testing development alternatives. They achieved .0944 m peak sampled error in the latter run. This is a change to the sender and receiver together. No factor attribution, untouched-test-set claim or hard .18 m guarantee is warranted. Keep the negative control, lock the same law for three and five, and test it with separate delay, dropout, current, saturation and idle models.

## 5. Records and failure semantics

Each query should persist the admissible input digest, sensor ages, permitted future supports, branch timing assumptions, committed interval, cell and side counts, any cut and strict witness, deadlines, assignment, chosen smooth reference, worst bank/hull/track margins, effective speed envelope, hold start, expiry, recheck result and a reason for each rejection. Store the decision, dispatches, service attempts, receipts and per-tick actuation separately. Save setup time, P50/P95/P99/maximum and missed decisions by $N$. Track every exposure through the last hull and every paired seed through the common prefix. A stopped survivor, protected refusal, lost certificate, nominal completion, successful recovery and first collision are distinct outcomes.

Phase 4 should reproduce both the affine restriction and full residual class, the same search with safe cuts disabled, a nonbranching commitment, an optimized common-prefix scenario solver, a tuned serial switch and a labelled free-slot planner. Match control authority and tuning effort. Preserve the simplest equal-performing control as a possible final engineering choice. Route III is an offline competitor. It is absent from the CFP online control path.

