# Causal Fleet Passage | Implementation algorithms

The [stand-alone LaTeX source](algorithm_pseudocode.tex) and these blocks use `algorithm` and `algpseudocode`. Concatenate the LaTeX blocks in order to compile a stand-alone copy. Algorithms 1–3 belong to Layer 1. Algorithm 4 is the shared transport boundary and the software realization of Layer 2. The supervisor owns the stop latch and physical authority. It does not choose a maneuver.

[Formulation](mathematical_formulation.md) · [Proofs](theoretical_analysis.md) · [Clock and tuning](method_design.md) · [Executable kernels](causal.py)

## Data and return values

- On reset, validate the ordered labels and array lengths. Centre `offsets_m[N,2]`. Store the SVD basis `Qperp[N,N-rank(B)]`. The ablation fixes `Y[N-rank(B),2]` to zero. Initialize the sensor histories, always in mission time, and invalidate every prior plan.
- Each cutoff owns an immutable v1 observation, a computation deadline, an expiring action lease, a set of prior reachable states, a finite set of possible histories and their common prefixes. The saved plan includes incoming jets and the two most recent applied inputs or the planner's causal sets for them. Raw actuator feedback unavailable to the planner must stay at the receiver.
- A cell encloses release times, station speed, shape and residual coefficients, committed motion, observation and action epochs, entry and recovery constraints, and waiting-site occupancy. Treat a single fixed schedule as a singleton. A complete cell includes every relevant branch. Transverse movement is left free until constrained by its rate and smooth witness.
- Keep certified negative cuts, individually rejected candidates, open cells and verified policies in distinct records. Every certificate has an evidence level and an expiry. Internally return `PASS`, `DEFER`, `EXCLUDED` for a specific target, or `UNRESOLVED`. Exclusion of a crossing may coexist with a verified deferral. The public decision always has the same four v1 fields.
- A **budget guard** checks monotonic time inside every potentially long refinement, root solve, factorization and validation. Reserve time for a verified return and serialization. A missed hard deadline always invokes the registered stop policy. No in-flight calculation may block the independent watchdog.

```latex
\documentclass[10pt]{article}
\usepackage[margin=22mm]{geometry}
\usepackage{amsmath,amssymb,algorithm,algpseudocode}
\algrenewcommand{\textproc}{\textbf}
\newcommand{\True}{\mathrm{true}}
\newcommand{\Fail}{\mathrm{unresolved}}
\newcommand{\Stop}{\mathrm{stop}}
\newcommand{\Sat}{\mathrm{sat}}
\newcommand{\Bad}{\mathrm{excluded}}
\newcommand{\clip}{\operatorname{clip}}
\begin{document}
\begin{algorithm}[H]
\caption{Layer 1. One causal fleet decision}
\begin{algorithmic}[1]
\Function{Decide}{$\mathcal H_{t_0},\mathcal M$}
  \State Freeze the delivered snapshot at $t_0$ and the ordered public mission $\mathcal M$
  \If{any required acquisition, bound, label or coverage check fails}
    \State \Return \Call{ZeroBatch}{$\Stop$}
  \EndIf
  \State $\mathcal X_0\gets$ reachable continuation under the old decision until new delivery
  \State $\mathcal T\gets$ admissible observation histories, including allowed missing reports
  \State $\mathcal W_0\gets$ forecast and execution supports from the cutoff onward
  \State $\mathcal I\gets$ unexpired plans reverified for $(\mathcal X_0,\mathcal T,\mathcal W_0)$
  \State $\mathcal Q\gets$ covering cells for passage, recovery and protected waiting
  \While{$\mathcal Q\ne\varnothing$ and sufficient budget remains}
    \State $C\gets$ next deterministic cell in order of possible terminal outcome and time
    \State $G_C\gets$ necessary clauses covering every member of $C$
    \If{a uniform strip, terminal or time cut holds, or $G_C$ is inconsistent}
      \State Log exclusion with active times, supports, signs, labels and positive reserve
      \State \textbf{continue}
    \EndIf
    \State Pick a trial schedule $z=(s,v,F,Y)$ and a terminal option in $C$
    \State $\mathcal A\gets$ guarded continuous bounds for $z$ on $\mathcal T$
    \State $(r_*,\Sigma_{\rm use},\mathcal E)\gets$ \Call{Reach}{$\mathcal A,\mathcal T,G_C$}
    \If{the declared causal timing passes and $\Sigma_{\rm use}$ is nonempty}
      \For{side assignments $\sigma$ in $\Sigma_{\rm use}$ while budget remains}
        \State $b_0(y)\gets\sup_{x,\alpha\ {\rm active}}[\ell_\alpha(x)-Vd_{\mathcal T}(x,y)]$
        \State $\Pi\gets$ \Call{SmoothAndVerify}{$z,b_0,\sigma,\mathcal X_0,\mathcal W_0$}
        \If{$\Pi$ covers every required history through its terminal condition}
          \State Add only the verified tickets of $\Pi$ to $\mathcal I$
        \EndIf
      \EndFor
    \EndIf
    \State Log the tested schedule, its timing cut or failure and the remaining domain
    \State Subdivide undecided parts of $C$ or retain them as unresolved
  \EndWhile
  \If{hard deadline missed or no eligible policy remains}
    \State \Return \Call{ZeroBatch}{$\Stop$}
  \EndIf
  \State $\Pi^*\gets$ best verified policy by outcome, time, reserve and smoothness
  \State $u\gets$ its first common, already checked, projected ENU command
  \State Store the proof record, original lease, observation dependencies and expiry locally
  \State \Return $(\mathrm{index},\mathrm{memberIDs},u,\mathrm{false})$
\EndFunction
\end{algorithmic}
\end{algorithm}
```

**Implementation of cell processing.** Parameterize station by nonnegative speed controls and a time integral, or impose nonnegative derivative controls on station pieces. Optimize the map $F$ and residual coefficients jointly with station, knot durations and release. Use the gauge only where it is regular. For each time box enclose positions and their derivatives over coefficient ranges using Bernstein coefficients or outward interval arithmetic. Split at possible changes of contact activity, chart segment, sign continuity or shared prefix. Recompute bounds on child cells. Trials can start from a warm feasible policy, interval midpoint or constrained joint step within the cell. A trial's negative result may remove only the exact schedules it covers. Keep the parent until all its alternatives are accounted for. Do not bisect over entry time under an assumed monotone feasibility predicate.

## Exact scalar subproblem

Use one signed integer per connected component, with 0 reserved for unconditional truth. A conflict of guards $g,h$ forbids their conjunction. Two constants imply immediate contradiction. If one is constant, repeat the other literal. Discard complementary guards. Insert $g\to\neg h$ and $h\to\neg g$. A two-pass strongly connected component algorithm provides the assignment or a contradiction. An infeasible instance should retain implication paths between a literal and its complement for replay.

```latex
\begin{algorithm}[H]
\caption{Layer 1. Rate feasibility and a weighted two-world deadline}
\begin{algorithmic}[1]
\Function{Reach}{$\mathcal A,\mathcal T,G_C$}
  \State $\mathcal E\gets$ the fixed clauses $G_C$ with weight $-\infty$
  \For{each ordered lower and upper piece $(\alpha,\beta)$}
    \State $(g,h)\gets$ their two activation guards
    \State $D(t,u)\gets\ell_\alpha(t)-h_\beta(u)$
    \If{solving for a variable split of two worlds with fixed data}
      \State $P\gets$ their time rectangle clipped by $D\pm V(t-u)\ge0$
      \If{$P=\varnothing$ or either affine margin has maximum zero on $P$}
        \State \textbf{continue}
      \EndIf
      \If{the pieces are in the same world}
        \State $c\gets-\infty$
      \Else
        \State $c\gets\min_{(t,u)\in\operatorname{vertices}(P)}(t+u-D(t,u)/V)/2$
      \EndIf
      \State Store $(c,g,h)$ with the limiting and strictly active witnesses in $\mathcal E$
    \Else
      \State $d\gets\sup_{x,y}[D(t_x,t_y)-Vd_{\mathcal T}(x,y)]$ on these pieces
      \If{$d>0$ is proved}
        \State Store $(-\infty,g,h)$ with a strict violating pair in $\mathcal E$
      \ElsIf{$d\le0$ cannot be proved}
        \State Mark the comparison unresolved and refine or defer the trial
      \EndIf
    \EndIf
  \EndFor
  \State $G(r)\gets\{\neg g\lor\neg h : (c,g,h)\in\mathcal E,\ c<r\}$
  \If{$G(0)$ is unsatisfiable}
    \State \Return $(\Bad,\varnothing,\mathcal E)$
  \EndIf
  \If{variable split}
    \State Sort the distinct finite weights in $[0,T]$ together with $0,T$
    \State $r_*\gets$ last feasible candidate by binary search and implication components
    \State $r_{\rm use}\gets$ required effective split under the declared timing model
    \If{$r_{\rm use}>r_*$}
      \State \Return $(r_*,\varnothing,\mathcal E)$
    \EndIf
  \Else
    \State $r_*\gets\mathrm{fixedTree}$ and $r_{\rm use}\gets0$
  \EndIf
  \State $\Sigma_{\rm use}\gets$ satisfying assignments of $G(r_{\rm use})$, generated on demand
  \State \Return $(r_*,\Sigma_{\rm use},\mathcal E)$ with all unresolved flags
\EndFunction
\end{algorithmic}
\end{algorithm}
```

The polygon branch requires rational affine pieces and $V>0$. The two worlds must have fixed domains and compatible non-lateral actions before each candidate split. Split the two directed comparisons explicitly. Curved support pairs need an analytic extremum or certified interval test. With bounded numerical uncertainty, an optimistic graph may exclude a schedule if still infeasible. A pessimistic feasible graph may seed construction. Label the gap unknown. An unresolved extremum never certifies a rate-only witness without an independent complete check. With more than two worlds test the actual tree and exogenous history distances. Never apply the binary formula to an arbitrary multistage timing tradeoff.

When $r_{\rm use}<r_*$ solve again at the actual required split to retain all eligible signs. If a smooth witness fails, branch on already assigned signs with unit clauses and solve the remaining binary problem. This can enumerate exponentially many leaves. A general assignment-blocking clause need not be binary.

## Smooth witness and complete validation

Use piecewise quintic Bernstein controls $b_j$ on intervals of fixed duration $h$ after fixing $z$. Share coefficients over common edges. Use $5(b_{j+1}-b_j)/h$ and $20(b_{j+2}-2b_{j+1}+b_j)/h^2$ as velocity and acceleration controls. Require matching endpoint jets at joins, prescribed entry state and the chosen dwell or terminal constraints. For an outwardly enclosed lower bound use a **majorant** on each piece for inner construction and a minorant for a necessary exclusion. Reverse the directions for upper bounds. Degree elevate before coefficient comparisons. With affine upper and lower envelopes their values at the six control abscissae are their quintic Bernstein coefficients. Use the exact Gram integral of $\ddot b^2$ or another registered quadratic objective. The resulting fixed-schedule QP is a sufficient construction on that subdivision. A feasible spline lying outside an overly tight coefficient box can still exist.

```latex
\begin{algorithm}[H]
\caption{Layer 1. Construct and verify the selected continuation}
\begin{algorithmic}[1]
\Function{SmoothAndVerify}{$z,b_0,\sigma,\mathcal X_0,\mathcal W_0$}
  \State Split at joins, activation limits, end gates, action epochs and terminal events
  \State Build sufficient inner lateral bands for the fixed signs and geometry
  \State Join polynomial jets at nodes and share all pre-branch controls
  \State Solve the constrained quadratic smoothing problem initialized by $b_0$
  \If{no certified candidate is available}
    \State \Return $\Fail$
  \EndIf
  \For{every branch, interval and physical label $i$}
    \State Compute $p_i,\dot p_i,\ddot p_i$ including rotation and residual derivatives
    \State Check both banks, vertices, exclusions, portal times and all assigned edges
    \State Check all $j>i$ peer pairs and every external track support
    \State Isolate roots of $\|\dot p_i\|^2-u_{\min}^2$ and test both one-sided joins
    \State Verify speed, acceleration and the exact course inequality on transit
    \State Verify the actual low-speed, brake and hold regimes separately
    \State Check all swept inequalities by rigorous enclosures or polynomial extrema
    \If{a violation or unbounded numerical gap remains}
      \State \Return $\Fail$ with the failing subinterval and constraint
    \EndIf
  \EndFor
  \State Form the actual common ENU proposals including projection and expiry
  \State Propagate $\mathcal X_0$ through committed, delayed and gated commands
  \State Verify every branch of the declared tracking and forecast envelopes
  \State Include any promised backup from its last common reachable state
  \If{passing}
    \State Require all labelled exits and the full simultaneous recovery dwell
  \Else
    \State Require a reachable refuge, protected occupancy and $T_e\ge T_{\rm req}$
  \EndIf
  \If{any required premise or terminal check is missing}
    \State \Return $\Fail$ with the strongest evidence level actually obtained
  \EndIf
  \State \Return the verified policy, supporting intervals and first common ENU command
\EndFunction
\end{algorithmic}
\end{algorithm}
```

For a polynomial segment, extrema of speed squared and acceleration squared occur at endpoints or roots of their derivatives. On every positive-speed arc check the minimum of both $\omega_\chi \|\dot p_i\|^2\pm\det(\dot p_i,\ddot p_i)$. Use rational Sturm isolation or enclosing Bernstein bounds and recursive subdivision. For a line segment of a bank separate the closest-point cases at projection parameters 0 and 1. Test both endpoints and the interior projection formula where appropriate. For relative polynomial centres subtract synchronous controls before bounding squared distance. At a motion discontinuity handle the change as a separate event. Reject a geometry based on one negative witness only at the level it covers. For plant chords the additional continuous allowance is bounded by $A_{\rm rel}h^2/8$ under the conditions of [T5](theoretical_analysis.md).

## Command path and receiver

The planner emits one immutable batch of labelled ENU proposals. At the dispatcher, validate freshness, manual and FC authority, deadline, lease and all safety checks again. Track in-flight speed changes independently of a received waypoint. The software receiver uses no lateral force. Only the logged applied pair enters the drive model. On hardware the approved autopilot owns physical actuation and the software mixer is disabled.

```latex
\begin{algorithm}[H]
\caption{Dispatch boundary and Layer 2 software tracking}
\begin{algorithmic}[1]
\Procedure{Dispatch}{$\mathrm{batch},t$}
  \If{stop requested, veto, stale data, missed deadline or lease expired}
    \State Cancel queued motion, latch stop and preserve manual authority
    \State Request coordinated HOLD from authorized writers and track confirmations
    \State \Return
  \EndIf
  \For{each member in the complete validated batch}
    \State Limit the ENU norm and project the waypoint ray onto the connected inner fence
    \State Send idle for a clipped distance $\le .10$ or a requested speed $\le .02$
    \State Otherwise send a fresh waypoint ID under the original decision lease
    \State Apply the speed floor, change threshold, retry interval and worker gate
  \EndFor
\EndProcedure
\Function{Track}{$\hat p,\hat v_{\rm EN},\psi,\varrho,p_{\rm wp},u_a,c_T$}
  \State $(u_g,v_g)^\top\gets R(\psi)^\top\hat v_{\rm EN}$
  \State $e_\psi\gets\arg(p_{\rm wp}-\hat p)-\psi$ if moving, zero if captured
  \State $\beta\gets\operatorname{atan2}(v_g,\max(.22,u_g))$
  \State $u_d\gets u_a\max(.28,\cos e_\psi)$
  \State $\varrho_d\gets\clip(3.3\sin(e_\psi-.65\beta),-.70,.70)$
  \If{idle or waypoint captured}
    \State $u_d,\varrho_d\gets0,0$
  \EndIf
  \State $a_d\gets\clip(3.6(u_d-u_g),-.53,.46)$
  \State $F_u\gets m_1a_d-m_2v_g\varrho+D_u(u_g)$
  \State $N_\psi\gets4.8 I_z(\varrho_d-\varrho)+(m_2-m_1)u_gv_g+D_\varrho(\varrho)$
  \State $l\gets g((F_u-N_\psi/d_a)/2)$ and $s_R\gets g((F_u+N_\psi/d_a)/2)$
  \State $\bar c\gets\clip((l+s_R)/2,-.75,.75)$ and $d_T\gets(s_R-l)/2$
  \State $c_T\gets c_T+\clip(\bar c-c_T,-.012,.012)$
  \State $a^{\rm raw}\gets(c_T-d_T,c_T+d_T)$ and $a^{\rm corr}\gets(0,0)$
  \State $a^{\rm app}\gets\clip(a^{\rm raw}+a^{\rm corr},-1,1)$
  \State Quantize and apply the asymmetric hard screw curves including the dead zone
  \State Store both previous applied samples, update the lag estimate and log issuance
  \State \Return $(F_L+F_R,d_a(F_R-F_L),c_T)$ to the software plant only
\EndFunction
\end{algorithmic}
\end{algorithm}
\end{document}
```

A single clock owner executes the following order. The discretionary solver budget is separate from the timestamp used by the watchdog.

| Boundary | Required operation |
|---|---|
| Start of decision, tick $10n$ | Drain valid received data in recorded order. Freeze exactly one snapshot. Start the original 200 ms lease and compute without changing earlier commands. |
| First and second dispatch | Recheck before each attempt. The demonstration sends at ticks $10n+2$ and $10n+5$. Delay is charged once. These choices can be replaced by a measured profile with renewed verification. |
| Each 20 ms tick | Apply received commands only. In the demonstration deliveries occur at $10n+5$ and $10n+8$. Advance every lagged eight-state hull and moving contact to the same absolute epoch. Check all simultaneous sweeps, update histories and stop on first collision. |
| Terminal interval | Preserve the partial interval and the exact last issued input. End the mission clock. If observation of a later response is required, create a separate post-terminal record. |
| New forecast | Keep an old proof only with valid assumptions, state inclusion, compatible policy, clock alignment, support inclusion and adequate expiry. Otherwise reverify or mark lost coverage. |

## Minimal Phase 4 unit-test map

| Invariant | Existing development oracle |
|---|---|
| Rotating reference, nonzero residual and passive sway | `hidden_and_kinematics` and `propulsion` in [verify_theory.py](verify_theory.py) |
| All guards, strict conflicts, no-recursion SCC and exact split | `tree_exhaustion`, `deadlines`, `weighted_sides` and `deadlines_and_reuse` |
| Unresolved family, short channel, all ten peers | `cell_checks`, `orientation_checks` and `packing` |
| Known and uncertain T8 arrivals | `switch_and_archives` and `physical_switch_and_refuge` |
| Identical prefix and actual delayed issued action | `clock_and_gate` and [control_replay.py](control_replay.py) |
| Full direct-actuator fallback and five-hull propulsion | `finite_backup` and [contingency.py](contingency.py) |
| Solver times and complete denominators | `validate_benchmark` and [benchmark_results.json](benchmark_results.json) |

The pseudocode specifies the intended general online algorithm. The Python prototypes cover the listed kernels, closed-form witnesses, scenario subproblems and software receiver. They do not implement a full arbitrary-chart optimizer, a certified interval integrator for the perturbed plant or a field adapter.

