# Causal Fleet Passage | Mathematical formulation

**Phase 2 design lock · 1 January 2027.** The object of study is a labelled fleet that must occupy a finite reach at the right times. A report can arrive too late to preserve that option, even when each traffic future separately allows it. The controller chooses one action for all futures still indistinguishable at the time of action. All quantities are in SI units.

[Design](method_design.md) · [Proofs and limits](theoretical_analysis.md) · [Algorithms](algorithm_pseudocode.md) · [Evidence and decision](../docs/research_direction.md) · [Interface](../engineering/unified_interface_spec.md)

## 1. Quantities and scope

| Symbol | Meaning |
|---|---|
| $i,j\in\{0,\ldots,N-1\}$, $m=1,\ldots,M$ | Labelled members and external tracks. $K$ counts connected longitudinal overlap components across all hulls, tracks and branch segments after identifying common events. |
| $t,t_0,T,T_e,T_d$ | Absolute mission seconds, current cutoff, end of planning interval, last covered instant of a particular witness, mission deadline. For the split theorem translate $t_0$ to zero. |
| $\omega,\mathcal W,\mathcal T,x,y$ | Exogenous history, admissible history set, observation tree, points on that tree. Subscripts $E,N$ identify east and north coordinates. |
| $\Pi,\mathcal H_t,r,r_*,t_{\rm rx}$ | Policy, available observation history, trial effective split time, latest feasible effective split, packet receipt. Hull yaw rate is $\varrho_i$, never $r$ in a derivation. |
| $\gamma(s),\hat t(s),\hat n(s),\kappa(s)$ | Unit-speed public centreline, tangent, left normal, signed curvature. $s$ is the station of a chosen centreline footpoint. |
| $c,s,b,v,\theta,q,F$ | ENU centroid, station, signed lateral displacement, $\dot s$, formation orientation, shape coordinates, planar linear map. $v$ differs from each vessel's body sway speed $v_{g,i}$. |
| $P^0,P,B,Q_\perp,Y,Z,\delta_i$ | Centred nominal and current labelled rows, affine design, orthogonal complement, independent residual coordinates, residual matrix and its $i$th row transposed. |
| $R(\alpha),J_2,p_i,\psi_i,\chi_i$ | Counterclockwise rotation, quarter turn $R(\pi/2)$, reference hull centre, bow yaw, reference ground course. $p_i^{\rm act}$ denotes physical position. |
| $D,U,V,A_b$ | Peer centre floor for the specified contract, individual axial speed cap when imposed, centroid lateral rate cap, centroid lateral acceleration cap. $U_c$ denotes prescribed centroid cruise. |
| $a_i,a_m^o,E_i,\rho_m,\mu_b,\mu_o,\mu_p$ | Enclosing hull and traffic radii, position tracking allowance, contact forecast allowance, additional bank, traffic and peer clearances. |
| $\ell_\alpha,h_\beta,g_\alpha,g_\beta$ | Elementary lower and upper bounds on $b$ and their activating guards. $L_b,H_b$ denote their active envelopes. |
| $L,w,G,k,\tau$ | Eroded strip length, full usable centre width, duration of a common opening, number of steps per V arm, first entry. |
| $X_i,\nu_i,\tau_{u,i},\tau_{\varrho,i}$ | Eight-state plant, body ground velocity and yaw rate, lagged surge force and yaw moment. Superscript $\mathrm{cmd}$ denotes a request. |
| $\mathcal I,\mathcal F,\mathcal O$ | Verified inner set, true feasible set for the stated class, necessary outer set. Every set carries a task and evidence level. |

Use closed design inequalities at the prescribed positive physical clearances. A physical swept touch or engine contact is failure at its first interval. In synthetic centre-only strip tests the erosion has already occurred and exact equality is part of the mathematical problem. A positive tolerance in a numerical optimizer cannot relax a hard boundary.

## 2. Unified labelled geometry

Take the rows $p_i^{\rm off}$ from `Mission.offsets_m`, in the immutable order of `member_ids`. Subtract their mean once, obtaining $(p_i^0)^\top$ in $P^0$. Convert any designated lead-slot reference consistently to a centroid. With $B=[P^0,\mathbf1]$, choose $Q_\perp$ by a rank-revealing QR or SVD of $B$. Its columns are an orthonormal basis of $\ker B^\top$. Plan

$$
\begin{aligned}
P &=\mathbf1c^\top+P^0 F^\top+Z,\qquad F=R(\theta)A(q),\\
p_i &=c+R(\theta)A(q)p_i^0+\delta_i,\qquad
Z=Q_\perp Y,\qquad B^\top Z=0,\qquad \delta_i=Z_{i,:}^{\top}.
\end{aligned}
$$

$P^0,P,Z\in\mathbb R^{N\times2}$ and $Y\in\mathbb R^{(N-\operatorname{rank}B)\times2}$. For noncollinear templates $\operatorname{rank}B=3$. The same code has zero residual variables at three vessels and four independent scalar residuals at five. Fixing $Y=0$ is the common-affine ablation. A finite residual limit $\|\delta_i\|\le\delta_{\max}$ defines an intermediate class. The unrestricted comparison removes that limit and artificial bounds on $F$, retaining every physical and mission constraint. A three-vessel reference can still be excluded by shape or dynamic restrictions.

For nonsingular first column use the gauge
$$
A(q)=\begin{pmatrix}q_1&q_2\\0&q_3\end{pmatrix},\quad q_1>0,\quad
\theta=\operatorname{unwrap}(\arg F_{:,1}).
$$
Allow signed $q_3$ only if the task permits inversion. At a singular chart boundary work directly in $F$, or use a second-column chart with recorded transition. Interpolate $F$ in a single physical frame across joins. No unique $\theta$ is claimed at rank loss. For a collinear template use a rank-revealing basis of its affine hull, projected station order and labelled distances. Do not invert a singular planar fit. If a task requires nonzero signed areas, a line formation is inadmissible in that task.

Set $c=\gamma(s)+b\hat n(s)$ and $v=\dot s$. On a smooth chart piece with a unique projection and $1-\kappa b>0$,
$$
\dot c=(1-\kappa b)v\hat t+\dot b\hat n,\qquad
\ddot c=\big[(1-\kappa b)\dot v-\kappa'(s)b v^2-2\kappa v\dot b\big]\hat t
+\big[\ddot b+\kappa(1-\kappa b)v^2\big]\hat n .
$$
$R$ and $Z$ use ENU, with $\delta_i$ outside the rotation. Write $\Omega=\dot\theta$. Then
$$
\begin{aligned}
\dot F&=R(\theta)(\dot A+\Omega J_2 A),\\
\ddot F&=R(\theta)(\ddot A+2\Omega J_2\dot A+\dot\Omega J_2 A-\Omega^2 A),\\
\dot p_i&=\dot c+\dot Fp_i^0+\dot\delta_i,\qquad
\ddot p_i=\ddot c+\ddot Fp_i^0+\ddot\delta_i.
\end{aligned}
$$
These derivatives include rotation, shear and residual motion. The centroid speed $v$ alone cannot bound individual station rates. On a straight reach $p_i=(s+\xi_i,b+\eta_i)$ in the local tangent frame. Once $(s,F,Y)$ are fixed, $(\xi_i,\eta_i)$ are independent of $b$. The scalar theorem requires this separability or another proved reduction. For a bend one can intersect the line traced by varying $b$ at fixed $s$ with the eroded geometry. Disconnected line sections require explicit cell choices. If the frame, contact set or non-lateral action depends on $b$, use verified outer enclosures or the full planar constraints.

Use labelled V rows $(-d_f|j|,d_l j)$ for $j=-k,\ldots,k$, centred, $d_f,d_l>0$. A staggered control uses axial spacing $d_x$ and alternating transverse offsets $\pm d_y$, centred. All layout dimensions, required edges, allowable order changes and recovery orientation belong to the announced task. A V has collinear labels along each arm. Only registered noncollinear triples may be required to preserve signed area. Where applicable impose
$$
\|p_i-p_j\|\ge D_{ij},\quad
\underline d_{ij}\le \|p_i-p_j\|\le\overline d_{ij},\quad
\sigma_{ijh}\det[p_j-p_i,p_h-p_i]\ge A_{ijh}^{\min}.
$$
Ordered longitudinal gaps, radio range and wake exclusion can be declared independently. No hydrodynamic wake model or universal minimum area is implied by the strip theorem.

## 3. Low-level physics and authority

Use east/north position, yaw counterclockwise from east, body axes forward/port. Suppress $i$ in the single-hull equations. The state matches the historical order `x,y,psi,u,v,r,tau_u,tau_r` with local notation
$$
X=(p_E^{\rm act},p_N^{\rm act},\psi,u_g,v_g,\varrho,\tau_u,\tau_\varrho)^\top,\quad
\nu=(u_g,v_g,\varrho)^\top .
$$
Let $Q=R(\psi)$, $(C_x,C_y)^\top=Q^\top C_{\rm EN}$, $(a_x^c,a_y^c)^\top=Q^\top\dot C_{\rm EN}$ for a spatially uniform inertial current. Define $u_w=u_g-C_x$, $v_w=v_g-C_y$. Rotate the inertial derivative once. A spatially varying field needs its material derivative and a separately validated model. The benchmark uses the [audited Fossen model](../audit/project_audit.md#11-single-hull-dynamics)
$$
\begin{aligned}
\dot p^{\rm act}&=Q(u_g,v_g)^\top,\qquad \dot\psi=\varrho,\\
m_1\dot u_g&=m_1\varrho C_y+(m_1-m_0)a_x^c+m_2 v_w\varrho-D_u(u_w)+\tau_u+f_u,\\
m_2\dot v_g&=-m_2\varrho C_x+(m_2-m_0)a_y^c-m_1u_w\varrho-D_v(v_w)+f_v,\\
I_z\dot\varrho&=(m_1-m_2)u_w v_w-D_\varrho(\varrho)+\tau_\varrho+f_\varrho,\\
T_a\dot\tau_u&=F_L+F_R-\tau_u,\qquad
T_a\dot\tau_\varrho=d_a(F_R-F_L)-\tau_\varrho .
\end{aligned}
$$
Nominal $(m_0,m_1,m_2,I_z)=(6,7.2,12,0.88)$ in kg and kg m², $T_a=0.095$ s, $d_a=0.14$ m. $D_j(z)=(A_j+B_j|z|)z$ with ordered pairs $(4.2,6.8),(14,24),(1.65,2.2)$. External force and moment $f$ include wind, wave or other specified loads. The quiet-water probes explicitly set $C_{\rm EN}=\dot C_{\rm EN}=f=0$. Preserve the mass, drag and lag multipliers of a declared perturbation model. No claim of identified boat coefficients follows. In still water the three Coriolis power terms cancel exactly. Sway has no control input.

The software allocation for desired generalized force $(F_u,N_\psi)$ starts from $f^*_{L,R}=(F_u\mp N_\psi/d_a)/2$. Invert each via
$$
g(f)=\begin{cases}0&|f|<10^{-6},\\
\operatorname{sgn}(f)[25+375\min(1,|f|/F_{\lim}(f))]/400&\text{otherwise},
\end{cases}
\quad F_{\lim}(f)=\begin{cases}26&f\ge0,\\16&f<0.\end{cases}
$$
Let $g_L,g_R$ be those two values, $\Delta=0.02$. Limit $(g_L+g_R)/2$ to $[-.75,.75]$ and move the previous common input $c_T$ toward it by at most $0.60\Delta$. Keep $d_T=(g_R-g_L)/2$. The raw pair is $(c_T-d_T,c_T+d_T)$. The pre-saturation additive correction is identically zero in CFP. Record it separately. Clip the resulting pair to $[-1,1]^2$ and round $n_\lambda=400a_\lambda^{\rm app}$ to nearest integer, ties to even, $\lambda=L,R$. Then
$$
F_\lambda=\max(0,(|n_\lambda|-25)/375)
\begin{cases}26&n_\lambda\ge0,\\-16&n_\lambda<0.\end{cases}
$$
Counts $\pm25$ are inside the dead zone. Common slew does not imply a separate slew limit on either screw. Preserve the common state before clipping. Carry two previous applied pairs, the current issuance and a causal lag estimate across horizons. Initialize by declared trim or rest and log resets. The reviewer sees requested, raw, corrective, applied, quantized, issued and lagged quantities separately. Integrate all eight states by differentiable RK4 at 20 ms using the actual held issued loads, even when the policy period is longer. The hard physical replay retains the true rounding, saturations and dead zone.

The transferable profile publishes only ENU ground velocities. The dispatch and receiver equations are in [the design](method_design.md). Measurements of actual $X$, hidden loads, scripts and exact delivered forces cannot enter the planner. Direct-force prediction is a separate software diagnostic.


## 4. The admissible information and forecast sets

At $t_0$ freeze the v1 public mission, the ordered `SensorObservation` and prior local decisions. $\mathcal H_{t_0}$ includes only packets already received and validated, with a consistent acquisition epoch, bounded age and a registered uncertainty bound. Keep per-field epochs. Reject duplicates, future, stale or out-of-order acquisitions and never refresh their age by propagation. History is reset at session start. A required missing fix, unreliable contact coverage or an unknown error bound inhibits the normal action. Supervisor-only status can veto movement without becoming a planning feature.

At a measured epoch $\sigma_m$, a constant-velocity estimate $(\hat o_m,\hat u_m)$ with position and velocity error bounds $\epsilon_m^p,\epsilon_m^u$ and acceleration bound $\bar a_m$ induces
$$
\hat o_m(t)=\hat o_m+\hat u_m(t-\sigma_m),\qquad
\rho_m(t)=\epsilon_m^p+\epsilon_m^u h+\tfrac12\bar a_m h^2+\epsilon_m^{\rm clock},
\quad h=t-\sigma_m\ge0.
$$
Use a uniform upper elapsed time and a bound on nominal centre translation from timestamp uncertainty. For example, if the elapsed-time estimate is $\hat h$ with error at most $\epsilon_t$, use $h=\hat h+\epsilon_t$ in the radius, $\hat h$ in the centre and $\epsilon_m^{\rm clock}=\|\hat u_m\|\epsilon_t$. Count delivery, buffering, solve, previous-command hold and dispatch once through the absolute occupancy time. For a predicted fix at cutoff propagate from its stated prediction epoch with the already accumulated uncertainty. Its real acquisition still determines freshness. Covariance alone is insufficient for a deterministic support bound.

A finite set of externally specified exogenous motion hypotheses may replace this disk with support sets $\mathcal O_m^\omega(t)$ built by a causal estimator. Keep every consistent future. Do not select a hidden driver. The delayed-braking example uses a rectangle around constant westbound tracks with an allowed eastward displacement in $[0,6]$ m. This assumption is checked separately. The interface has no branch scheduler or ground-truth prediction field. A guaranteed future distinguishing event must follow from common, independently specified sensing assumptions and the available observations. In its absence include a no-report continuation through expiry. If sensing or reactions depend on the planned action, the fixed-tree theorem may be applied only to a justified outer relaxation or a fixed conditional subtree. It does not settle the general interactive game.

The observation tree identifies equal usable histories. With $x,y\in\mathcal T$ having absolute times $t_x,t_y$, let $t_a$ be their last common ancestor time. Its elapsed-time metric is
$$
d_{\mathcal T}(x,y)=t_x+t_y-2t_a .
$$
A policy is one function on this tree. Commands, held references, committed states and estimator memory are identical through any common prefix. For a reception time $t_{\rm rx}$ the first usable split is the earliest time at which a distinct action can take effect. A conservative map is
$$
d_{\rm cut}(t_{\rm rx})=\min\{t_n\ge t_{\rm rx}\mid\text{packet included at cutoff }t_n\},\qquad
r_{\rm eff}=\mathcal D\big(d_{\rm cut},\Delta_{\rm solve},\Delta_{\rm queue},\Delta_{\rm service},\mathcal H\big).
$$
$\mathcal D$ applies dispatch, delivery, timing quantization, committed inputs and the receiver's actual gate. A bounded response delay may be added if it is part of the certified abstraction. Unbounded delay is a no-report case. For a monotone delay law the latest admissible receipt is $\sup\{t_{\rm rx}\mid r_{\rm eff}(t_{\rm rx})\le r_*\}$. Test attainability of the endpoint separately. Only under a fixed additive delay $\lambda$ with no rounding is this simply $r_*-\lambda$. For exclusion use an **optimistic lower bound** on when commands can first differ in a required late history. For admission use the entire admissible timing range, including the worst late history. A delay upper bound alone cannot prove that every actual packet is too late.

## 5. Chart, traffic and continuous sides

Let $\mathcal C$ be the surveyed operating set with banks, assigned entrance and terminal constraints and static exclusions. Let $\mathbb B(a)$ be the closed Euclidean disk of radius $a$. Require
$$
p_i(t)\in\mathcal C\ominus \mathbb B(e_i),\qquad e_i=a_i+\mu_b+E_i .
$$
In a straight chart with lower bank $f_-(x)$ and upper bank $f_+(x)$ the exact centre limits away from unmodelled edges are
$$
f_{+,e}(x)=\inf_{|z|\le e}\big[f_+(x+z)-\sqrt{e^2-z^2}\big],\qquad
f_{-,e}(x)=\sup_{|z|\le e}\big[f_-(x+z)+\sqrt{e^2-z^2}\big].
$$
Thus $f_{-,e_i}(s+\xi_i)-\eta_i\le b\le f_{+,e_i}(s+\xi_i)-\eta_i$. Test the end planes and every vertex separately or perform the full set erosion. A portal in the interior of the surveyed reach has a time condition and is traversable during its window. A physical end wall remains a wall. A circular overapproximation is sufficient for the enclosed body. A disk-class exclusion alone does not exclude every oriented footprint.

For tracked disk centres define $J_{im}=a_i+a_m^o+\mu_o+E_i+\rho_m$. Each reference hull requires
$$
\|p_i-\hat o_m\|\ge J_{im},\qquad
\|p_i-p_j\|\ge D_{ij}=\max(D_{\rm mission},a_i+a_j+\mu_p)+E_i+E_j .
$$
The displayed $D_{\rm mission}$ is a physical centre floor. When the mission gives an already eroded floor $D$, use that $D$ directly. Similarly use $\operatorname{dist}(p_i,\mathcal O_m^\omega)\ge a_i+a_m^o+\mu_o+E_i$ for a forecast centre set. Avoid counting the same source of uncertainty twice.

For each connected component of $|\Delta_{im}|<J_{im}$ with $\Delta_{im}=s+\xi_i-\hat o_{m,E}$ in the straight frame, define $d_{im}=\sqrt{J_{im}^2-\Delta_{im}^2}$. A sign literal $z_\ell$ selects
$$
\begin{array}{ll}
+:\quad b\ge \hat o_{m,N}-\eta_i+d_{im},&
-:\quad b\le \hat o_{m,N}-\eta_i-d_{im}.
\end{array}
$$
Here north denotes local positive transverse and carries no regulatory meaning. At isolated tangency $|\Delta|=J$ no open forbidden interval exists. At a limit point of a nonempty component take the corresponding one-sided inequality by continuity. An active interval may split and return. Equal signs are necessary only along connected active histories with continuous data, or by a stated mission rule. Across already diverged branches use a separate side unless equality is warranted. Enforce a required shared sign by using the same variable or by both implications. A nonzero interval of common positive cap forces consistency through the shared path itself. A three-dimensional contact state, discontinuous reassociation or a multi-interval forbidden cross section requires decomposition and a new connectivity argument.

Each bank, gate, endpoint and conditional contact gives elementary bounds $\ell_\alpha(x)\le b(x)$ or $b(x)\le h_\beta(x)$ guarded by one literal or by the constant true. At a common point retain the intersection of all applicable futures. Fixed signs give the maximum active lower and minimum active upper. The precise comparison used by the planner is
$$
\ell_\alpha(x)-h_\beta(y)>V d_{\mathcal T}(x,y)
\quad\Longrightarrow\quad
\neg g_\alpha\lor\neg g_\beta .
$$
The solver uses this implication for the **scalar rate problem**. A regularized lateral witness still has to pass the remaining constraints.

## 6. Reference, passage, switch and refuge contracts

For each edge use piecewise polynomial $s,F,Y,b$ or a verified equivalent. Match the initial position and velocity, any acceleration continuity required by the actuator envelope and all common-prefix jets. Enforce $\dot s=v$, a declared station domain, $|\dot b|\le V$, $|\ddot b|\le A_b$, all speed and acceleration limits, shape limits and, when the strip lemma is invoked, $0\le\dot p_{i,E}\le U$ **for each label**. For transit above $u_{\min}>0$ check
$$
\|\dot p_i\|\le u_{\max},\quad \|\ddot p_i\|\le a_{\max},\quad
|\det(\dot p_i,\ddot p_i)|\le \omega_\chi\|\dot p_i\|^2 .
$$
The last inequality is the exact course-rate constraint, since $\chi_i=\operatorname{atan2}(\dot p_{i,N},\dot p_{i,E})$. Isolate roots of $\|\dot p_i\|^2-u_{\min}^2$ and check both one-sided joins. At lower speeds use the registered brake, idle and hold dynamics with yaw, sway, coast and drift checks. No division by zero or substitution of course for bow yaw is valid. An acceleration jump is admissible only if the chosen piecewise $C^1$ contract permits it. For $C^2$ or jerk-limited operation construct and verify new continuations.

**Pass.** For a preannounced portal and a monotone crossing define $\tau_i^{\rm in}$ and $\tau_i^{\rm out}$ by the first inward and completed outward crossing of the eroded planes. Enforce $\tau=\min_i\tau_i^{\rm in}$, $t_{\rm tail}=\max_i\tau_i^{\rm out}$ and the required common time window. A centre crossing is a physical hull exit only under the corresponding footprint erosion. Require safe occupation throughout, downstream coverage for every later contact, recovery to the specified labelled slots, and simultaneous dwell $T_{\rm rec}$ ending by $T_d$. A reversal needs a fresh portal occupancy test. In the strip fixture staging and deployment are deliberately free, and the tested predicate ends with the tail.

**Switch.** The side word is time ordered by actual overlap components. Same-side passage, a change between arrivals and a serial passage are competing constraints of the same problem. The transition interval must carry the complete formation with its actual incoming jets through a continuously verified path. If a later contact closes the path, immediately re-check the remaining crossing and every permitted refuge from the currently reachable state. An earlier opportunity is unavailable once its latest physical commitment time has passed.

**Defer.** A separate feasible outcome needs a branch-compatible departure, a finite brake and arrival at a protected set $\mathcal R(t)$ by $t_{\rm hold}$, and membership there for all $t\in[t_{\rm hold},T_e]$. Include possible drift, latency, delayed contacts and loss of a subsequent report. Require $T_e\ge T_{\rm req}$, with $T_{\rm req}$ the last possible exposure in the declared mission or a specified handoff horizon. If later exposure is outside the model, identify the exact expiry and renewal deadline. A decision that promises both pass and a backup must verify both from their common prefix through each branch's terminal contract. Separate the logical refuge from an emergency stop request. The latter conveys no occupancy guarantee.

**Recover.** At every tick of one common dwell compare each labelled position and velocity with the declared nominal target. Include bow, edge, rank and signed-area obligations when present. Report $\|\widehat F-F_{\rm target}\|_2$, maximum and RMS row norms of $(I-BB^\dagger)P^{\rm act}$, separate command residual $Z$, individual errors relative to the reference, every peer clearance, the last plane crossing and exposure. Columns are recovered by rank-revealing least squares. A fitted map or centre progress alone cannot declare recovery.

## 7. Joint decision and evidence levels

For a chosen evidence level $\lambda$ and outcome $a\in\{\mathrm{pass},\mathrm{defer}\}$ let $\mathscr A_\lambda$ include exactly the allowed templates, information, disturbance sets, continuity, geometry, horizons, controls and time convention. Let $\mathcal P_{\lambda,a}$ be the corresponding continuous predicate. For a fixed first-entry ticket use
$$
\mathcal F_{\lambda,\mathrm{pass}}
=\{\tau\mid\exists\,\Pi\in\mathscr A_\lambda\ \forall\omega\in\mathcal W:
\mathcal P_{\lambda,\mathrm{pass}}(\Pi,\omega)\ \land\ \min_i\tau_i^{\rm in}(\Pi,\omega)=\tau\}.
$$
If branch-specific entry is allowed, optimize an explicit vector $(\tau^\omega)$ with nonanticipativity and project only after solving. Define $\mathcal F_{\lambda,\mathrm{defer}}$ separately using the refuge commitment time. Allowing unconditional refusal as a pass would make the window meaningless. The weaker statement $\forall\omega\ \exists\Pi_\omega$ is a clairvoyant comparison. It cannot authorize a causal policy.

The joint variables are the outcome and release time, edge schedules $(s,v,F,Y,b)$, side word, active refuge cell, hold time and expiry. Derive $c,\theta,q$ as above or optimize their nonsingular chart coordinates. Within the declared finite search domain order feasible candidates lexicographically by

1. guaranteed completion of the requested crossing, then independently protected deferral if crossing is unavailable,
2. earliest worst-case completed recovery for passage, or longest verified coverage to the required horizon for deferral,
3. largest worst-case signed spatial reserve, then smallest integrated squared acceleration $\sum_i\int\|\ddot p_i\|^2\,dt$ over the worst branch, with deterministic label/time tie breaks.

No penalty can buy a hard constraint violation. A timeout with no verified candidate yields **unresolved** and a stop request or a still-valid separately verified continuation. If the operational supervisor requires stop on timeout, that rule prevails. The solver does not claim globally optimal timing on termination.

For one contract maintain $\mathcal I_{\lambda,a}\subseteq\mathcal F_{\lambda,a}\subseteq\mathcal O_{\lambda,a}$. Insert a singleton only after verifying it. Insert an interval only with a uniform witness or a proved sensitivity enclosure. Remove a cell or ticket only by a necessary contradiction covering all alternative schedules and sides in it. Keep disconnected windows and isolated feasible endpoints. Report unresolved coverage and the reason separately. A finite union needs a finite event description or a stated approximation.

| Evidence | Required check | Main limitation |
|---|---|---|
| Scalar reachability | Exact pair inequalities for a fixed non-lateral schedule and observation tree | Omits accelerations, steering and most execution constraints |
| Continuous reference | Smooth feasible histories, all labels, footprints, supports, derivatives, terminal predicates | A prescribed path may be untrackable |
| Conditional finite protection | Continuous reference and proved tracking, timing, environment and forecast envelopes valid through $T_e$ | The implication is only as strong as its premises |
| Closed-loop execution | Actual issued action, first swept collision, exposure, survival, progress and dwell on each run | A finite sample cannot supply a universal error bound |

A more conservative sufficient disk model, slower tracker or narrower shape library cannot exclude a larger physical class by its failure. A genuine outer bound must include every admissible policy of the target class. This applies equally to the prescribed positive margins and the latest effective report.

