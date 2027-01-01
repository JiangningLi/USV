# Causal Fleet Passage | Proofs, scope and counterexamples

Use the [common notation](mathematical_formulation.md). The main result is T2–T3, an exact latest usable information test for a specified scalar fleet reduction. T1 extends **negative** decisions to families. T4 supplies a sharp, orientation-independent test of representation. T5 is a conditional finite-horizon implication. T6 accounts for costs outside the Boolean solver.

[Lean source](Proofs.lean) formalizes the mathematical kernels named below. [Verification](verify_theory.py) separately exercises solver implementations and numerical fixtures. A kernel check of real inequalities does not certify a floating-point optimizer, an estimator, actuator coefficients or a field trial. No recursive feasibility, global safety, global search optimality or priority claim is made.

## T1. A sound exclusion for a whole schedule cell

Let $C$ contain schedules $\zeta$ including free station and release histories, orientation, shape, non-affine residual, contact hypotheses and any other variables being bounded. For a fixed pair of guard literals consider two common applicable points $x,y$ of the trial histories. They may depend on $\zeta$ if their applicability and the distance bound below are uniform. Every candidate satisfying these guards must obey

$$
\ell_\zeta(x)\le b_\zeta(x),\quad b_\zeta(y)\le h_\zeta(y),\quad
b_\zeta(x)-b_\zeta(y)\le V_\zeta d_\zeta(x,y).
$$

Suppose outward bounds give $\ell_\zeta(x)\ge\underline\ell$, $h_\zeta(y)\le\overline h$, $0\le V_\zeta\le\overline V$, $0\le d_\zeta(x,y)\le\overline d$ **for every member of the cell**. Then
$$
\Delta_C=\underline\ell-\overline h-\overline V\,\overline d>0
$$
forbids that guard conjunction throughout $C$. The cell is excluded if its necessary side clauses are inconsistent. An unconditional contradiction suffices. To exclude a ticket, cover every schedule cell for that ticket, including endpoint, mode, shape and route alternatives.

**Proof.** A feasible member would give $\underline\ell-\overline h\le b_\zeta(x)-b_\zeta(y)\le V_\zeta d_\zeta(x,y)\le\overline V\,\overline d$, contradictory. The conclusion for several guarded cuts follows because every feasible path induces an assignment satisfying all those necessary clauses. Union over a covering partition proves the ticket statement. An interval containing zero proves no strict violation. If the active component changes topology, a cap might disappear, a bank segment might end or a branch time might move past an event, subdivide, use a weaker uniform inequality or leave the cell unresolved. A trajectory failure at one sampled parameter value is insufficient. This proof permits a fixed necessary time test without interpolating other times. See `cell_exclusion`.

### A concrete free-angle cell and its surviving counterexample

Use the post-hoc [short-throat geometry](../../oe_v65/review/orientation.md) in SI units. The centre progresses from 4 to 72. Fix the north side, $U_c=.575$, $e=.561$, $J=1.477$, westbound centre $72+1.25\sqrt3-.575t$ and half-width $\min(4.70,3.75+0.5(|x-38|-.55)_+)$. At $t=61$ the $+30^\circ$ equilateral offsets for hulls 1 and 2 are $(-5\sqrt3/8,5/8)$ and $(0,-5/4)$. The station is $s_0=39.075$. Write
$$
\varepsilon=1.25\left(\frac{22\,\alpha}{7\cdot180}+\varepsilon_A\right)+\varepsilon_Z
$$
where the angular radius $\alpha$ is in degrees, $\|A-I\|_2\le\varepsilon_A$, $\|\delta_i\|\le\varepsilon_Z$ and $|s-s_0|\le\varepsilon_s$ at this instant. The rotation bound follows from $\|R(\theta)-R(\theta_0)\|_2\le|\theta-\theta_0|$ in radians. If
$$
|s_0-5\sqrt3/8-38|+\varepsilon+\varepsilon_s\le.55,\quad
g=|s_0-(72+1.25\sqrt3-.575\cdot61)|+\varepsilon+\varepsilon_s<J,
$$
the upper bank for hull 1 gives $b\le3.75-e-5/8+\varepsilon$. The north requirement of hull 2 gives $b\ge\sqrt{J^2-g^2}+5/4-\varepsilon$. Both apply at the same time. The exact-rational lower estimate uses integer square-root bracketing to $10^{-12}$ and $\pi<22/7$. Zero radii give a deficit above $0.16292$ m. With all three nonangular radii $.005$ in their respective units, the one-sided cell $[30^\circ,33.1396484375^\circ]$ has deficit at least $7.37\times10^{-5}$ m. This includes entirely different histories satisfying these instantaneous boxes. This endpoint records the certified subdivision. The sharp frontier is unknown.

The complementary range stays open to construction. At $+40^\circ$ the generating formula in [fleet_geometry.py](fleet_geometry.py) rotates over 0–18 and 94–112 s, rises to a 2.735 m lateral plateau, recovers and stops. For the archived and independently regenerated cubic Hermite records, convert each jet to exact integer-scaled Bézier points
$$
C_0=p_0,\quad C_1=p_0+h\dot p_0/3,\quad C_2=p_1-h\dot p_1/3,\quad C_3=p_1,\quad h=.1.
$$
For each bank segment $[a,b]$ choose a separating normal $n$. Testing $\min_j n^\top C_j-\max(n^\top a,n^\top b)>d\|n\|$ by sign and integer squaring suffices by convexity. Initial inclusion and positive separation from every edge imply continuous inclusion. Subtract synchronous controls for relative curves, including the moving centre with a $10^{-12}$ m origin allowance. Bound velocity by its three controls and acceleration by its two. Bilinearity bounds the numerator of course rate from all velocity–acceleration pairs and the denominator from all velocity–velocity pairs. Check the determinant of both relative edge curves the same way. Straight braking and zero hold use their own tests.

For **each** 1,333-piece sequence the integer verifier proves bank excess $>.0207$ m, traffic excess $>.0169$ m, peer distance $>2.165$ m, speed $<.665$ m/s, acceleration $<.137$ m/s² and course-rate magnitude during transit $<.229$ rad/s. The centroid cruise tolerance is $10^{-12}$ m/s. The generating cruise time is $68/.575=118.260869565\ldots$ s with zero additional unbraked time. The rounded brake-and-hold mission ends at 133.3 s. The positive case refutes compulsory slowdown under the free-angle contract. It also changes the lateral schedule. It cannot identify the causal effect of angle alone.

## T2. Exact scalar reachability and side selection on a metric tree

**Hypotheses.** The tree is a finite union of finite-length edges, including their interiors. Usable signal times and possible histories are exogenous. The fixed non-lateral histories are identical while indistinguishable. Each edge has only the scalar requirement $|\dot b|\le V$ almost everywhere, with absolute continuity and shared endpoint values. Bounds include initial, intermediate and terminal requirements. They are bounded and use closed inequalities. A common finite artificial floor and ceiling may be inserted if needed without cutting the feasible set, for example from the fixed root and the speed cap. Connected active overlaps are finite and carry at most one binary sign each. Individual inequalities are unconditional or enabled by a single literal. Extra clauses are at most binary.

**Fixed signs.** A feasible scalar policy exists exactly when
$$
L_b(x)-H_b(y)\le Vd_{\mathcal T}(x,y)\quad\text{for all ordered points }x,y.
\tag{1}
$$
One such policy is $b(y)=\sup_x[L_b(x)-Vd_{\mathcal T}(x,y)]$.

**Proof.** The unique arc from $x$ to $y$ goes through the last shared ancestor. Integrating the rate limit along both pieces gives $|b(x)-b(y)|\le Vd_{\mathcal T}(x,y)$ and hence (1). Conversely the supremum is finite by the bounds or by one active upper bound and the triangle inequality. Choosing $x=y$ enforces the lower bound. Every term is bounded above by $H_b(y)$. The triangle inequality implies each cone is $V$-Lipschitz in $y$. Taking a supremum preserves this inequality in both directions. On each edge this gives absolute continuity and the derivative bound almost everywhere. Each shared point has one value. All possible futures are inputs to the construction, but the realized future is unnecessary. This is an existence statement for an observation-indexed path with rate-only dynamics. See `interval_selection` and `guarded_selection`.

**Side reduction.** On a connected open overlap with a positive continuous cap, a continuous avoiding path has a nonzero signed transverse displacement. By the intermediate value property its sign is constant. Continuity carries the chosen closed inequality to its limiting endpoints. At an isolated zero cap there is no forced sign. Decomposing a reappearing overlap by component is therefore necessary. In particular, no contact-wide sign is presumed.

For lower atom $\alpha$ and upper atom $\beta$, a violation of (1) at **any** active time pair gives the clause $\neg g_\alpha\lor\neg g_\beta$. Two true constants give immediate contradiction. One gives a unit clause. Complementary guards give a tautology. Conversely, a satisfying assignment has no active violating pair. Taking suprema of all active lower bounds and infima of upper bounds at each point gives (1) and a witness by the preceding construction. This includes common points carrying different requirements from two futures.

Encode the clause as $g_\alpha\to\neg g_\beta$ and $g_\beta\to\neg g_\alpha$. A literal and its complement in the same strongly connected component would imply both truth values from either one. Otherwise topologically number the condensed graph, increasing along edges. Select a literal iff its rank is greater than its complement's rank. Exactly one is chosen. If both forbidden literals were true, the two implication inequalities on ranks would contradict the two strict complement inequalities. This proves the reduction in both directions. See `scc_conflict` and `clause_by_rank`. The constructive finite-node version has an independent difference-constraint graph and edge LP oracle. All-pairs continuous bounds still require a valid extremum calculation. A Boolean solver cannot turn an unresolved continuous test into a positive certificate.

The finite scalar selection has direct mathematical precedent in [Shvartsman, Proposition 2.13](https://arxiv.org/pdf/2503.19094#page=25). Temporal conflict extraction also predates this work. We use that principle to give continuous fleet decisions a checkable hull-resolved reason.

## T3. Latest effective report with continuous supports and side choice

Take two histories on $[0,T]$. Fix all non-lateral actions through any trial split, all bounds, active domains and the sign vocabulary independently of $r$. For varying $r$, any necessary identity of signs must be represented correctly by feasible paths on shared overlaps or by fixed equalities. A trial-dependent mode restriction or fixed-prefix length constraint must be intersected separately. A history-dependent narrowing of uncertainty requires recomputation. Assume $V>0$.

For an ordered cross-world pair at $t,u$ set $D_{\alpha\beta}(t,u)=\ell_\alpha(t)-h_\beta(u)$. Its distance is
$$
d_r(t,u)=\max\{|t-u|,t+u-2r\}
=|t-u|+2(\min(t,u)-r)_+.
$$
For fixed sides assume all same-world constraints are feasible. For every active cross-world pair in **both orders** with $D_{\alpha\beta}>V|t-u|$ form the cap
$$
c_{\alpha\beta}(t,u)=\frac{t+u-D_{\alpha\beta}(t,u)/V}{2}.
$$
The latest feasible effective split is
$$
r_*=\inf\Big(\{T\}\cup
\{c_{\alpha\beta}(t,u)\mid D_{\alpha\beta}>V|t-u|,\ g_\alpha,g_\beta\ \text{active}\}\Big).
\tag{2}
$$
A negative result means no feasible split even at zero. A nonnegative result gives the entire closed interval $[0,r_*]$, before any other independent prefix limit. An empty set of limiting pairs gives $T$. In the zero-rate case solve one constant-value intersection instead.

**Proof.** If $D_{\alpha\beta}\le V|t-u|$, the pair holds for all $r$. Otherwise $D_{\alpha\beta}\le Vd_r$ is equivalent to $D_{\alpha\beta}\le V(t+u-2r)$, or $r\le c_{\alpha\beta}$. Intersect the inequalities and apply T2. Every cap is a weak upper bound, so equality at the infimum is allowed even when no limiting strict pair attains it. See `split_pair`, `latest_report` and the fixed-delay conversion in `report_with_delay`. The root and any prescribed release state must be atoms in the test.

**Optimizing over assignments.** Give each forbidden guard pair the infimum of its cap over the strictly limiting domain. A same-world violation has weight $-\infty$. Pairs with no violation domain are omitted. At trial $r$, activate exactly clauses with weight **strictly less** than $r$. By T2 their satisfiability is equivalent to scalar feasibility. The clauses can only accumulate as $r$ increases. Consequently one can binary-search the sorted distinct critical weights in $[0,T]$ together with 0 and $T$. Infeasibility at zero means no solution. Otherwise the largest feasible candidate and its rank assignment are optimal. Equivalently maximize (2) over the finite satisfying assignments. There is no enumeration cost for this scalar bottleneck under the stated guard assumptions. For individual continuous-time atoms the Lean theorem `two_world_weight` gives the exact threshold with finite sentinels outside the active horizon. The theorem `policy_reduction` combines guarded selection and those threshold tests into the equivalence between existence of one assignment and policy and satisfaction of all its active clauses. See `monotone_split` and `joint_deadline`.

**Exact weights on piecewise-affine bounds.** On a closed rectangle of active times, $D$ is affine. Clip by both $D\pm V(t-u)\ge0$. If empty, or either affine margin has maximum zero, no strictly limiting pair exists. Otherwise the mean of all clipped vertices has both margins positive, including when the rectangle degenerates to a point or segment. Mixing any clipped point with this strict point shows density of the strict region in the clipped polygon. Minimize the affine cap at a vertex. When the limiting vertex is on the closure only, move a sufficiently small positive fraction toward the strict point to obtain an actual violating pair for $r>c$. Store the vertex separately from that strict witness. These operations use rational arithmetic in [causal.py](causal.py). See `strict_mix` and `moved_cap`. For curved caps isolate extrema analytically or use enclosing intervals with adaptive subdivision. If an interval straddles the decision, keep it unresolved. An inward approximation cannot justify rejection.

**Falsifiers.** With $b(0)=0$, $V=1$ and opposite demands $b_A(2)\ge1$, $b_B(2)\le-1$, (2) gives $r_*=1$. Wait at zero to the split and then use slopes $\pm1$. At 1.5 s the deficit is 1 m despite two independently feasible paths. A stronger example requires world A to stay on one side of $(-1,1)$ throughout $[1,3]$ and world B to lie in $[0,.25]$ at 2 s. North gives $D=.75$ and a limiting time approaching $1.25$ from above. South gives $D=1$ and a limit of 1 s. Both endpoint-only comparisons at 1 and 3 allow any split. The latest joint split is 1.25 s. At equality, move north at unit rate to 1 m by 1 s, stay there through 1.25 s and, in B, return at unit rate to .25 m. The full event LP with a split variable agrees.

**A fleet consequence.** If every label must have $y_i\ge1$ in A or $y_i\le-1$ in B at 12 s, the centroid must satisfy both conditional inequalities whatever the deformation. With $V=.32$ the outer deadline is $12-1/.32=8.875$ s for either fleet size. A required split at 9.1 s has deficit $.144$ m. This excludes the declared crossing, even with arbitrary geometry satisfying the centroid rate. It does not exclude a protected upstream wait. The scalar test at 8.8 s passes, but the tested 1.12 m rest-to-rest quintic fails its rate limit. The proper answer is unresolved for smooth passage. The prototype changes to an upstream brake when the 9.1 s guarantee rules out the crossing. An unbounded missing report must also be considered if permitted.


## T4. Exact affine-V and unrestricted strip windows

**Representation.** For $\operatorname{rank}B=3$, orthogonal projection gives $P=BB^\dagger P+(I-BB^\dagger)P$. The first term is the unique fitted affine motion and the second is in $\ker B^\top$ column by column. Their intersection is zero. Thus a noncollinear triple interpolates any three targets, including degenerate ones when permitted. For $N=5$ exactly $2(5-3)=4$ independent scalar directions remain beyond a common affine map. This is a representation result. Orientation, area, conditioning, speed, transition and assignment restrictions may shrink either class. Distinctions already arise at four labels. The sharp odd-family calculation below identifies the first difference in the specified V sequence.

**Strip contract.** There are $N=2k+1$, $k\ge1$, equally spaced steps on each arm of one V with nonparallel generating vectors. Every centre travels from $x=0$ to $x=L$ with $0\le\dot x_i\le U$ individually, $U>0$. Each occupies the strip continuously from its entry to exit in one common opening $[0,G]$. There is no side entry, reassignment benefit, split opening or free downstream shortcut. Staging outside is unrestricted. Every occupied centre satisfies $|y_i|\le w/2$ and every pair has distance at least $D>0$. Let $0<w\le\sqrt3D/2$ and $L\ge2\sqrt{k^2D^2-w^2}$. Define
$$
S_{\rm aff}=2\sqrt{k^2D^2-w^2},\qquad
S_{\rm free}=2k\sqrt{D^2-w^2}.
$$
The minimum first-entry to last-exit durations are exactly
$$
h_{\rm aff}=(L+S_{\rm aff})/U,\qquad
h_{\rm free}=(L+S_{\rm free})/U .
\tag{3}
$$
For either class the entry set is $[0,G-h]$ if $h\le G$ and empty otherwise.

**Proof of necessity.** Let the first and last entry be $t_f,t_l$ and final exit be $t_e$. Put $h=t_e-t_f$. If $Uh\ge2L$ both bounds follow from $S_{\rm free}\le S_{\rm aff}\le L$. Otherwise $L\le U(t_e-t_l)$, hence $U(t_l-t_f)\le Uh-L<L$. No hull can have exited at $t_l$. All are inside simultaneously and their span is at most $Uh-L$. In station order any two adjacent centres differ axially by at least $\sqrt{D^2-w^2}$. Sum the $2k$ gaps to obtain $S_{\rm free}$. For a common affine image, take the vertex and the two first steps. The vertex and tips equal a dilation of this triple by $k$ about the vertex. Every extreme pair is therefore separated by at least $kD$, including under rank-one maps. Sorting these three gives two gaps of at least $\sqrt{k^2D^2-w^2}$. This yields $S_{\rm aff}$. No assumed label order, angle or time invariance was used. See `axial`, `pack`, `dilate`, `last_entry` and `duration`.

**Proof of attainability.** Translate all centres at $U$. For free slots, place successive centres at axial step $\sqrt{D^2-w^2}$ with alternating ordinates $\pm w/2$. For affine slots use $j=-k,\ldots,k$ and
$$
x_j=j\sqrt{D^2-(w/k)^2},\qquad y_j=-w/2+|j|w/k .
$$
The two arm vectors define an affine image of the original nonparallel arms. In each construction neighbors have distance $D$. Every other pair has axial separation at least $D$, because each step is at least $D/2$. The spans equal the lower bounds. Translate the leading point to the entrance at any allowable ticket to obtain the entire interval. Conversely the duration bound forbids any later ticket. See `attain`, `affine_step` and `opening_window`. An interval with a negative upper endpoint is empty. Multiple disjoint openings yield a union including possible singletons only when the whole fleet must use one opening and the needed staging is available in each.

**Separation and tolerance.** $S_{\rm aff}^2-S_{\rm free}^2=4(k^2-1)w^2$. Thus equality holds for $k=1$ and strict separation for $k>1$. At $k=2$, $D=U=1$, $w=.6$, $L=4$, the minima are $7.8157568057$ and $7.2$ s. A 7.1 s opening excludes both classes. At 7.4 s only free slots have an interval $[0,.2]$. At 8 s the intervals are $[0,.1842431943\ldots]$ and $[0,.8]$. The strict-interior free control $x_i(t)=t-.06-.82i$, $y_i=.29(-1)^i$ crosses from .06 to 7.34 s, with minimum distance $\sqrt{.82^2+.58^2}=1.004390\ldots$ m. A preformed staggered baseline therefore succeeds. No deployment from the initial V or recovery during 7.4 s follows.

**Additional still-water execution control.** For the strict stagger only, initialize five identical forward-facing states at $u_g=1$ m/s, $v_g=\varrho=\tau_\varrho=0$, $\tau_u=11$ N. Apply straight trim at both screws with no external loads or current. Each screw's count rounds to 104, so $F=2(104-25)26/375=10.954666\ldots$ N. The exact first-order lag stays between $F$ and 11. The passive sway and yaw equations vanish identically on this straight subspace. At $.997$ m/s the surge drag is less than $F$, and at $1$ m/s it is 11. The locally Lipschitz scalar surge equation thus points inward or tangent on both faces of $[.997,1]$. Equivalently, above the upper face the excess has nonpositive derivative and below the lower face the shortfall has nonpositive derivative. Starting inside, neither positive part can grow. Every hull translates equally, so all pair distances and transverse coordinates remain constant. Even the rear hull reaches at least $.997(7.4)-.06-4(.82)>4$ m at expiry. See `trim_barriers` and `trim_progress`. The independent RK4 execution detects the last exit by 7.36 s. This adds a nominal propulsion check to the eroded centre contract. It assumes preformed trim and does not cover disturbed recovery.

Suppose at last entry in the 7.4 s case each actual label is within Euclidean distance $\delta$ of some affine V. Among the three actual extremes two have axial separation at most $3.4/2=1.7$ m. Their distance is at most $\sqrt{1.7^2+.6^2}$. Corresponding affine first-step points are at least $D-2\delta$ apart. Dilation and transfer back give actual extreme separation at least $2(D-2\delta)-2\delta$. Therefore
$$
\delta\ge \frac{2-\sqrt{1.7^2+.6^2}}6=0.0328707270447\ldots\ \mathrm m .
$$
In particular a cap below 32.87 mm, even at that single instant, is insufficient. Larger residuals are not guaranteed to suffice. This uses a uniform row bound. A mean or percentile cannot substitute. See `equal_at_three`, `strict_separation` and `tolerance`.

**Failure of fit-only recovery.** For $j=0,\ldots,4$ take $a_j=2\pi j/5$ and nominal rows $1.25(\cos a_j,\sin a_j)$. Add $.30(\cos2a_j,\sin2a_j)$ to every row. The sums of fifth roots of unity at frequencies 1, 2 and 3 vanish. Product-to-sum gives zero projection on the constant and both first harmonics. Thus the fitted affine map is exactly identity and every residual length is .30 m. For labels 2 and 3 the two contributions to the transverse gap oppose, giving $2[1.25\sin(\pi/5)-.30\sin(2\pi/5)]=.89882922095\ldots$ m. Checking all ten pairs rejects recovery under the 1.05 m floor.

## T5. Continuous protection through an explicit expiry

**Claim.** For each admissible branch suppose the initial state and previously committed input history are in the checked sets. Assume forecasts contain the actual contacts throughout $[t_0,T_e]$, including age error and the absence of any unmodelled contact. Suppose a verified closed-loop tracking bound $\|p_i^{\rm act}(t)-p_i(t)\|\le E_i(t)$ covers every interval, including delays, braking, low speed, drift and holding, and the actual history follows the certified nonanticipative action tree. If the support inequalities in the formulation hold continuously, the actual hulls retain the stated clearances through $T_e$. For a protected wait the same statement holds for the moving refuge set from arrival through $T_e$. For physical completion add robust gate crossings and dwell, including timing and velocity error bounds. These hypotheses are sufficient and are stronger than a successful sampled replay.

**Proof.** Distance to any closed forbidden set is 1-Lipschitz. Subtract $E_i$ from a bank bound, $E_i+E_j$ from a peer distance and $E_i+\rho_m$ from a predicted centre distance, or subtract just $E_i$ from the distance to a containing contact set. Each remaining inequality covers radii and the required physical margin. A strictly positive residual above summed radii excludes touch. Robust portal and dwell inequalities transfer in the same way provided their error terms are included. On a hold, apply the argument also to the complement of $\mathcal R(t)$. Concatenate the initial committed interval, transitions, brake and all hold intervals with coincident endpoints. The realized history belongs to one of the checked branches at every instant and shares all prior controls. Thus protection holds until expiry. It says nothing at a later time, about a new unmodelled arrival or about a stop for which a valid hold was never established. See `row_transfer`, `buffer`, `clearance`, `contiguous` and `lease`.

**From segment to continuous time.** For $p$ with absolutely continuous velocity and $\|\ddot p\|\le A$ almost everywhere on an interval of duration $h$, subtract the chord $\bar p$ between endpoints. At $t\in[0,h]$ the error is the negative integral of acceleration against the nonnegative Dirichlet kernel
$$
G(t,z)=\begin{cases}
z(h-t)/h&0\le z\le t,\\
t(h-z)/h&t<z\le h .
\end{cases}
$$
Integrating each linear piece gives $\|p(t)-\bar p(t)\|\le A t(h-t)/2\le Ah^2/8$. The final bound follows from $(h-2t)^2\ge0$ and is attained by a constant-acceleration parabola. For relative motion use a relative acceleration bound, or the sum of the separate bounds. Include endpoint integration and timestamp errors. For a relative chord $d_0+\lambda(d_1-d_0)$ minimize the squared norm at the clipped projection of $-d_0$ on $d_1-d_0$, or use $d_0$ for zero change. Use segment-to-segment distance for arbitrary walls. A physical tick test on simulated chords alone certifies its discrete monitor. Continuous protection of a real craft needs the additional remainder and tracking hypotheses. See `chord_remainder`.

**Updates.** At a new cutoff a sufficient reuse condition is time-aligned inclusion of all remaining admissible histories in the old certificate, the actual state and two input samples in its continuation set, the same committed policy, chart and authority assumptions, and an unexpired interval. Then the old universal statement also holds on the subset. If updated forecasts are coupled over time, pointwise marginal containment alone need not imply history containment. For time-local distance constraints with unchanged policy, pointwise inclusion suffices for those distances alone. For non-nested histories reverify from the current state or record loss of coverage. A watchdog stop never extends the old proof. See `reuse`.

### Two reference constructions used in T8

**Known fixed fold.** With longitudinal closing rate $\lambda=U_c+u_o>0$, each circular cap is $f(z)=\sqrt{J^2-\lambda^2 z^2}$ around abeam time. For a lower and upper cap with centres in time separated by $2d$, the largest sum of cap heights minus $V$ times the separation of the evaluation times equals
$$
2\max_{|z|\le J/\lambda}\{f(z)-V|d-z|\}.
$$
Indeed reflect one time displacement, average the two and use concavity of $f$. The penalty depends only on their sum. Equal displacements attain the bound. For full untruncated caps the maximizer is $\min(d,JV/(\lambda\sqrt{\lambda^2+V^2}))$ by one-sided differentiation. Substitute the endpoints or restrict the domain if truncated. Add the two signed base heights to form the comparison. Bank cuts at abeam use the *largest* possible half-width, 4 m, for exclusion. In the constructed trajectory the *smallest* half-width, 3.4 m, suffices for inclusion. Do not reverse these choices.

For the declared T8 pair, the outer bank test forbids two wrong literals by .0892183 m. Independent enumeration of 64 abeam rate-and-bank cases leaves $(+,+,+,-,-,-)$, with the reverse for mirrored tracks. Common side is excluded only for this fixed fold and cruise. Cover every cap of one arrival by a constant plateau at $\pm.8037816955$ m. For signed distance $d_b$ in time $h$ with zero endpoint lateral speed, a symmetric acceleration/coast/deceleration path at magnitude $A_b$ has ramp duration $\lambda_b=(h-\sqrt{h^2-4|d_b|/A_b})/2$ because $|d_b|=A_b\lambda_b(h-\lambda_b)$. Verify the discriminant and $A_b\lambda_b\le V$. At $A_b=.18$ the critical switch peaks at $.303321$ m/s. Its course-rate bound is $.18/.575<\pi/4-.43$. This piecewise quadratic path is $C^1$ with bounded acceleration almost everywhere.

Rate sufficiency does not transfer to acceleration. For a lower value at time $u<t$ and candidate $\dot b(t)=p$, the backward speed envelope gives
$$
b(t)\ge b(u)+\mathcal B(t-u,p),\qquad
\mathcal B(h,p)=-Vh+\frac{(V+p)^2-[(V+p-A_b h)_+]^2}{2A_b}.
$$
This integrates $\max(-V,p-A_b(t-z))$ over the preceding interval. A later lower bound at $w>t$ gives $b(t)\ge b(w)+\mathcal B(w-t,-p)$ by time reversal. The first increases in $p$ and the second decreases. At any test rate $p_0$, the smaller of their two right sides evaluated at $p_0$ is a lower bound for every possible $p$. Against an active upper cap this rejects the two rate-feasible $-30^\circ,+30^\circ$ G1 options on seed 116535015 by 27.7983 and 5.2362 mm respectively. The independently evaluated values are numerical regressions of the [archived inequalities](../../oe_v65/paper/sequence.tex).

**Delayed-braking refuge.** Given consistent position fixes $p_j$ at increasing acquisition times $\sigma_j$ along one coordinate, errors $\epsilon_p$ and constant pre-cutoff velocity, every pair bounds velocity by $(p_l-p_j\pm2\epsilon_p)/(\sigma_l-\sigma_j)$ for $l>j$. Intersect with all measured velocity intervals to obtain $[u^-,u^+]$. For $t\ge\max_j\sigma_j$ the true base location lies between
$$
\max_j(p_j-\epsilon_p-u^-\sigma_j)+u^-t,\qquad
\min_j(p_j+\epsilon_p-u^+\sigma_j)+u^+t.
$$
This follows by propagating every fix with nonnegative elapsed time. Extend the eastern face by the stipulated maximum delay displacement. No brake onset enters the planner.

At 18 s the constructed continuation finishes an already committed deployment by 20 s with $|\xi_i|\le2.5$, $|\eta_i|\le1.25$. Its earlier peer and dynamic conditions remain assumptions of the incoming segment. The fixture separately verifies contact separation in 18–20 s. Start the folded brake at station 15.5. For $h=t-20\in[0,20]$ take $s=15.5+.575h(1-h/40)$ and $b=b_f S(h/20)$, $S(z)=10z^3-15z^4+6z^5$. At 40 s hold at 21.25. Every moving contact's western face at 40 s remains east of the foremost stopping hull by more than the required distance. All earlier braking times have larger axial reserve. The bank cap on $|b_f|$ is $4-.561-.456=2.983$ m. The derivative bounds are $|S'|\le15/8$, $|S''|\le10/\sqrt3$. With $z=h/20<1$, $\dot b/\dot s=(1.5 b_f/.575)z^2(1-z)$. On $[0,.75]$ its time derivative is bounded by $(1.5|b_f|/.575)/60$ rad/s for course. From $.75$ to 1 both component magnitudes decrease and speed is below $.30$ m/s. The low-speed model is required there.

For the stationary phase use side $\sigma\in\{-1,1\}$. Write the largest signed contact ordinate as $\beta+a t$, $a\ge0$, and its eastern face as $x_0-u t$, $u>0$. Let $t_i=(x_0-21.25-\xi_i)/u\ge40$. A sufficient signed offset for all subsequent times is
$$
\sigma b_f\ \ge\ \beta+a t_i-\sigma\eta_i+J_0\sqrt{1+(a/u)^2},\quad
J_0=.381+.381+.48+.18=1.422 .
$$
Until $t_i$ the lateral term alone suffices. At $t_i+h$ the westward gap $x$ is at least $u h$ and the signed lateral gap $y$ is at least $J_0\sqrt{1+(a/u)^2}-a h$. Thus $y+(a/u)x\ge J_0\sqrt{1+(a/u)^2}$, and Cauchy–Schwarz yields distance at least $J_0$. See `hold_support`. Take the maximum demand over every hull and track for each side. The midpoint to the bank cap balances the two signed reserves. Unsupported signs, empty room, invalid slopes or expired forecast require another construction or unresolved.

On the chosen delivered prefix this gives $b_f=+2.975978557$ m with signed reserves $.007021443$ m until 240 s. Direct piecewise-quadratic minimization to the entire rectangular support gives distance $1.4290214403$ m. These are different reserve definitions. The software fixture joins the brake at 20 s in exact trim. A newly widened or shifted forecast can destroy the hold. The old 111 matched survivors include only eight qualifying full static bounds. A second-contact ablation using only the first track selects $+1.974325$ m. Its waiting hull 2 collides with omitted contact 1 at 92.80 s on the nominal two-track waypoint replay. This negative control deliberately violates the complete-coverage premise. Survival is not coverage.

## T6. Computational cost

Count real arithmetic or comparisons first. Exact rational arithmetic adds operand bit complexity. Let $J_s$ be the number of polynomial pieces over **all** observation-tree edges, $P_b$ the number of elementary bound pieces after splitting at changes of activity, $K$ the number of independent sign variables and $C_s$ the number of schedule cells visited. Let $F_b$ bound the chart facets checked per hull per piece. For fixed polynomial degree and one pass per listed event:

| Work | Worst-case quantity for one fixed schedule |
|---|---|
| Pair and wall generation | $O(J_s[N(N-1)/2+NM+NF_b]+K)$ before root-isolation costs. Exactly $N(N-1)/2$ simultaneous peer pairs and $NM$ external pairs per interval. |
| Support pieces | $P_b=O(J_s(NF_b+NM+1)+K)$ with bounded events per pair and piece. If $K$ already counts fully split contact pieces and bank complexity is constant, $P_b=O(J_s N+K)$. |
| All lower–upper tests | $P_-P_+\le P_b^2/4$ ordered comparisons for lower count $P_-$ and upper count $P_+$. Multiply by cost of a continuous extremum or interval subdivision. |
| Finite tree | $O(n_T^2)$ time and memory for the explicit $n_T$-node distance table used in the prototype. Ancestor preprocessing can avoid the table. |
| Side feasibility | $O(K+E_c)$ time and memory for the implication graph, $E_c=O(P_b^2)$ worst case. One optimization of (2) with rational affine pieces costs $O((K+P_b^2)\log(2+P_b))$ time and $O(K+P_b^2)$ storage, excluding bit growth. |
| Smooth construction | With $n_q$ unknowns and constraints together, a dense primal-dual step costs $O(n_q^3)$ time and $O(n_q^2)$ memory. Charge actual iterations and every rejected witness. |
| Physical replay | $O(n_\Delta[N^2+NM+NF_b])$ per scenario at $n_\Delta$ physical ticks, plus solver and remainder costs. Direct multiple shooting adds about $10N$ variables per distinct state/input node and pair constraints of the above orders. |

With a fixed degree, fixed segment count, constant chart complexity and fixed two-world forecasts the arithmetic core is bounded by $O(N^2+NM+(N+K)^2)$ for a feasibility query when contacts are already split into $K$ pieces. Multiply the quadratic term by a logarithm for optimized report thresholds. No bound in only $N,M,K$ can cover unbounded branch count, arbitrary oscillatory histories, precision, cells or physical horizon. A depth-$d$ observation tree with $B_o$ outcomes per split can have $B_o^d$ leaves. Partitioning $d_c$ independent continuous coordinates into $b_c$ ranges can require $b_c^{d_c}$ cells. Smoothing beyond the rate test can require up to $2^K$ satisfying assignments in a brute-force search. The full cost sums the visited continuous, discrete, smoothing and physical work over cells and branches. A finite wall-clock budget truncates this search and records unresolved options. There is no polynomial-time or sub-50 ms guarantee for that full search. See `pair_count` and `conflict_count`.

## Verification boundary

The [kernel transcript inventory](verification_results.json) records 38 checked declarations, the exact file digest and every reported logical axiom. The [Lean source](Proofs.lean) proves the universal comparison, selection, sign inconsistency and ranking rules, split algebra and infimum, monotonicity, geometric inequalities, attainment steps, clearance composition, support, expiry, counting and energy identities. The written arguments also explain chart construction, continuity, interpolation and the link between those kernels. The code verifies those links on explicit cases. It is not a formal refinement proof of Python, rendering, numerical optimization, all controller dynamics or every runtime branch. An infeasible optimizer return, a sampled error percentile or an empirical zero-collision count cannot fill these gaps.

