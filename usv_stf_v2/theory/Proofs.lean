import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.LinearCombination

/-!
# Causal fleet passage — checked mathematical kernels
Lean 4.19.0, mathlib v4.19.0. The numerical solver and the plant are outside this file.
Distances may already be multiplied by the lateral rate. Bounds include all margins.
-/

namespace Fleet

/-- T1. The cell may contain an arbitrary set of schedules. Each alleged feasible
schedule must obey the two active bounds AND the shared-history reach inequality. -/
theorem cell_exclusion {Z : Type*} (C : Set Z) (L H a b v d : Z → ℝ)
    (lo hi rate diam : ℝ)
    (box : ∀ z ∈ C, lo ≤ L z ∧ H z ≤ hi ∧ 0 ≤ v z ∧ v z ≤ rate ∧ 0 ≤ d z ∧ d z ≤ diam)
    (gap : hi + rate * diam < lo) :
    ¬ ∃ z ∈ C, L z ≤ a z ∧ b z ≤ H z ∧ a z - b z ≤ v z * d z := by
  rintro ⟨z, hz, ha, hb, hr⟩
  obtain ⟨hl, hh, hv, hv', hd, hd'⟩ := box z hz
  have h := mul_le_mul hv' hd' hd (hv.trans hv')
  linarith

/-- T2. Exact selection on any nonempty index set, including a continuous
observation tree. A directed triangle inequality suffices. Applied symmetrically
it gives the absolute lateral speed bound. No discretization is assumed. -/
theorem interval_selection {X : Type*} [Nonempty X] (L H : X → ℝ) (d : X → X → ℝ)
    (diag : ∀ x, d x x = 0) (tri : ∀ x y z, d x z ≤ d x y + d y z) :
    (∃ b : X → ℝ, (∀ x, L x ≤ b x ∧ b x ≤ H x) ∧ (∀ x y, b x - b y ≤ d x y)) ↔
    (∀ x y, L x - H y ≤ d x y) := by
  constructor
  · rintro ⟨b, hb, hr⟩ x y
    linarith [(hb x).1, (hb y).2, hr x y]
  · intro h
    let f : X → X → ℝ := fun y x => L x - d x y
    let b : X → ℝ := fun y => ⨆ x, f y x
    have bd (y : X) : BddAbove (Set.range (f y)) := by
      refine ⟨H y, ?_⟩
      rintro v ⟨x, rfl⟩
      dsimp [f]
      linarith [h x y]
    have below (x y : X) : L x - d x y ≤ b y := le_ciSup (bd y) x
    refine ⟨b, ?_, ?_⟩
    · intro y
      constructor
      · simpa [diag y] using below y y
      · apply ciSup_le
        intro x
        dsimp [f]
        linarith [h x y]
    · intro y z
      apply sub_le_iff_le_add.mpr
      apply ciSup_le
      intro x
      dsimp [f]
      linarith [below x z, tri x y z]

/-- T2, guarded version. I,J can index individual continuous arc points. A,B
are activation predicates evaluated under the proposed assignment. Each predicate
is constant or a single literal in the 2-CNF specialization. -/
theorem guarded_selection {X I J : Type*} [Nonempty I]
    (l : I → ℝ) (h : J → ℝ) (p : I → X) (q : J → X)
    (A : I → Prop) (B : J → Prop) (d : X → X → ℝ)
    (diag : ∀ x, d x x = 0) (tri : ∀ x y z, d x z ≤ d x y + d y z)
    (lower : ∃ i, A i) (upper : ∃ j, B j) :
    (∃ b : X → ℝ, (∀ i, A i → l i ≤ b (p i)) ∧ (∀ j, B j → b (q j) ≤ h j) ∧
      (∀ x y, b x - b y ≤ d x y)) ↔
    (∀ i j, d (p i) (q j) < l i - h j → ¬(A i ∧ B j)) := by
  constructor
  · rintro ⟨b, hl, hh, hb⟩ i j bad ⟨ai, bj⟩
    linarith [hl i ai, hh j bj, hb (p i) (q j)]
  · intro cuts
    obtain ⟨i₀, ai₀⟩ := lower
    obtain ⟨j₀, bj₀⟩ := upper
    letI : Nonempty {i // A i} := ⟨⟨i₀, ai₀⟩⟩
    have pair (i : {i // A i}) (j : J) (bj : B j) : l i - h j ≤ d (p i) (q j) := by
      exact le_of_not_gt (fun contra => cuts i j contra ⟨i.property, bj⟩)
    let f (x : X) (i : {i // A i}) := l i - d (p i) x
    let b (x : X) := ⨆ i, f x i
    have bd (x : X) : BddAbove (Set.range (f x)) := by
      refine ⟨h j₀ + d x (q j₀), ?_⟩
      rintro v ⟨i, rfl⟩
      dsimp [f]
      linarith [pair i j₀ bj₀, tri (p i) x (q j₀)]
    have below (i : {i // A i}) (x : X) : l i - d (p i) x ≤ b x := le_ciSup (bd x) i
    refine ⟨b, ?_, ?_, ?_⟩
    · intro i ai
      simpa [diag] using below ⟨i, ai⟩ (p i)
    · intro j bj
      apply ciSup_le
      intro i
      dsimp [f]
      linarith [pair i j bj]
    · intro x y
      apply sub_le_iff_le_add.mpr
      apply ciSup_le
      intro i
      dsimp [f]
      linarith [below i y, tri (p i) x y]

/-- A topological ranking of the implication components with unequal complement
ranks satisfies each forbidden pair. Constants are eliminated before encoding. -/
theorem clause_by_rank (a na b nb : ℕ) (ab : a ≤ nb) (ba : b ≤ na) :
    ¬ (na < a ∧ nb < b) := by
  rintro ⟨u, v⟩
  omega

/-- T3. Cross-world hinge solved at every ordered pair, including equality. -/
theorem split_pair (t u r D V : ℝ) (hv : 0 < V) :
    D ≤ V * max |t-u| (t+u-2*r) ↔
    (V * |t-u| < D → r ≤ (t+u-D/V)/2) := by
  have a : D ≤ V * (t+u-2*r) ↔ r ≤ (t+u-D/V)/2 := by
    rw [mul_comm, ← div_le_iff₀ hv]
    constructor <;> intro hx <;> linarith
  rw [mul_max_of_nonneg _ _ hv.le, le_max_iff, a]
  constructor
  · rintro (h | h) e
    · exact False.elim ((not_lt_of_ge h) e)
    · exact h
  · intro h
    exact or_iff_not_imp_left.mpr (fun e => h (lt_of_not_ge e))

/-- Exact closed-form cut, indexed by all potentially limiting ordered pairs.
The extra horizon element makes the infimum nonempty even without any conflict. -/
theorem latest_report {I : Type*} (t u D : I → ℝ) (T r V : ℝ) (hv : 0 < V)
    (S : Set ℝ) (hS : S = insert T {c | ∃ i, V * |t i - u i| < D i ∧
        c = (t i + u i - D i / V) / 2}) (bounded : BddBelow S) :
    (r ≤ T ∧ ∀ i, D i ≤ V * max |t i-u i| (t i+u i-2*r)) ↔ r ≤ sInf S := by
  subst S
  constructor
  · rintro ⟨ht, hb⟩
    refine le_csInf (Set.insert_nonempty _ _) ?_
    rintro c (rfl | ⟨i, hi, rfl⟩)
    · exact ht
    · exact (split_pair _ _ _ _ _ hv).mp (hb i) hi
  · intro h
    constructor
    · exact h.trans (csInf_le bounded (Set.mem_insert _ _))
    · intro i
      apply (split_pair _ _ _ _ _ hv).mpr
      intro hlim
      exact h.trans (csInf_le bounded (Or.inr ⟨i, hlim, rfl⟩))


/-- T4a. Sorting any two hulls by station turns the disk constraint into an axial gap. -/
theorem axial (x y D w : ℝ) (hx : 0 ≤ x) (hy : y^2 ≤ w^2)
    (hpeer : D^2 ≤ x^2 + y^2) : Real.sqrt (D^2-w^2) ≤ x := by
  exact Real.sqrt_le_iff.mpr ⟨hx, by linarith⟩

/-- T4b. Telescoping applies to every finite list of adjacent gaps. -/
theorem pack (x : ℕ → ℝ) (s : ℝ) (n : ℕ) (gap : ∀ i < n, s ≤ x (i+1) - x i) :
    (n : ℝ) * s ≤ x n - x 0 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hn := ih (fun i hi => gap i (Nat.lt_succ_of_lt hi))
    have hl := gap n (Nat.lt_succ_self n)
    rw [Nat.cast_succ]
    linarith

/-- Squared distance of the two tips is k^2 times the first-step distance.
Setting the second first-step vector to zero covers the vertex-to-tip cases. -/
theorem dilate (x y a b k D : ℝ) (h : D^2 ≤ (x-a)^2+(y-b)^2) :
    (k*D)^2 ≤ (k*x-k*a)^2+(k*y-k*b)^2 := by
  have hh := mul_le_mul_of_nonneg_left h (sq_nonneg k)
  convert hh using 1 <;> ring

/-- Last-entry test. If h < 2L/U, the earliest cannot already have exited.
Every displacement at last entry is bounded by the same axial speed cap. -/
theorem last_entry (U L t₀ t₁ t₂ x : ℝ) (_hu : 0 < U)
    (travel : L ≤ U * (t₂ - t₁)) (short : U * (t₂ - t₀) < 2*L)
    (speed : x ≤ U * (t₁ - t₀)) :
    x < L ∧ x ≤ U * (t₂ - t₀) - L := by
  constructor <;> nlinarith

/-- Both time regimes. In the short regime x is the span at last entry. -/
theorem duration (U L h S x : ℝ) (hu : 0 < U) (hl : S ≤ L)
    (inside : U*h < 2*L → S ≤ x ∧ x ≤ U*h-L) : (L+S)/U ≤ h := by
  rw [div_le_iff₀ hu]
  by_cases hs : U*h < 2*L
  · obtain ⟨a, b⟩ := inside hs
    linarith
  · linarith

/-- Both constructions. The axial step is at least D/2. Adjacent distances
are D. Pairs separated by >=2 steps are safe regardless of lateral coordinate. -/
theorem attain (D z : ℝ) (hd : 0 < D) (hz : 4*z^2 ≤ 3*D^2) :
    (Real.sqrt (D^2-z^2))^2 + z^2 = D^2 ∧
    D ≤ 2*Real.sqrt (D^2-z^2) ∧
    ∀ n y : ℝ, 2 ≤ n → D^2 ≤ (n * Real.sqrt (D^2-z^2))^2 + y^2 := by
  have pos : 0 ≤ D^2-z^2 := by nlinarith [sq_nonneg D]
  have sq := Real.sq_sqrt pos
  have root := Real.sqrt_nonneg (D^2-z^2)
  have gap : D ≤ 2*Real.sqrt (D^2-z^2) := by nlinarith
  refine ⟨by linarith, gap, ?_⟩
  intro n y hn
  have hx := gap.trans (mul_le_mul_of_nonneg_right hn root)
  nlinarith [sq_nonneg y]

/-- Equality of attained span with the extreme triple's lower bound. -/
theorem affine_step (k D w : ℝ) (hk : 1 ≤ k) (hd : 0 < D)
    (hw : 4*w^2 ≤ 3*D^2) :
    2*k*Real.sqrt (D^2-(w/k)^2) = 2*Real.sqrt ((k*D)^2-w^2) := by
  have hp : 0 < k := by linarith
  have hh : 0 ≤ (k*D)^2-w^2 := by
    have := mul_le_mul_of_nonneg_right hk hd.le
    nlinarith
  rw [show D^2-(w/k)^2 = ((k*D)^2-w^2)/k^2 by field_simp; ring,
      Real.sqrt_div hh, Real.sqrt_sq hp.le]
  field_simp
  ring

theorem equal_at_three (D w : ℝ) :
    2*(1:ℝ)*Real.sqrt (D^2-w^2) = 2*Real.sqrt (((1:ℝ)*D)^2-w^2) := by simp

theorem strict_separation (k D w : ℝ) (hk : 1 < k) (hw : 0 < w)
    (wide : w^2 ≤ D^2) :
    2*k*Real.sqrt (D^2-w^2) < 2*Real.sqrt ((k*D)^2-w^2) := by
  have hp : 0 < k := by linarith
  have v : 0 ≤ D^2-w^2 := by linarith
  have lt : k^2*(D^2-w^2) < (k*D)^2-w^2 := by
    have p := mul_pos (show 0 < k^2-1 by nlinarith) (sq_pos_of_pos hw)
    nlinarith
  have h := Real.sqrt_lt_sqrt (mul_nonneg (sq_nonneg _) v) lt
  rw [Real.sqrt_mul (sq_nonneg k), Real.sqrt_sq hp.le] at h
  linarith

/-- If both points can move by δ, their distance changes by at most 2δ.
Apply to first-step labels, dilate, and transfer back to the actual extremes. -/
theorem tolerance (first tip actual δ : ℝ) (a : 1 ≤ first + 2*δ)
    (h : tip = 2*first) (b : tip ≤ actual + 2*δ)
    (sort : actual^2 ≤ (17/10:ℝ)^2 + (6/10:ℝ)^2) :
    (3287/100000 : ℝ) < δ := by
  have hlt : actual < (180278/100000 : ℝ) := by
    by_contra h
    have : (180278/100000 : ℝ) ≤ actual := le_of_not_gt h
    nlinarith
  linarith

/-- T5. Distance chain works for a pair of hulls, hull/traffic or the distance
to the chart complement. The radii, not a posteriori samples, are assumptions. -/
theorem buffer (r a b ex ey kx ky gap : ℝ)
    (tri : r ≤ ex + kx + gap + ey + ky) (checked : a+b+ex+ey+kx+ky < r) :
    a+b < gap := by linarith

theorem clearance (r a b m ex ey kx ky gap : ℝ)
    (tri : r ≤ ex + kx + gap + ey + ky) (checked : a+b+m+ex+ey+kx+ky ≤ r) :
    m ≤ gap-a-b := by linarith

/-- Continuous protection is a finite concatenation through expiry with no
missing interval. This makes no claim for times after times n. -/
theorem contiguous (times : ℕ → ℝ) (safe : ℝ → Prop) (n : ℕ)
    (initial : safe (times 0))
    (segments : ∀ i < n, ∀ t, times i ≤ t → t ≤ times (i+1) → safe t) :
    ∀ t, times 0 ≤ t → t ≤ times n → safe t := by
  induction n with
  | zero =>
    intro t hl hh
    exact (le_antisymm hl hh) ▸ initial
  | succ n ih =>
    intro t hl hh
    by_cases h : t ≤ times n
    · exact ih (fun i h' => segments i (Nat.lt_succ_of_lt h')) t hl h
    · exact segments n (Nat.lt_succ_self n) t (le_of_not_ge h) hh

/-- Remaining histories can shrink only at matched absolute times. -/
theorem reuse {X : Type*} (old new : ℝ → Set X) (safe : ℝ → X → Prop) (now expiry : ℝ)
    (valid : ∀ t, now ≤ t → t ≤ expiry → ∀ x ∈ old t, safe t x)
    (nested : ∀ t, now ≤ t → t ≤ expiry → new t ⊆ old t) :
    ∀ t, now ≤ t → t ≤ expiry → ∀ x ∈ new t, safe t x := by
  intro t a b x hx
  exact valid t a b x (nested t a b hx)

/-- T6 combinatorial kernels. Each of N vessels contributes N-1 directed
peer checks and M directed external checks. Pair tests fit the square envelope. -/
theorem pair_count (N M : ℕ) :
    2*(N*(N-1)/2 + N*M) = N*(N-1)+2*N*M := by
  have h : 2 ∣ N*(N-1) := by
    rcases Nat.even_or_odd N with he | ho
    · exact dvd_mul_of_dvd_left (even_iff_two_dvd.mp he) _
    · obtain ⟨k, hk⟩ := ho
      exact dvd_mul_of_dvd_right (show 2 ∣ N-1 from ⟨k, by omega⟩) _
  rw [mul_add, Nat.mul_div_cancel' h]
  ring

theorem conflict_count (a b : ℕ) : 4*(a*b) ≤ (a+b)^2 := by
  rcases le_total a b with h | h
  · nlinarith [Nat.mul_le_mul h h]
  · nlinarith [Nat.mul_le_mul h h]

/-- Nominal zero-current Coriolis power cancels identically. -/
theorem energy (m₁ m₂ u v r : ℝ) :
    u*(m₂*v*r) + v*(-m₁*u*r) + r*((m₁-m₂)*u*v) = 0 := by ring



/-- T2. Any satisfying assignment propagates down every implication path.
Mutually reachable complements are contradictory. -/
theorem scc_conflict {X : Type*} (edge : X → X → Prop) (a na : X)
    (both : Relation.ReflTransGen edge a na ∧ Relation.ReflTransGen edge na a) :
    ¬ ∃ t : X → Prop, (t na ↔ ¬t a) ∧ (∀ x y, edge x y → t x → t y) := by
  rintro ⟨t, compl, step⟩
  have prop (x y : X) (path : Relation.ReflTransGen edge x y) : t x → t y := by
    induction path with
    | refl => exact id
    | tail _ h ih => exact fun hx => step _ _ h (ih hx)
  have h : ¬t a := fun ha => compl.mp (prop _ _ both.1 ha) ha
  exact h (prop _ _ both.2 (compl.mpr h))

/-- T3. For each fixed assignment the active constraints have downward closed
feasible times. Taking the union preserves this property. -/
theorem monotone_split {A I : Type*} (active : A → I → Prop) (cap : I → ℝ)
    (r s : ℝ) (h : r ≤ s)
    (ok : ∃ a, ∀ i, cap i < s → ¬ active a i) :
    ∃ a, ∀ i, cap i < r → ¬ active a i := by
  obtain ⟨a, ha⟩ := ok
  exact ⟨a, fun i hi => ha i (lt_of_lt_of_le hi h)⟩

/-- Given an attaining assignment (finite nonempty search) its bottleneck is
the exact latest split over all assignments, including at equality. -/
theorem joint_deadline {A : Type*} (best : A) (cap : A → ℝ)
    (maximal : ∀ a, cap a ≤ cap best) (r : ℝ) :
    (∃ a, r ≤ cap a) ↔ r ≤ cap best := by
  constructor
  · rintro ⟨a, h⟩
    exact h.trans (maximal a)
  · exact fun h => ⟨best, h⟩

/-- Mixing a limiting pair (margins nonnegative) with one strict pair gives
strict simultaneous activation, even on a degenerate segment. -/
theorem strict_mix (x y u v a : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y)
    (hu : 0 < u) (hv : 0 < v) (ha : 0 < a) (hb : a ≤ 1) :
    0 < (1-a)*x+a*u ∧ 0 < (1-a)*y+a*v := by
  have h := sub_nonneg.mpr hb
  exact ⟨add_pos_of_nonneg_of_pos (mul_nonneg h hx) (mul_pos ha hu),
    add_pos_of_nonneg_of_pos (mul_nonneg h hy) (mul_pos ha hv)⟩

/-- T4. If all later exit times are bounded below by h after entry, and a
translated extremizer is available, then the entire closed interval is exact. -/
theorem opening_window (ticket h G : ℝ) (reachable : ℝ → Prop)
    (attained : reachable (ticket+h)) (necessary : ∀ t, reachable t → ticket+h ≤ t) :
    (0 ≤ ticket ∧ ∃ t, reachable t ∧ t ≤ G) ↔ (0 ≤ ticket ∧ ticket ≤ G-h) := by
  constructor
  · rintro ⟨a, t, ht, hg⟩
    exact ⟨a, by linarith [necessary t ht]⟩
  · rintro ⟨a, b⟩
    exact ⟨a, ticket+h, attained, by linarith⟩

/-- T5. The scalar interpolation remainder A*t*(h-t)/2 is bounded uniformly. -/
theorem chord_remainder (A h t : ℝ) (ha : 0 ≤ A) :
    A*t*(h-t)/2 ≤ A*h^2/8 := by
  nlinarith [mul_nonneg ha (sq_nonneg (h-2*t))]

/-- A signed lateral support with a receding eastern face dominates the circle
at every subsequent encounter. The nonnegative q and slope conditions enter
when constructing the support and square roots. -/
theorem hold_support (x y q a : ℝ) :
    (y + a*x)^2 ≤ (1 + a^2)*(x^2+y^2) ∧
    ((y+a*x)^2 ≥ (1+a^2)*q^2 → q^2 ≤ x^2+y^2) := by
  have h : (y + a*x)^2 ≤ (1 + a^2)*(x^2+y^2) := by nlinarith [sq_nonneg (x-a*y)]
  exact ⟨h, fun e => le_of_mul_le_mul_left (e.trans h) (by positivity)⟩

/-- A finite certificate may be attenuated to a shorter requested interval.
No rule extends the expiry, even if a new velocity happens to be identical. -/
theorem lease (valid : ℝ → Prop) (t expiry finish : ℝ) (e : finish ≤ expiry)
    (certificate : ∀ s, t ≤ s → s ≤ expiry → valid s) :
    ∀ s, t ≤ s → s ≤ finish → valid s :=
  fun s a b => certificate s a (b.trans e)



/-- Quantized five-hull positive control. At trim the two screw counts are 104.
The lagged force stays in [2*26*(104-25)/375,11]. At both faces of the speed
interval the scalar velocity field points inward or is tangent. -/
theorem trim_barriers (f : ℝ)
    (lower : 2 * 26 * (104-25) / 375 ≤ f) (upper : f ≤ 11) :
    0 < f - (4.2 + 6.8 * (997 / 1000)) * (997 / 1000) ∧
    f - (4.2 + 6.8 * 1) * 1 ≤ 0 := by constructor <;> linarith

/-- At 7.4 s the rear of the strict stagger is outside the strip, even at
the slow end of the preceding invariant surge interval. -/
theorem trim_progress (distance : ℝ) (speed : (997/1000:ℝ) * 7.4 ≤ distance) :
    4 < distance - 0.06 - 4 * 0.82 := by linarith

/-- The term used when moving an affine critical pair away from an open edge.
An actual violating pair must remain earlier than the trial split. -/
theorem moved_cap (c b r a : ℝ) (late : c < r) (small : 2*a*(b-c) ≤ r-c) :
    (1-a)*c+a*b < r := by linarith

/-- Uniform template protection. Subtract two independent row errors before
using a physical peer distance, even if the common affine map is exact. -/
theorem row_transfer (nominal actual e₁ e₂ D : ℝ)
    (bound : D+e₁+e₂ ≤ nominal) (tri : nominal ≤ e₁+actual+e₂) :
    D ≤ actual := by linarith

/-- T3 is a limit on effective actions. With a fixed delay it can be
pulled back to a packet time without charging the same delay twice. -/
theorem report_with_delay (rx delay deadline : ℝ) :
    rx + delay ≤ deadline ↔ rx ≤ deadline-delay := by constructor <;> intro h <;> linarith



/-- A finite sentinel -1 for contradictions that already exist at split 0.
The weight is T whenever the pair is compatible up to and including T. -/
theorem two_world_weight (t u D r T V : ℝ) (hv : 0 < V)
    (hr : 0 ≤ r) (ht : r ≤ T) (same : Bool) :
    ((if same then V*|t-u| else V*max |t-u| (t+u-2*r)) < D) ↔
    ((if V*|t-u| < D then (if same then -1 else (t+u-D/V)/2) else T) < r) := by
  cases same with
  | false =>
    simp only [Bool.false_eq_true, if_false]
    rw [← not_le, split_pair t u r D V hv]
    by_cases h : V*|t-u| < D
    · simp [h]
    · simp [h, not_lt.mpr ht]
  | true =>
    simp only [if_true]
    by_cases h : V*|t-u| < D
    · rw [if_pos h]
      exact iff_of_true h (by linarith)
    · rw [if_neg h]
      exact iff_of_false h (not_lt.mpr ht)

/-- A single equivalence from the policy quantifiers over an arbitrary
(observation, time) domain to the active timed side clauses. No finite grid
or interchange of the policy and history quantifiers is required. The
specialization uses 'two_world_weight' for each pair of elementary atoms. -/
theorem policy_reduction {X I J S : Type*} [Nonempty I]
    (l : I → ℝ) (h : J → ℝ) (p : I → X) (q : J → X)
    (A : S → I → Prop) (B : S → J → Prop)
    (r : ℝ) (d : X → X → ℝ) (cap : I → J → ℝ)
    (diag : ∀ x, d x x = 0) (tri : ∀ x y z, d x z ≤ d x y + d y z)
    (lower : ∀ s, ∃ i, A s i) (upper : ∀ s, ∃ j, B s j)
    (weights : ∀ i j, d (p i) (q j) < l i-h j ↔ cap i j < r) :
    (∃ s : S, ∃ b : X → ℝ,
      (∀ i, A s i → l i ≤ b (p i)) ∧ (∀ j, B s j → b (q j) ≤ h j) ∧
      (∀ x y, b x - b y ≤ d x y)) ↔
    (∃ s : S, ∀ i j, cap i j < r → ¬(A s i ∧ B s j)) := by
  apply exists_congr
  intro s
  rw [guarded_selection l h p q (A s) (B s) d diag tri (lower s) (upper s)]
  simp only [weights]

end Fleet
