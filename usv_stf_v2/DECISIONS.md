# ARCHITECTURAL & SCIENTIFIC DECISIONS (`usv_stf_v2`)

## D-001 (2027-01-01): Isolated New R&D Workspace
- **Decision**: Create `/home/tourlean/whk_aaa/usv_stf_v2/` as the dedicated directory for the upgraded project.
- **Rationale**: Preserves 100% of historical `oe_v65` (including the 12-page draft, 84-page supplement, and 987-test suite), `USV_v4_field`, `pi_mawm`, and archived results without risk of accidental corruption.

## D-002 (2027-01-01): Pause Old-Paper Polishing; Prioritize Problem, Literature & Method Upgrade
- **Decision**: Cancelled the in-flight `oe12-rev1-main-v2` and `oe12-rev1-supplement-v2` polish delegates and redirected Codex Persistent capacity to Phase 0 audit, Phase 1 frontier literature review, independent novelty audit, and USVSim/Gazebo engineering feasibility.
- **Rationale**: User directive explicitly prioritizes upgrading the core scientific problem, unified method, fair external baselines, 5-USV scalability, and independent physics platform before drafting the new 12-page *Ocean Engineering* manuscript.

## D-003 (2027-01-01): Strict Independence of Novelty Audit & Simulated Reviews
- **Decision**: The agent conducting the literature survey (`stf-p1-literature`) will NOT self-certify novelty; a fresh-context independent agent (`stf-p1-novelty-audit`) will audit `literature_review.md`, `literature_matrix.csv`, and `research_gap.md` to produce `novelty_audit.md`.
- **Rationale**: Prevents self-confirming novelty bias and enforces rigorous scientific integrity from Day 1.

## D-004 (2027-01-01): Independent 3D Physics Platform Selection — ROS Noetic + Gazebo Classic 11.15.1
- **Decision**: Select **native ROS Noetic + Gazebo Classic 11.15.1 with a custom C++ hydrodynamics and twin-screw plugin** over upstream USVSim for Phase 6 independent 3D physics closed-loop validation and multi-view demo recording.
- **Evidence**: `engineering/platform_feasibility.md` proved upstream USVSim fails to compile on Ubuntu 20.04 / Noetic, whereas native Gazebo Classic 11.15.1 + custom C++ plugin compiled cleanly and passed live 3+1 and 5+1 closed-loop feedback, moving-hull collisions, and simultaneous 3-camera 720p recording on our RTX 3090 GPUs, while preserving clean adapter compatibility with `USV_v4_field` for future SITL/HITL/real-USV migration.

## D-005 (2027-01-01): Phase 2 Entry Gate — Compare 3 Competing Mathematical Formulations Before Locking Core Method
- **Decision**: Adopt the independent novelty auditor's 3-route evaluation protocol (`novelty_audit.md` §6–8): quantitatively prototype and compare Route I (Family Entry-Time Bounds & Certified Exclusions), Route II (Causal Observation-Tree & Latest-Usable-Information Planning with Refuge), and Route III (Direct Physical-State Multiple-Shooting NMPC with Fallback) on the mandatory adversarial fixtures (`+40°` short-throat cruise, 5-hull 7.4 s separation, 2-world causal branching deadline, T8 mandatory-switch & braking refuge) before locking the single unified two-layer core method.
- **Rationale**: Ensures the chosen core method is earned by mathematical soundness and falsifiable empirical evidence rather than prior bias, strictly avoiding the 9 saturated novelty traps identified in `novelty_audit.md`.

## D-006 (2027-01-01): Lock Core Method — Causal Fleet Passage (CFP) Two-Layer Architecture
- **Decision**: Lock **Route II — Causal Fleet Passage (CFP)** as the unified core method: Layer 1 integrates family exclusions, observation-tree reachability, weighted 2-SAT side selection, smooth trajectory construction, and expiring bank-side refuge protection over $p_i(t)=c(t)+R(\theta(t))A(q(t))p_i^0+\delta_i(t)$ ($B^\top Z=0$); Layer 2 is a conventional underactuated Fossen twin-screw trajectory tracker.
- **Evidence**: Outscored Routes I and III (44/50 vs. 40/50 and 31/50), achieved warm CPU P95 of 5.867 ms (vs. 73.573 ms for Route III), passed 16/16 verification groups including 38 Lean-checked declarations and all 5 adversarial fixtures, and obeys the `usv-stf/1.0` interface contract cleanly for both $N=3$ and $N=5$.



