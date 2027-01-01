# PROGRESS LOG (`usv_stf_v2`)

## 2027-01-01 17:10 (+08:00) — Project Kickoff (Phase 0 & Phase 1 Launched)
- **Protected historical archive**: Cancelled superseded `oe12-rev1-*` polish tasks; left `oe_v65/`, `USV_v4_field/`, `pi_mawm/`, and `results/` completely untouched.
- **Created isolated workspace**: `/home/tourlean/whk_aaa/usv_stf_v2/` with `MASTER_PLAN.md`, `PROGRESS.md`, `DECISIONS.md`, `REVIEW_ISSUES.md`.
- **Hardware & environment baseline verified**:
  - 2× NVIDIA GeForce RTX 3090 (24 GB VRAM each)
  - ROS Noetic (`/opt/ros/noetic`), Gazebo Classic (`/usr/bin/gazebo`, `/usr/bin/gz`), Ignition (`/usr/bin/ign`), Docker, g++, CMake
  - Existing `USV_v4_field/` repo with `core/`, `onboard/`, `gcs/`, `sim_bridge/`, `start_sim.sh`, `start_hitl.sh`, `HANDOFF.md`.
- **Parallel Codex Persistent agents launched**:
  1. `stf-p0-audit` — Full audit of `oe_v65`, `USV_v4_field`, `pi_mawm`, `field_trial_5x25m`.
  2. `stf-p1-literature` — Frontier literature survey (≥40 screened, ~15 deep-read, ≥5 direct competitors including all 5 named papers).
  3. `stf-p1-platform` — USVSim vs. Gazebo/VRX/ROS Noetic & `USV_v4_field` HITL engineering feasibility study.
- **Next milestone**: Upon completion of `stf-p1-literature`, immediately dispatch an independent fresh-context `stf-p1-novelty-audit` agent to cross-audit literature & novelty claims, then convene Phase 2 (3 competing research routes → unified spatiotemporal formulation).

## 2027-01-01 17:55 (+08:00) — Platform Feasibility Complete; Audit & Literature 90% Done (Resuming)
- **Completed `stf-p1-platform`**:
  - Delivered `engineering/platform_feasibility.md` (37 KB), `engineering/unified_interface_spec.md` (69 KB), and live verification traces (`offline_probe/measurements.json`).
  - Confirmed upstream USVSim fails compilation on Ubuntu 20.04 / ROS Noetic due to dependency aging; **recommended & live-verified native ROS Noetic + Gazebo Classic 11.15.1 with custom C++ hydrodynamics & twin-screw plugin**.
  - Verified live closed-loop 3+1 and 5+1 USV feedback, moving-hull contact physics, and 3 simultaneous 720p camera recordings on the RTX 3090 GPUs (strictly offline, zero hardware contacted).
- **Completed `stf-p0-audit` (Phase 0 Done, 18:06)**:
  - Delivered `audit/project_audit.md` (113 KB) and `audit/asset_inventory.csv` (63,013 entries).
  - Verified 34 distinct `oe_v65` replays and 78 `USV_v4_field` tests; zero protected files modified.
  - Clear disposition: Inherit v65 Fossen plant + twin-screw allocation + swept clearance + conditional proofs; Refactor fleet indexing/geometry for general $N$-USV ($N=3, 5$) and unify planner with analytical feasibility; Preserve counterexamples ($+40^\circ$ short-throat cruise; 194 mandatory-switch collisions); Wrap `USV_v4_field` via clean UDP/MAVROS adapters.
- **Completed `stf-p1-literature` (18:14)**:
  - Verified **91 unique DOI-backed papers** (62 from 2024–2026, 31 in *Ocean Engineering*, 21 full texts read, 70 honestly flagged `abstract_and_metadata_only`).
  - Delivered `literature/literature_matrix.csv` (22 columns), `literature/literature_review.md` (method-grouped profiles + 5 prioritized external baselines + public code audit including ADE-MIFS & Zhou R13), and `literature/research_gap.md` (all 7 strategic questions).
  - Key strategic finding: Generic affine narrowing, APF+LTV-MPC (Zou et al., OE 2026), and joint duration-shape optimization (Zhou R13; R17) already have strong prior art; the sharpest defensible contribution is **whole-fleet spatiotemporal passage feasibility, unified $(c,\theta,q,v)$ interval pruning, delayed-traffic side switching, and protected waiting with explicit expiry**, plus **5-USV non-affine rank restriction** ($(I-BB^\dagger)P^*=0$).
- **Completed `stf-p1-novelty-audit` (Phase 1 Done, 18:41)**:
  - Delivered `literature/novelty_audit.md` (71 KB, independent red-team audit).
  - Verified 91/91 DOI/title pairs (0 duplicates) and 22/22 PDF hashes; added 9 critical adjacent priors (Hao & Song OE 2026, Kim et al. IJNAOE 2025, SIPP-IP, Pek & Althoff T-RO 2021, Bhargava et al. IJCAI 2018, Shvartsman 2025).
  - Brutally honest verdict: 0 unverified irreplaceable claims, 7 conditional claims, 9 rejected saturated traps.
  - Derived two new analytical fixtures for Phase 2: (1) orientation-invariant 5-USV affine-V vs. unrestricted separation (7.816 s vs. 7.2 s on a 7.4 s opening, coinciding at $N=3$ and separating strictly at $N=5$); (2) exact causal metric-tree reachability & latest-usable-information deadline $r_*$, cross-checked against 1,600 LP solves and 1,024 2-SAT tree solves.
- **Completed `stf-p2-theory` (Phase 2 Done, 20:04)**:
  - Selected and locked **Route II: Causal Fleet Passage (CFP)** (scores: I 40/50, **II 44/50**, III 31/50; warm CPU P95 **5.867 ms** vs. Route III 73.573 ms).
  - Delivered `docs/research_direction.md`, `theory/method_design.md`, `theory/mathematical_formulation.md`, `theory/theoretical_analysis.md`, `theory/algorithm_pseudocode.md` (+ `.tex`), `theory/route_benchmark.py`, `theory/verify_theory.py`, and `theory/Proofs.lean`.
  - Passed **16/16 verification groups**, including **38 Lean 4.19.0 machine-checked declarations** and all 5 adversarial fixtures (`+40°` cruise, 5-hull 7.816 vs. 7.2 s separation, 1 s scalar / 8.875 s fleet causal deadline changing issued force, bank-side 240 s refuge vs. 79.38 s centreline impact, 0.30 m hidden-error fixture).
- **Launched Phase 3 + Phase 4 Core in parallel across BOTH Codex Persistent instances (20:06)**:
  1. `stf-p3-sim-and-baselines` (`codex` Persistent): General $N$-USV Fossen 3-DOF simulator (`sim/`), Scenarios S1–S12, frozen dev/val/test manifest (`experiments/frozen_test_manifest.json`), and 6 fair external baselines (`baselines/`).
  2. `stf-p4-cfp-core` (`codex_2` Persistent): Production two-layer CFP core (`src/cfp/`), supporting $N=3$ & $N=5$ identically with full ablation toggles, obeying `usv-stf/1.0`, verified on all 5 adversarial fixtures.





