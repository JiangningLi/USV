# MASTER PLAN — USV Spatiotemporal Formation Reconfiguration Upgrade (`usv_stf_v2`)

**Project Root (Isolated New R&D Workspace):** `/home/tourlean/whk_aaa/usv_stf_v2/`  
**Protected Historical Assets (Read-Only):** `/home/tourlean/whk_aaa/oe_v65/`, `/home/tourlean/whk_aaa/USV_v4_field/`, `/home/tourlean/whk_aaa/pi_mawm/`, `/home/tourlean/whk_aaa/results/`, `/home/tourlean/whk_aaa/paper_ocean_engineering/`  
**Target Venue:** *Ocean Engineering* (Elsevier, `elsarticle` 5p two-column, ≤12 pages + matched Supplementary Material)  
**Dual Deliverables:**
1. A publication-grade, deeply original *Ocean Engineering* paper with unified spatiotemporal theory, fair external baselines, 3-USV main validation, 5-USV scalability, and independent 3D physics closed-loop verification.
2. A reusable, clean layered multi-USV guidance & control architecture (`Core Algorithm` ↔ `Fast Fossen Sim` / `Independent Gazebo/VRX Closed-Loop` / `SITL` / `HITL` / `Real USV`).

## Execution Phases

| Phase | Scope | Key Deliverables | Status |
|---|---|---|---|
| **Phase 0** | Historical asset protection & full system audit (`oe_v65`, `USV_v4_field`, `pi_mawm`) | `audit/project_audit.md`, `audit/asset_inventory.csv` | **Done** |
| **Phase 1** | Frontier literature survey (≥40 screened, ~15 deep-read, ≥5 direct competitors) + independent novelty cross-audit + USVSim/Gazebo platform feasibility | `literature/literature_review.md`, `literature_matrix.csv`, `research_gap.md`, `novelty_audit.md`, `engineering/platform_feasibility.md`, `unified_interface_spec.md` | **Done** |
| **Phase 2** | Core scientific problem selection (≥3 competing directions compared), unified spatiotemporal mathematical formulation $p_i(t)=c(t)+R(\theta(t))A(q(t))p_i^0$ & theory | `docs/research_direction.md`, `theory/method_design.md`, `theory/mathematical_formulation.md`, `theory/theoretical_analysis.md`, `theory/algorithm_pseudocode.md` | **Done** |
| **Phase 3** | Fair external baselines (Rigid-Opt, Improved APF, NMPC, Affine-IFDS M37, APF+LTV-MPC M03/M13, Serial/SIPP) & shared $N$-USV Fossen sim + frozen protocol | `sim/`, `baselines/`, `experiments/experiment_protocol.md`, `experiments/frozen_test_manifest.json` | In Progress |
| **Phase 4** | Core unified CFP algorithm implementation (`src/cfp/`) & 3-USV closed-loop physical experiments | `src/cfp/`, `experiments/exp_3usv/`, statistical summaries | In Progress |
| **Phase 5** | 5-USV scalability, systematic ablations, robustness, parameter mismatch, computational latency (P95/P99) & paired statistics | `experiments/exp_5usv/`, `experiments/ablation/`, `experiments/stats/` | Pending |
| **Phase 6** | Independent 3D physics closed-loop validation (Gazebo/VRX or USVSim selected by evidence) + 3-USV/5-USV demos + HITL adapter spec | `engineering/gazebo_ws/`, 3D demo videos, cross-platform validation report | Pending |
| **Phase 7** | Independent audits (Math, Code, Physics, Baseline Fairness, Statistics) | `audit/math_audit.md`, `code_audit.md`, `physics_audit.md`, `fairness_audit.md`, `stats_audit.md` | Pending |
| **Phase 8** | Elegant ≤12-page *Ocean Engineering* paper (Methods → Results → Discussion → Intro → Abstract), vector figures, matched Supplement, Highlights, Cover Letter | `paper/main.pdf`, `paper/supplement.pdf`, `paper/highlights.md`, `paper/cover_letter.md` | Pending |
| **Phase 9** | 5-perspective independent simulated peer review (OE Domain, Control/Planning, Marine/USV, Stats/Exp, Editorial) + iterative closure to ≥2 consecutive Minor-Revision+ rounds | `reviews/round_*/`, `REVIEW_ISSUES.md` | Pending |
| **Phase 10** | Final verification, reproducibility archive & Chinese `PROJECT_FINAL_REPORT.md` | `PROJECT_FINAL_REPORT.md`, reproducibility manifest | Pending |

## Active Resource & Quota Strategy
- Primary heavy worker pool: `codex` (`codex(james)`, `gpt-6.3-astra`, `reasoningEffort=persistent`).
- Secondary pool: `codex_2` (`codex(whk)`, `gpt-6.3-astra`, `reasoningEffort=persistent`) — currently quota-limited until ~19:14; will re-engage after quota reset for cross-instance independent reviews & parallel compute!
- Strict rule: Never overwrite historical directories (`oe_v65/`, `USV_v4_field/`, `pi_mawm/`, `results/`). All new code, theories, experiments, audits, and paper files live under `/home/tourlean/whk_aaa/usv_stf_v2/`.
