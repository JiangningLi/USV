# REVIEW & AUDIT ISSUE TRACKER (`usv_stf_v2`)

Format: `ID | Source | Severity | Comment | Evidence | Required Action | Status`

## Pre-Existing Scientific Issues Inherited to Resolve in `usv_stf_v2`

| ID | Source | Severity | Summary | Evidence | Required Action | Status |
|---|---|---|---|---|---|---|
| ISS-001 | Prior `oe_v65` Review 4 & Orientation Check | Critical | Fixed $30^\circ$ short-throat slowdown advantage disappears at $+40^\circ$ fixed orientation (which cruises directly). | `oe_v65/results/orientation_check/` | Jointly optimize formation orientation $\theta(t)$, deformation $q(t)$, lateral offset, and speed $v(t)$ rather than artificially fixing $\theta$. | Open (Phase 2) |
| ISS-002 | User Upgrade Directive §5 | Critical | Disconnect between offline analytical feasibility/delay theory and the online ad-hoc reference governor rules (R/P/Q patches). | `oe_v65/core/governor.hpp` vs. `oe_v65/analysis/` | Embed analytical clearance/delay/reachability directly as unified online feasibility/pruning/lower-bound constraints in one clean two-layer architecture. | Open (Phase 2) |
| ISS-003 | User Upgrade Directive §7 | Critical | Lack of fair, strong external baselines (previous paper compared mainly against internal shape variants G1–G4 and own revisions R/P/Q). | `oe_v65/paper/oe12_results.tex` | Implement and fairly tune external baselines (Rigid, Improved APF, NMPC/LTV-MPC, Affine Formation Control, Improved APF + Distributed LTV-MPC or strongest recent OE baseline) under frozen test manifest. | Open (Phase 3) |
| ISS-004 | User Upgrade Directive §8 & §12 | High | No 5-USV scalability demonstration in the unified planner and no independent 3D physics (USVSim/Gazebo/VRX) closed-loop verification. | `oe_v65/` (3-USV only), `USV_v4_field/` | Generalize core planner to $N$-USV (3-USV primary + 5-USV V/trapezoid/staggered scalability) and close the loop in an independent 3D physics simulator with HITL-ready interfaces. | Open (Phase 5–6) |
