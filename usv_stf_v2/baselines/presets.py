"""Four fixed validation alternatives per implementation. No per-case choices."""
from __future__ import annotations

PRESETS = {
    "B1_RigidOpt": (
        dict(buffer=.14, preview=15., turn=.19, pace=1.00),
        dict(buffer=.22, preview=20., turn=.16, pace=.96),
        dict(buffer=.09, preview=17., turn=.22, pace=1.10),
        dict(buffer=.19, preview=18., turn=.20, pace=1.08),
    ),
    "B2_ImprovedAPF": (
        dict(gain=.65, preview=10., peer_gain=.70, pace=1.00),
        dict(gain=.90, preview=14., peer_gain=.88, pace=.94),
        dict(gain=.75, preview=16., peer_gain=1.00, pace=1.06),
        dict(gain=1.05, preview=12., peer_gain=.84, pace=1.10),
    ),
    "B3_NMPC": (
        dict(buffer=.13, preview=13., control=.32, pace=1.00),
        dict(buffer=.22, preview=17., control=.55, pace=.92),
        dict(buffer=.15, preview=16., control=.24, pace=1.10),
        dict(buffer=.18, preview=19., control=.42, pace=1.06),
    ),
    "B4_AffineIFDS": (
        dict(buffer=.18, rho=2.2, yaw_cost=2.0, pace=1.00),
        dict(buffer=.26, rho=2.6, yaw_cost=2.6, pace=.95),
        dict(buffer=.12, rho=1.8, yaw_cost=1.7, pace=1.08),
        dict(buffer=.22, rho=2.4, yaw_cost=3.2, pace=1.05),
    ),
    "B5_APF_LTV_MPC": (
        dict(gain=.74, preview=12., control=.32, pace=1.00),
        dict(gain=.96, preview=15., control=.54, pace=.95),
        dict(gain=.81, preview=16., control=.25, pace=1.08),
        dict(gain=1.08, preview=14., control=.42, pace=1.05),
    ),
    "B6_SerialSIPP": (
        dict(spacing=1.39, buffer=.17, preview=15., pace=1.00),
        dict(spacing=1.46, buffer=.23, preview=18., pace=.95),
        dict(spacing=1.32, buffer=.13, preview=16., pace=1.10),
        dict(spacing=1.38, buffer=.19, preview=20., pace=1.06),
    ),
}

