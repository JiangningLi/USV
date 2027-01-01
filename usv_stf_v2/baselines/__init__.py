"""Matched usv-stf/1.0 external controllers. One immutable public API for N=3,5."""
from __future__ import annotations

from .rigid_opt import B1_RigidOpt
from .improved_apf import B2_ImprovedAPF
from .nmpc import B3_NMPC
from .affine_ifds import B4_AffineIFDS
from .apf_ltv_mpc import B5_APF_LTV_MPC
from .serial_sipp import B6_SerialSIPP
from .common import Planner

BASELINES: dict[str, type[Planner]] = {cls.name: cls for cls in (
    B1_RigidOpt, B2_ImprovedAPF, B3_NMPC, B4_AffineIFDS, B5_APF_LTV_MPC, B6_SerialSIPP,
)}


def make_baseline(name: str, preset: int | None = None) -> Planner:
    """Construct a fresh planner. Defaults are the locked validation selections."""
    return BASELINES[name](preset=preset)


__all__ = [*BASELINES, "BASELINES", "make_baseline"]

