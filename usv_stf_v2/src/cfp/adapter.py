"""Resolve the v1 command class for either supported Python import root.

An integration process can load the same wire module as both `sim.types`
and `usv_stf_v2.sim.types`. The codec checks class identity. Bind the class
once at reset, without copying observations or importing evaluator code.
"""
from __future__ import annotations

from .interface import FormationCommand, Mission


def command_type_for(mission: Mission) -> type[FormationCommand]:
    """Match a concrete public Mission to its own v1 FormationCommand."""
    if type(mission) is Mission:
        return FormationCommand
    if type(mission).__module__ == "sim.types":
        from sim import types as wire
    elif type(mission).__module__ == "usv_stf_v2.sim.types":
        from usv_stf_v2.sim import types as wire
    else:
        raise ValueError("expected a v1 Mission")
    if type(mission) is not wire.Mission:
        raise ValueError("unrecognized v1 Mission class")
    return wire.FormationCommand
