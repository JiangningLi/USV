"""The shared usv-stf/1.0 wire types, and no simulator or evaluation API.

Both workspace-root and project-root launchers are supported. Import the same
types as the caller so an action can cross a strict isinstance/codec boundary.
"""
if __package__.startswith("usv_stf_v2."):
    from ...sim.types import (
        SCHEMA, ChannelMap, FormationCommand, FormationPlanner, Header, HoldRequest,
        LinkStatus, Mission, Navigation, Receipt, SafetyStopPolicy, Sample,
        SensorObservation, Snapshot, TrafficTrack, Vec2, VesselState, WaypointSpeedCommand,
    )
else:
    from sim.types import (
        SCHEMA, ChannelMap, FormationCommand, FormationPlanner, Header, HoldRequest,
        LinkStatus, Mission, Navigation, Receipt, SafetyStopPolicy, Sample,
        SensorObservation, Snapshot, TrafficTrack, Vec2, VesselState, WaypointSpeedCommand,
    )

__all__ = [
    "SCHEMA", "ChannelMap", "FormationCommand", "FormationPlanner", "Header", "HoldRequest",
    "LinkStatus", "Mission", "Navigation", "Receipt", "SafetyStopPolicy", "Sample",
    "SensorObservation", "Snapshot", "TrafficTrack", "Vec2", "VesselState", "WaypointSpeedCommand",
]
