"""Shared logging options; thresholds above one are not an off switch."""
EMERGENCY_DECEL_WARNING_THRESHOLD='inf'


def sumo_log_options():
    # SUMO 1.23.1 compares emergencyFraction >= threshold. Remote-controlled
    # shadows can exceed 1.1; infinity suppresses all finite severities while
    # preserving unrelated warnings and errors. No motion limits are changed.
    return ['--no-step-log','true','--emergencydecel.warning-threshold',
            EMERGENCY_DECEL_WARNING_THRESHOLD]
