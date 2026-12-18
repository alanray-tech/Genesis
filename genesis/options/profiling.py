from pydantic import StrictBool

from .options import Options


class ProfilingOptions(Options):
    """
    Profiling options

    Parameters
    ----------
    show_FPS : bool
        Whether to show the frame rate each step. Default true
    FPS_tracker_alpha: float
        Exponential decay momentum for FPS moving average
    sync_timings : bool
        Whether to wait for the device to finish the work of each phase of a step before timing the next one, so that
        `scene.timings` holds the time every phase takes on the GPU backends too, as it does on CPU. Waiting keeps the
        host from queuing the work of the next phase while the device runs the current one, which slows stepping down:
        enable it to measure the step rate of the physics, and leave it off otherwise. Defaults to False.
    """

    show_FPS: StrictBool = True
    FPS_tracker_alpha: float = 0.95
    sync_timings: StrictBool = False
