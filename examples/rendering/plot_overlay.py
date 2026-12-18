"""Record a scene to video with live plots blended into a corner of every frame.

A stack of boxes topples onto the ground in every environment. The step rate of the physics and the height of the top
box are plotted as the scene runs, and both plots are blended into the top right corner of the video of the first
environment. The step rate is read from the timings of the scene, which wait for the device at the end of every phase
with 'sync_timings', so that they measure the physics alone on GPU as well.
"""

import argparse
import math
import os

import genesis as gs
from genesis.utils.tools import RunningMean

DT = 0.01
RECORDING_HZ = 30.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Show the interactive viewer")
    parser.add_argument("-g", "--gpu", action="store_true", help="Run on GPU instead of CPU")
    parser.add_argument("-n", "--n_envs", type=int, default=16, help="Number of parallel environments")
    parser.add_argument("-s", "--steps", type=int, default=300, help="Number of simulation steps")
    parser.add_argument("-o", "--output", type=str, default="out/plot_overlay.mp4", help="The video file (.mp4)")
    args = parser.parse_args()
    n_steps = args.steps if "PYTEST_VERSION" not in os.environ else 5

    gs.init(backend=gs.gpu if args.gpu else gs.cpu)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=DT,
        ),
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=(0,),
        ),
        profiling_options=gs.options.ProfilingOptions(
            show_FPS=False,
            sync_timings=True,
        ),
        show_viewer=args.vis,
    )
    scene.add_entity(
        morph=gs.morphs.Plane(),
    )
    # Each box is shifted sideways from the one below it, so that the stack topples
    boxes = [
        scene.add_entity(
            morph=gs.morphs.Box(
                size=(0.1, 0.1, 0.1),
                pos=(0.03 * i_box, 0.0, 0.05 + 0.1 * i_box),
            ),
        )
        for i_box in range(5)
    ]
    camera = scene.add_camera(
        res=(1280, 720),
        pos=(0.6, -1.6, 0.5),
        lookat=(0.6, 0.0, 0.25),
        fov=40,
        GUI=False,
    )

    # The plots read the values the loop below updates after every step
    plot_values = {"step_rate": [math.nan, math.nan], "height": [math.nan]}
    step_rate_plot = scene.add_recorder(
        data_func=lambda: {"physics step rate": plot_values["step_rate"]},
        rec_options=gs.recorders.MPLLinePlot(
            labels={"physics step rate": ("steps/s", "env-steps/s")},
            window_size=(440, 220),
            show_window=False,
            hz=RECORDING_HZ,
        ),
    )
    height_plot = scene.add_recorder(
        data_func=lambda: {"top box height (m)": plot_values["height"]},
        rec_options=gs.recorders.MPLLinePlot(
            labels={"top box height (m)": ("height",)},
            window_size=(440, 220),
            show_window=False,
            hz=RECORDING_HZ,
        ),
    )
    # The plots are added before the video, so that every frame shows them as they stand at its own step
    scene.add_recorder(
        data_func=lambda: camera.render()[0],
        rec_options=gs.recorders.VideoFile(
            filename=args.output,
            hz=RECORDING_HZ,
            overlays=(step_rate_plot, height_plot),
        ),
    )
    scene.build(n_envs=args.n_envs)

    # The step rate averages the physics time over a fifth of a simulated second, undefined until that much has run
    physics_time = RunningMean(window=round(0.2 / DT))
    for _ in range(n_steps):
        scene.step()
        physics_time.update(scene.timings["physics"])
        plot_values["step_rate"] = [1.0 / physics_time.value, args.n_envs / physics_time.value]
        plot_values["height"] = [boxes[-1].get_pos()[0, 2]]
    scene.stop_recording()

    gs.logger.info(f"Physics at {1.0 / physics_time.value:.1f} steps/s, recorded to ~<{args.output}>~.")


if __name__ == "__main__":
    main()
