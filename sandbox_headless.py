"""Run a single sample without rendering (headless mode).

Usage:
    pixi run python examples/sandbox_headless.py "Joints/Ragdoll" --steps 36000
    pixi run python examples/sandbox_headless.py "Demos/Text" -o text="hi there"
    pixi run python examples/sandbox_headless.py "Demos/Text" --gravity 0 0 --threads 1
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Resolve paths identically to sandbox.py
examples_dir = Path(__file__).resolve().parent
module_dir = examples_dir.parent / "src" / "module"

sys.path.insert(0, str(examples_dir))
if any((module_dir / "pyb2d3").glob("_pyb2d3*")):
    sys.path.insert(0, str(module_dir))

import pyb2d3 as b2d
import pyb2d3_samples  # noqa: F401  (registers all samples)
from pyb2d3_sandbox import registry, set_extra_options
from pyb2d3_sandbox.frontend_base import FrontendBase, FrontendBaseSettings, FrontendDebugDraw


@dataclass
class HeadlessSettings(FrontendBaseSettings):
    """Frontend settings for headless execution."""

    headless: bool = True
    max_steps: int = 3600


class HeadlessFrontend(FrontendBase):
    """Minimal frontend that runs the physics loop at max CPU speed without GUI."""

    Settings = HeadlessSettings

    def __init__(self, settings=None):
        super().__init__(settings or self.Settings())
        self.debug_draw = FrontendDebugDraw()

    def center_sample(self, sample=None, margin_px=10):
        pass

    def drag_camera(self, delta):
        pass

    def change_zoom(self, delta):
        pass

    def main_loop(self):
        self.ui_is_ready()
        for _ in range(self.settings.max_steps):
            if self.sample.is_done():
                break
            self.update_physics_single_step()
        self.sample.post_run()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample", help='sample key, e.g. "Games/Billiard"')
    parser.add_argument("--steps", type=int, default=3600, help="number of simulation steps")
    parser.add_argument("--hertz", type=int, default=60, help="physics update frequency (Hz)")
    parser.add_argument("--substeps", type=int, default=4, help="Box2D sub-steps per step")
    parser.add_argument("--gravity", type=float, nargs=2, default=None, metavar=("GX", "GY"), help="override gravity")
    parser.add_argument("--threads", type=int, default=None, help="number of worker threads (0 to disable)")
    parser.add_argument(
        "-o",
        "--option",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="extra option for the sample (repeatable)",
    )
    args = parser.parse_args()

    set_extra_options(dict(option.partition("=")[::2] for option in args.option))

    try:
        sample_cls = registry.get(args.sample).cls
    except KeyError:
        print(f"Error: Sample '{args.sample}' not found. Available samples:")
        for entry in registry:
            print(f"  {entry.key}")
        sys.exit(1)

    # Configure sample settings
    sample_settings = sample_cls.Settings()
    if args.gravity is not None:
        sample_settings.gravity = tuple(args.gravity)

    # Configure multithreading before World creation if --threads is specified
    orig_world = b2d.World
    if args.threads is not None:
        if args.threads <= 0:
            b2d.WITH_THREADING = False
        else:
            pool = b2d.ThreadPool(args.threads)
            b2d.World = lambda *a, **kw: orig_world(*a, **{**kw, "thread_pool": pool})

    # Run the simulation once in headless mode
    start_time = time.perf_counter()
    try:
        frontend = sample_cls.run(
            sample_settings=sample_settings,
            frontend_class=HeadlessFrontend,
            frontend_settings={
                "max_steps": args.steps,
                "hertz": args.hertz,
                "substeps": args.substeps,
            },
        )
    finally:
        b2d.World = orig_world

    elapsed = time.perf_counter() - start_time
    print(
        f"Finished '{args.sample}': {frontend.sample.world_iteration} steps "
        f"(sim_time={frontend.sample.world_time:.2f}s) in {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
