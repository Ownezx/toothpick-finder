"""Run the toothpick-finder workflow inside one work folder.

Expected input images live in ``<workspace>/colmap_project/images``. The
pipeline creates the output directories and writes each stage's output into
its matching folder. By default every stage runs; use ``--step`` to run only
one stage while debugging.

    workspace/
    ├── colmap_project/
    │   ├── database.db
    │   ├── images/
    │   └── sparse/
    │       ├── 0/
    │       └── project.ini
    ├── tf_apriltag_position/
    ├── tf_estimation_plot/
    ├── tf_toothpick_position/
    ├── tfd_apriltag_output/
    ├── tfd_toothpick_output/
    └── calibration.json

Examples:
    python src/pipeline.py --workspace workspace
    python src/pipeline.py --workspace workspace --step detect-apriltag
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Literal

from colmap import initialize_colmap_project, run_incremental_mapping
from config import DetectConfig, load_calibration
from detect_apriltag import run_detection as run_apriltag_detection
from detect_toothpick import run_detection as run_toothpick_detection
from match_toothpicks import run_matching
from plot_toothpicks import run_show
from triangulate_apriltags import run_triangulation
from utils import find_model_path

LOG = logging.getLogger("toothpick_pipeline")

PipelineStep = Literal[
    "colmap",
    "detect-apriltag",
    "triangulate-apriltag",
    "detect-toothpick",
    "match-toothpicks",
    "plot",
]
PIPELINE_STEPS: tuple[PipelineStep, ...] = (
    "colmap",
    "detect-apriltag",
    "triangulate-apriltag",
    "detect-toothpick",
    "match-toothpicks",
    "plot",
)


def _run_colmap(project: Path, *, rebuild: bool) -> None:
    """Ensure a COLMAP sparse model exists, rebuilding it when requested."""
    if rebuild:
        LOG.info("Rebuilding COLMAP sparse reconstruction")
        run_incremental_mapping(project)
        return

    try:
        model_path = find_model_path(project)
    except FileNotFoundError:
        LOG.info("No sparse model found; running COLMAP feature extraction and mapping")
        run_incremental_mapping(project)
    else:
        LOG.info("Using existing COLMAP model: %s", model_path)


def run_pipeline(
    workspace: Path,
    config: DetectConfig,
    *,
    step: PipelineStep | None = None,
    show_figure: bool = False,
    rebuild_colmap: bool = False,
    debug: bool = False,
) -> None:
    """Run all stages, or only ``step`` when one is selected.

    Workspace initialization and output-directory creation always happen.
    When a single step is selected, its prerequisites must already exist;
    earlier processing stages are deliberately not run automatically.
    """
    if step is not None and step not in PIPELINE_STEPS:
        valid_steps = ", ".join(PIPELINE_STEPS)
        raise ValueError(
            f"Unknown pipeline step {step!r}. Choose one of: {valid_steps}"
        )

    workspace = workspace.expanduser().resolve()

    project = workspace / "colmap_project"
    images = project / "images"
    apriltag_positions = workspace / "tf_apriltag_position"
    estimation_plot = workspace / "tf_estimation_plot"
    toothpick_positions = workspace / "tf_toothpick_position"
    apriltag_detections = workspace / "tfd_apriltag_output"
    toothpick_detections = workspace / "tfd_toothpick_output"

    # Keep existing inputs and results. Initialization only prepares the
    # project structure; COLMAP mapping runs only in the COLMAP stage.
    initialize_colmap_project(project)
    for directory in (
        apriltag_positions,
        estimation_plot,
        toothpick_positions,
        apriltag_detections,
        toothpick_detections,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    run_all = step is None
    if run_all or step == "colmap":
        LOG.info("COLMAP: extracting features and creating/reusing the sparse model")
        _run_colmap(project, rebuild=rebuild_colmap)

    if run_all or step == "detect-apriltag":
        LOG.info("AprilTag detection")
        run_apriltag_detection(images, apriltag_detections, export=debug, config=config)

    if run_all or step == "triangulate-apriltag":
        LOG.info("AprilTag triangulation and plane fitting")
        run_triangulation(project, apriltag_detections, apriltag_positions, config)

    if run_all or step == "detect-toothpick":
        LOG.info("Toothpick detection")
        run_toothpick_detection(
            images,
            toothpick_detections,
            debug=False,
            export=debug,
            show=False,
            config=config,
        )

    if run_all or step == "match-toothpicks":
        LOG.info("3D toothpick matching")
        run_matching(
            project,
            toothpick_detections,
            apriltag_positions,
            toothpick_positions,
            config,
        )

    if run_all or step == "plot":
        LOG.info("Creating the combined estimation plot")
        run_show(
            project,
            toothpick_positions,
            apriltag_positions,
            estimation_plot,
            show_figure,
            config,
        )

    if run_all:
        LOG.info("Pipeline complete. Results are in %s", workspace)
    else:
        LOG.info("Pipeline step '%s' complete. Results are in %s", step, workspace)


def pipeline_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Run the toothpick-finder workflow in one work folder."
    )
    parser.add_argument(
        "-w",
        "--workspace",
        type=Path,
        default=Path("workspace"),
        help="Root folder for inputs, calibration, and outputs (default: workspace).",
    )
    parser.add_argument(
        "--step",
        choices=PIPELINE_STEPS,
        default=None,
        help=(
            "Run only this stage. Omit to run the complete pipeline. "
            "For non-COLMAP stages, the required previous outputs must already exist."
        ),
    )
    parser.add_argument(
        "-s",
        "--show-figure",
        action="store_true",
        help="Display the final 3D plot interactively.",
    )
    parser.add_argument(
        "--rebuild-colmap",
        action="store_true",
        help="Rerun COLMAP even when a sparse model already exists.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging."
    )
    parser.add_argument(
        "-d", "--debug", action="store_true", help="Enable debug exports."
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    workspace: Path = args.workspace.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    # Load calibration once at the CLI boundary and share it with the stages.
    config = load_calibration(workspace, create_if_missing=True)
    run_pipeline(
        workspace,
        config,
        step=args.step,
        show_figure=args.show_figure,
        rebuild_colmap=args.rebuild_colmap,
        debug=args.debug,
    )


if __name__ == "__main__":
    pipeline_cli()
