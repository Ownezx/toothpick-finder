"""Run the complete toothpick-finder workflow inside one work folder.

Expected input images live in ``<workspace>/colmap_project/images``.
The pipeline creates all other directories and writes each stage's output
into its matching folder:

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

Run with ``python src/pipeline.py --workspace workspace`` (or the
``tf-run-pipeline`` console command after installing the package).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from colmap import initialize_colmap_project, run_incremental_mapping
from config import DetectConfig, load_calibration
from detect_apriltag import run_detection as run_apriltag_detection
from detect_toothpick import run_detection as run_toothpick_detection
from match_toothpicks import run_matching
from plot_toothpicks import run_show
from triangulate_apriltags import run_triangulation
from utils import find_model_path

LOG = logging.getLogger("toothpick_pipeline")


def run_pipeline(
    workspace: Path,
    config: DetectConfig,
    *,
    show_figure: bool = False,
    rebuild_colmap: bool = False,
    debug: bool = False,
) -> None:
    """Run COLMAP, both detections, both 3D stages, and the combined plot."""
    workspace = workspace.expanduser().resolve()

    project = workspace / "colmap_project"
    images = project / "images"
    apriltag_positions = workspace / "tf_apriltag_position"
    estimation_plot = workspace / "tf_estimation_plot"
    toothpick_positions = workspace / "tf_toothpick_position"
    apriltag_detections = workspace / "tfd_apriltag_output"
    toothpick_detections = workspace / "tfd_toothpick_output"

    # Prepare the exact folder layout requested. Existing images/database/models
    # are retained; output folders are reused rather than destructively cleared.
    _project, _database = initialize_colmap_project(project)
    for directory in (
        apriltag_positions,
        estimation_plot,
        toothpick_positions,
        apriltag_detections,
        toothpick_detections,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    if rebuild_colmap:
        LOG.info("Rebuilding COLMAP sparse reconstruction")
        run_incremental_mapping(project)
    else:
        try:
            model_path = find_model_path(project)
        except FileNotFoundError:
            LOG.info(
                "No sparse model found; running COLMAP feature extraction and mapping"
            )
            run_incremental_mapping(project)
        else:
            LOG.info("Using existing COLMAP model: %s", model_path)

    LOG.info("1/5: Detecting AprilTags")
    run_apriltag_detection(images, apriltag_detections, export=debug, config=config)

    LOG.info("2/5: Triangulating AprilTags and fitting the plane")
    run_triangulation(project, apriltag_detections, apriltag_positions, config)

    LOG.info("3/5: Detecting toothpicks")
    run_toothpick_detection(
        images,
        toothpick_detections,
        debug=debug,
        export=debug,
        show=False,
        config=config,
    )

    LOG.info("4/5: Matching toothpicks in 3D")
    run_matching(
        project,
        toothpick_detections,
        apriltag_positions,
        toothpick_positions,
        config,
    )

    LOG.info("5/5: Creating the combined estimation plot")
    run_show(
        project,
        toothpick_positions,
        apriltag_positions,
        estimation_plot,
        show_figure,
        config,
    )

    LOG.info("Pipeline complete. Results are in %s", workspace)


def pipeline_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Run all toothpick-finder processing stages in one work folder."
    )
    parser.add_argument(
        "-w",
        "--workspace",
        type=Path,
        default=Path("workspace"),
        help="Root folder for inputs, calibration, and all outputs (default: workspace).",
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
    # One shared configuration is loaded at the CLI boundary and passed to
    # every stage. The file is stored at the workspace root.
    config = load_calibration(workspace, create_if_missing=True)
    run_pipeline(
        workspace,
        config,
        show_figure=args.show_figure,
        rebuild_colmap=args.rebuild_colmap,
        debug=args.debug,
    )
