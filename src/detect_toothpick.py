import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from config import DetectConfig, load_calibration
from line_merging import merge_hough_lines
from utils import (
    CommonNamespace,
    add_common_arguments,
    iter_image_files,
    validate_arguments,
)


@dataclass
class ToothpickNamespace(CommonNamespace):
    debug: bool


logger = logging.getLogger(__name__)


def detect_toothpick_cli():
    """Parse CLI arguments and delegate to run_detection with plain values."""
    parser = argparse.ArgumentParser(
        description="This command line tool allows to detect lines in pictures. It is recommended to use a dataset folder with all the images within the same folder as a file to finetune will be created inside of it."
    )
    add_common_arguments(
        parser,
        default_output="tfd_toothpick_output",
        object_name="toothpick",
    )
    _ = parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="Export additional intermediate images.",
    )
    launch_arguments = parser.parse_args()
    launch_arguments = cast(ToothpickNamespace, cast(object, launch_arguments))
    validate_arguments(launch_arguments)

    input_path = Path(launch_arguments.input)
    config_dir = input_path if input_path.is_dir() else input_path.parent
    config = load_calibration(config_dir, create_if_missing=True)

    run_detection(
        input_path,
        Path(launch_arguments.output),
        launch_arguments.debug,
        launch_arguments.export_image,
        launch_arguments.show_images,
        config,
    )


def run_detection(
    input_path: Path,
    output_path: Path,
    debug: bool,
    export: bool,
    show: bool,
    config: DetectConfig,
) -> None:
    """Run toothpick detection over a single image or a directory of images.

    This is the entry point for callers that are not using the CLI.
    """
    logger.info(f"Staring program with input {input_path}")

    if not input_path.is_dir():
        handle_image(
            str(input_path),
            str(output_path),
            debug,
            export,
            show,
            config,
        )
        return

    for image in iter_image_files(input_path):
        logger.info(f"Handling image {image}.")
        handle_image(
            str(image),
            str(output_path),
            debug,
            export,
            show,
            config,
        )


def handle_image(
    image_path: str,
    output_folder: str,
    debug: bool,
    export: bool,
    show: bool,
    config: DetectConfig,
):
    lines = detect_lines(image_path, output_folder, debug, config)

    image_name = Path(image_path).name
    export_lines_to_json(f"{output_folder}/{image_name}.json", lines)

    if not export and not show:
        return

    out_image = generate_result_image(
        image_path,
        lines,
        config,
    )

    if export:
        logger.debug(f"Exporting image to {output_folder}/{image_name}")
        assert cv2.imwrite(f"{output_folder}/{image_name}", out_image)

    if show:
        show_result(out_image)


def detect_lines(
    image_path: str, output_folder: str, debug: bool, config: DetectConfig
) -> list[list[int]]:

    # Load the image
    loaded_image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    assert loaded_image is not None

    # Remove selected hues
    hsv = cv2.cvtColor(loaded_image, cv2.COLOR_BGR2HSV)

    blacklist_mask = cv2.inRange(
        hsv,
        np.array(config.low_HSV_blacklist),
        np.array(config.high_HSV_blacklist),
    )
    blacklist_mask = cv2.bitwise_not(blacklist_mask)
    blacklist_image = cv2.bitwise_and(loaded_image, loaded_image, mask=blacklist_mask)

    # Conserve only selected hues
    whitelist_mask = cv2.inRange(
        hsv,
        np.array(config.low_HSV_whitelist),
        np.array(config.high_HSV_whitelist),
    )
    whitelist_image = cv2.bitwise_and(loaded_image, loaded_image, mask=whitelist_mask)

    masked_image = cv2.bitwise_and(whitelist_image, blacklist_image)

    # Create a binary image: 0 if below ceil, 1 if >= ceil
    binary_image = np.any(masked_image != 0, axis=2).astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (config.line_width, config.line_width)
    )
    binary_image_erroded = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)

    if debug:
        image_name = Path(image_path).stem
        logger.debug(f"Exporting image to {output_folder}/{image_name}")
        assert cv2.imwrite(f"{output_folder}/{image_name}_mask1.png", blacklist_image)
        assert cv2.imwrite(f"{output_folder}/{image_name}_mask2.png", whitelist_image)
        assert cv2.imwrite(f"{output_folder}/{image_name}_mask3.png", masked_image)
        assert cv2.imwrite(
            f"{output_folder}/{image_name}_ceil_errode.png", binary_image_erroded * 255
        )
        assert cv2.imwrite(f"{output_folder}/{image_name}_original.jpg", loaded_image)

    # Detect lines using Probabilistic Hough Transform
    lines = cv2.HoughLinesP(
        binary_image_erroded,
        rho=config.rho,
        theta=config.theta,
        threshold=config.threshold,
        minLineLength=config.minLineLength,
        maxLineGap=config.maxLineGap,
    )

    if lines is None:
        return []

    segments = [np.asarray(line[0], dtype=float).reshape(2, 2) for line in lines]
    merged_lines = merge_hough_lines(
        segments,
        max_angle_deg=config.toothpick_2d_merge_max_angle_deg,
        max_distance_px=config.toothpick_2d_merge_max_distance_px,
        max_gap_px=config.toothpick_2d_merge_max_gap_px,
    )
    if len(merged_lines) < len(segments):
        logger.info(
            "Merged %d Hough segments into %d fitted toothpick lines "
            "(maximum angle %.2f degrees, maximum separation %.2f px, "
            "maximum gap %.2f px)",
            len(segments),
            len(merged_lines),
            config.toothpick_2d_merge_max_angle_deg,
            config.toothpick_2d_merge_max_distance_px,
            config.toothpick_2d_merge_max_gap_px,
        )
    return merged_lines


def generate_result_image(input: str | np.ndarray, lines: list[list[int]], config):
    if type(input) is str:
        loaded_image = cv2.imread(input, cv2.IMREAD_COLOR)
        assert loaded_image is not None
    elif type(input) is NDArray:
        loaded_image = input
    else:
        raise TypeError("Invalid image, needs path or ndarray")

    overlay = loaded_image.copy()
    # Draw detected lines
    if lines is not None:
        for x1, y1, x2, y2 in lines[:]:
            cv2.line(overlay, (x1, y1), (x2, y2), config.overlay_color, 10)
    return cv2.addWeighted(
        overlay,
        config.overlay_alpha,
        loaded_image,
        1 - config.overlay_alpha,
        0,
    )


def show_result(input: str | np.ndarray):
    if type(input) is str:
        loaded_image = cv2.imread(input, cv2.IMREAD_COLOR)
        assert loaded_image is not None
    elif type(input) is np.ndarray:
        loaded_image = input
    else:
        raise TypeError("Invalid image, needs path or ndarray")

    cv2.imshow("Detected Toothpicks", loaded_image)
    _ = cv2.waitKey(0)
    cv2.destroyAllWindows()


def export_lines_to_json(output_path: str, lines):
    out = {}
    out["lines"] = lines
    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)
