import argparse
import json
import logging
from pathlib import Path, PosixPath
from typing import cast

import apriltag
import cv2
import numpy as np

from config import DetectConfig, load_calibration
from utils import (
    CommonNamespace,
    add_common_arguments,
    iter_image_files,
    validate_arguments,
)

logger = logging.getLogger(__name__)

# Setup april tag detector
detector = apriltag.apriltag("tagStandard41h12", threads=4)


def detect_apriltag_cli():
    """Parse CLI arguments and delegate to run_detection with plain values."""
    parser = argparse.ArgumentParser(
        description="This command line tool allows to detect lines in pictures. It is recommended to use a dataset folder with all the images within the same folder as a file to finetune will be created inside of it."
    )
    add_common_arguments(
        parser,
        default_output="tfd_apriltag_output",
        object_name="AprilTag",
    )
    launch_arguments = parser.parse_args()
    launch_arguments = cast(CommonNamespace, cast(object, launch_arguments))
    validate_arguments(launch_arguments)

    input_path = Path(launch_arguments.input)
    config_dir = input_path if input_path.is_dir() else input_path.parent
    config = load_calibration(config_dir, create_if_missing=True)

    run_detection(
        input_path,
        Path(launch_arguments.output),
        launch_arguments.export_image,
        config,
    )


def run_detection(
    input_path: Path, output_path: Path, export: bool, config: DetectConfig
) -> None:
    """Run AprilTag detection over a single image or a directory of images.

    This is the entry point for callers that are not using the CLI.
    """
    logger.info(f"Staring program with input {input_path}")

    if not input_path.is_dir():
        detection = detect_apriltag(input_path, output_path, export, config)
        logger.debug(f"Detections : {detection}")
        return

    for image in iter_image_files(input_path):
        logger.info(f"Handling image {image}.")
        _ = detect_apriltag(image, output_path, export, config)


def detect_apriltag(
    image_path: Path, output_folder: Path, export: bool, config: DetectConfig
):
    loaded_image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    assert loaded_image is not None

    # todo pre process the image to have the most contrast for the april tag
    detections = detector.detect(loaded_image)  # type: ignore
    image_name = Path(image_path).name
    export_april_tag_to_json(Path(f"{output_folder}/{image_name}.json"), detections)

    if export:
        out_image = generate_result_image(image_path, detections, config)
        logger.debug(f"Exporting image to {output_folder}/{image_name}")
        assert cv2.imwrite(f"{output_folder}/{image_name}", out_image)

    return detections


def generate_result_image(
    input: PosixPath | Path | np.ndarray, detections, config: DetectConfig
):
    if type(input) is Path or type(input) is PosixPath:
        loaded_image = cv2.imread(input, cv2.IMREAD_COLOR)
        assert loaded_image is not None
    elif type(input) is np.ndarray:
        loaded_image = input
    else:
        raise TypeError(f"Invalid image, needs path or ndarray, got {type(input)}")

    overlay = loaded_image.copy()

    for detection in detections:
        corners = np.squeeze(detection["lb-rb-rt-lt"])
        for point in corners:
            x, y = int(point[0]), int(point[1])
            cv2.circle(
                overlay, (x, y), radius=10, color=config.overlay_color, thickness=-1
            )

    return overlay


def export_april_tag_to_json(output_path: Path, detections):
    detection_list = []
    for detection in detections:
        detection_list.append(
            [detection["id"], np.squeeze(detection["lb-rb-rt-lt"]).tolist()]
        )
    out_dict = {}
    out_dict["april_tags"] = detection_list

    with open(output_path, "w") as f:
        json.dump(out_dict, f, indent=2)
