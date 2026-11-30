"""Configuration loading for the toothpick detector and AprilTag triangulation."""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np

logger = logging.getLogger(__name__)

CALIBRATION_FILENAME = "calibration.json"


@dataclass(slots=True)
class DetectConfig:
    """Configuration parameters for detection and 3D triangulation."""

    line_width: int = 7
    """Width of the morphological opening kernel (pixels); rejects features
    thinner than the expected toothpick line width."""

    rho: int = 6
    """Hough accumulator distance resolution (pixels)."""

    theta: float = np.pi / 180
    """Hough accumulator angular resolution (radians)."""

    threshold: int = 200
    """Minimum number of votes in the Hough accumulator to accept a line."""

    minLineLength: int = 100
    """Minimum accepted segment length (pixels)."""

    maxLineGap: int = 10
    """Maximum allowed gap between pixels on the same line (pixels)."""

    overlay_color: tuple[int, int, int] = (255, 0, 255)
    """BGR colour used when drawing detected lines on the overlay image."""

    overlay_alpha: float = 1.0
    """Blend weight for the overlay (0.0 = original, 1.0 = fully drawn lines)."""

    low_HSV_blacklist: tuple[int, int, int] = (35, 40, 40)
    """Lower HSV bound of hues to remove from the image (e.g. vegetation).
    OpenCV ranges: H in [0, 179], S and V in [0, 255]."""

    high_HSV_blacklist: tuple[int, int, int] = (90, 255, 255)
    """Upper HSV bound of hues to remove from the image."""

    low_HSV_whitelist: tuple[int, int, int] = (100, 140, 60)
    """Lower HSV bound of hues to keep (the toothpick colour)."""

    high_HSV_whitelist: tuple[int, int, int] = (150, 255, 255)
    """Upper HSV bound of hues to keep."""

    toothpick_2d_merge_max_angle_deg: float = 10.0
    """Maximum orientation difference (degrees) between 2D toothpick
    detections that may be merged."""

    toothpick_2d_merge_max_distance_px: float = 50.0
    """Maximum perpendicular separation (pixels) between 2D toothpick
    detections that may be merged. Merged endpoints are refitted by PCA."""

    # --- AprilTag 3D triangulation ---
    tag_min_views: int = 2
    """Minimum number of camera views required to triangulate an AprilTag
    corner."""

    rms_tolerance: float = 8.0
    """Maximum corner reprojection RMS (pixels) before dropping a view
    during AprilTag triangulation."""

    tag_size_cm: float = 4.0
    """Known physical AprilTag side length (cm). Used to recover the absolute
    scale of the COLMAP reconstruction (cm per COLMAP unit)."""

    # --- Toothpick 3D line matching ---
    toothpick_min_views: int = 4
    """Minimum number of distinct camera views required to accept a matched
    3D toothpick line."""

    pixel_tolerance: float = 25.0
    """Maximum endpoint-to-line distance (pixels) when matching 2D toothpick
    detections across views."""

    toothpick_max_hypotheses: int = 50_000
    """Upper bound on the number of observation pairs tested as 3D line
    hypotheses; caps runtime for large detection sets."""

    toothpick_min_image_overlap_percent: float = 10.0
    """Minimum percentage of the smaller image's triangulated COLMAP 3D points
    that must also be observed in the other image for the image pair to be
    considered. Set to 0 to disable the percentage condition."""

    toothpick_min_shared_points: int = 20
    """Minimum number of shared triangulated COLMAP 3D points required between
    an image pair before testing toothpick observations from that pair."""

    toothpick_merge_distance_cm: float = 0.4
    """Merge matched toothpick lines whose intersections with the AprilTag
    plane are within this distance in centimetres. Set to 0 to disable merging.
    Requires a valid AprilTag plane and metric scale."""

    # --- 3D plot display ---
    toothpick_length_cm: float = 10.0
    """Physical length drawn for each toothpick in the combined 3D plot (cm).
    Only applied when a metric scale is available from AprilTag triangulation;
    otherwise a scene-relative fallback is used."""


DEFAULT_CONFIG = DetectConfig()


def _validate_and_merge(data: dict[str, Any]) -> DetectConfig:
    """
    Merge a JSON dictionary with defaults and validate keys and types.
    """

    defaults = asdict(DEFAULT_CONFIG)

    unknown = set(data) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")

    merged = defaults | data

    validated: dict[str, Any] = {}

    # Resolve string annotations produced by `from __future__ import annotations`
    # back to actual types (int, float, tuple[int, int, int], ...).
    resolved_types = get_type_hints(DetectConfig)

    for field in fields(DetectConfig):
        value = merged[field.name]
        expected = resolved_types[field.name]

        # Handle tuple fields stored as JSON lists.
        if expected == tuple[int, int, int]:
            if not isinstance(value, (list, tuple)) or len(value) != 3:
                raise TypeError(f"{field.name!r} must contain exactly three integers.")
            value = tuple(int(v) for v in value)

        elif expected == int:
            if not isinstance(value, int):
                raise TypeError(f"{field.name!r} must be an integer.")

        elif expected == float:
            if not isinstance(value, (int, float)):
                raise TypeError(f"{field.name!r} must be a float.")
            value = float(value)

        else:
            raise ValueError(f"Unhandled config field type for {field.name!r}")

        if (
            field.name == "toothpick_min_image_overlap_percent"
            and not 0.0 <= value <= 100.0
        ):
            raise ValueError(
                "'toothpick_min_image_overlap_percent' must be between 0 and 100."
            )
        if field.name == "toothpick_min_shared_points" and value < 1:
            raise ValueError("'toothpick_min_shared_points' must be at least 1.")
        if field.name == "toothpick_merge_distance_cm":
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    "'toothpick_merge_distance_cm' must be finite and non-negative."
                )
        if field.name == "toothpick_2d_merge_max_angle_deg":
            if not np.isfinite(value) or not 0.0 <= value <= 90.0:
                raise ValueError(
                    "'toothpick_2d_merge_max_angle_deg' must be between 0 and 90."
                )
        if field.name == "toothpick_2d_merge_max_distance_px":
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    "'toothpick_2d_merge_max_distance_px' must be finite and "
                    "non-negative."
                )

        validated[field.name] = value

    return DetectConfig(**validated)


def load_calibration(
    workspace_path: Path,
    create_if_missing: bool = True,
) -> DetectConfig:
    """
    Load the calibration configuration.

    If the calibration file does not exist and `create_if_missing`
    is True, a new one is written using the default configuration.
    """

    config_path = workspace_path / CALIBRATION_FILENAME

    try:
        with config_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

    except FileNotFoundError:
        if not create_if_missing:
            raise FileNotFoundError(
                f"Calibration file not found: {config_path}"
            ) from None

        config = copy.deepcopy(DEFAULT_CONFIG)

        with config_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(config), f, indent=4)

        logger.info(
            "Created default calibration file at %s",
            config_path,
        )

        return config

    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in calibration file: {config_path}") from exc

    config = _validate_and_merge(raw)

    # Persist newly introduced settings and normalize legacy field names.
    missing_fields = set(asdict(DEFAULT_CONFIG)) - set(raw)
    if missing_fields:
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(config), f, indent=4)
        updated_fields = sorted(missing_fields)
        logger.info(
            "Updated calibration file with current settings: %s",
            ", ".join(updated_fields),
        )

    return config
