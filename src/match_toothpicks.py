"""Match 2D toothpick detections across COLMAP images and fit 3D infinite lines.

Run: tf-match-toothpicks -p colmap_project -d tfd_toothpick_output

Each detection file is named <image-filename>.json and contains:
    {"lines": [[x1, y1, x2, y2], ...]}

Output 3D lines are infinite; 2D segment endpoints are observations only.
Matched lines with nearby intersections on the metric AprilTag plane can be
merged using ``toothpick_merge_distance_cm`` in calibration.json.

If the AprilTag plane result is available (default: tf_apriltag_position/
apriltag_3d.json), each toothpick's intersection with that plane is also
computed and reported as the physical "base" of the toothpick.

Matching parameters come from calibration.json in the detections directory
(created with defaults on first run). Candidate image pairs are prefiltered by
their shared triangulated COLMAP 3D points before toothpick-line hypotheses are
generated. Results are written to JSON; use tf-show-estimation for the
combined 3D plot.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pycolmap
from numba import njit, prange
from scipy.linalg import lstsq as sp_lstsq
from scipy.linalg import svd as sp_svd
from scipy.spatial import cKDTree

from config import DetectConfig, load_calibration
from utils import PYCOLMAP_ERRORS, find_model_path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LOG = logging.getLogger("match_toothpick")

JSON_SUFFIX = ".json"

# Camera models with purely linear projection (no distortion) -> fast path.
PINHOLE_MODELS = frozenset({"PINHOLE", "SIMPLE_PINHOLE"})

# AprilTag plane lookup (matches tf-triangulate-apriltags default output).
DEFAULT_PLANE_DIR = "tf_apriltag_position"
APRILTAG_PLANE_FILENAME = "apriltag_3d.json"

# Numerical tolerances
EPS_UNIT = 1e-12
EPS_SEGMENT = 1e-6
EPS_CAM_DEPTH = 1e-8
EPS_DIRECTION = 1e-10
EPS_PARALLEL_SIN = float(np.sin(np.deg2rad(2.0)))
PLANE_PARALLEL_TOL = 1e-6  # |n . d| below this -> line parallel to plane

# 3D-line projection sampling (avoids fixed world-unit offsets in COLMAP scale)
LINE_MIN_OFFSET = 0.1
LINE_OFFSET_FRACTION = 0.1
LINE_SAMPLE_FRACTION = 0.25
LINE_SAMPLE_MIN = 0.01

# Diagnostic example caps
MAX_PROBLEM_EXAMPLES = 10
MAX_MISSING_EXAMPLES = 5


@dataclass
class Observation:
    image_name: str
    line_index: int
    segment: np.ndarray
    center: np.ndarray
    normal: np.ndarray
    camera: object
    rotation: np.ndarray
    translation: np.ndarray


@dataclass
class Hypothesis:
    point: np.ndarray
    direction: np.ndarray
    inliers: list[int]
    score: float


@dataclass
class PreparedObservations:
    """Observation arrays flattened for vectorized batch evaluation."""

    R_all: np.ndarray
    t_all: np.ndarray
    p0_all: np.ndarray
    p1_all: np.ndarray
    image_ids: np.ndarray
    image_names: list[str]
    cameras: list
    pinhole_ok: bool
    fx: np.ndarray | None
    fy: np.ndarray | None
    cx: np.ndarray | None
    cy: np.ndarray | None
    # Camera parameters stored once per image. The observation arrays above
    # still have one row per segment; these avoid repeating camera projection
    # work for every segment from the same image.
    R_images: np.ndarray
    t_images: np.ndarray
    fx_images: np.ndarray | None
    fy_images: np.ndarray | None
    cx_images: np.ndarray | None
    cy_images: np.ndarray | None
    n: int


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < EPS_UNIT:
        raise ValueError("Degenerate or non-finite vector")
    return v / n


def _camera_ray(camera, xy: np.ndarray) -> np.ndarray:
    """Project pixel to a unit 3D camera ray."""
    pixel = np.asarray(xy, dtype=float).reshape(2)
    normalized = camera.cam_from_img(pixel.tolist())
    if normalized is None:
        raise ValueError(f"cam_from_img returned None for pixel {pixel.tolist()}")

    coords = np.asarray(normalized, dtype=float).reshape(-1)
    if coords.size == 2:
        ray = np.array([coords[0], coords[1], 1.0], dtype=float)
    elif coords.size == 3:
        ray = coords
    else:
        raise ValueError(
            "Unexpected cam_from_img output. "
            f"Expected 2 or 3 coordinates, got {coords.size}. Value: {coords}"
        )

    if not np.all(np.isfinite(ray)):
        raise ValueError(f"Non-finite camera ray returned: {ray}")
    return _unit(ray)


def _resolve_detection_json(detections_dir: Path, image_name: str) -> Path | None:
    """Resolve a detector JSON by full COLMAP name, then by basename."""
    candidates = (
        detections_dir / f"{image_name}{JSON_SUFFIX}",
        detections_dir / f"{Path(image_name).name}{JSON_SUFFIX}",
    )
    return next((c for c in candidates if c.is_file()), None)


def load_plane(plane_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Load AprilTag fitted plane (centroid, unit normal) from JSON, or None."""
    path = plane_dir / APRILTAG_PLANE_FILENAME
    if not path.is_file():
        LOG.warning("AprilTag plane file not found at %s", path)
        return None

    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        LOG.warning("Cannot read plane file %s: %s", path, exc)
        return None

    plane = payload.get("plane")
    if plane is None:
        LOG.warning("No 'plane' entry in %s (AprilTag fit may have failed).", path)
        return None

    try:
        centroid = np.asarray(plane["centroid"], dtype=float).reshape(3)
        normal = np.asarray(plane["normal"], dtype=float).reshape(3)
    except (KeyError, TypeError, ValueError) as exc:
        LOG.warning("Malformed plane entry in %s: %s", path, exc)
        return None

    n = np.linalg.norm(normal)
    if not np.isfinite(n) or n < EPS_UNIT:
        LOG.warning("Degenerate plane normal in %s", path)
        return None
    if not np.all(np.isfinite(centroid)):
        LOG.warning("Non-finite plane centroid in %s", path)
        return None

    return centroid, normal / n


def load_metric_scale(plane_dir: Path) -> float | None:
    """Load centimetres per COLMAP unit from the AprilTag triangulation JSON."""
    path = plane_dir / APRILTAG_PLANE_FILENAME
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        LOG.warning("Cannot read AprilTag scale from %s: %s", path, exc)
        return None

    if not isinstance(payload, dict):
        LOG.warning("Invalid AprilTag result format in %s", path)
        return None

    scale = payload.get("scale")
    if not isinstance(scale, dict):
        LOG.warning("No metric scale entry found in %s", path)
        return None

    try:
        cm_per_colmap_unit = float(scale["cm_per_colmap_unit"])
    except (KeyError, TypeError, ValueError) as exc:
        LOG.warning("Malformed metric scale in %s: %s", path, exc)
        return None

    if not np.isfinite(cm_per_colmap_unit) or cm_per_colmap_unit <= 0.0:
        LOG.warning("Invalid cm_per_colmap_unit in %s", path)
        return None
    return cm_per_colmap_unit


def line_plane_intersection(
    point: np.ndarray,
    direction: np.ndarray,
    plane_centroid: np.ndarray,
    plane_normal: np.ndarray,
) -> tuple[np.ndarray, float] | None:
    """Intersect an infinite 3D line with a plane.

    Returns (intersection_point, t) where the intersection is
    `point + t * direction`, or None if the line is parallel to the plane.
    """
    denom = float(np.dot(plane_normal, direction))
    if abs(denom) < PLANE_PARALLEL_TOL:
        return None
    t = float(np.dot(plane_normal, plane_centroid - point)) / denom
    if not np.isfinite(t):
        return None
    return point + t * direction, t


def _find_candidate_image_pairs(
    reconstruction: pycolmap.Reconstruction,
    min_overlap_percent: float,
    min_shared_points: int,
) -> dict[tuple[str, str], tuple[int, float]]:
    """Find pairs sharing enough triangulated COLMAP 3D points.

    The overlap percentage is shared 3D points divided by the smaller of the
    two images' triangulated 3D-point counts (the overlap coefficient).
    """
    image_names = {
        int(image_id): image.name for image_id, image in reconstruction.images.items()
    }

    points_per_image: Counter[int] = Counter()
    shared_points_per_pair: Counter[tuple[int, int]] = Counter()

    # Each 3D track contributes one point to each image in which it is seen.
    # Enumerating only co-observations avoids testing image pairs with no
    # reconstructed scene overlap.
    for point3d in reconstruction.points3D.values():
        tracked_image_ids = sorted(
            {
                int(element.image_id)
                for element in point3d.track.elements
                if int(element.image_id) in image_names
            }
        )
        points_per_image.update(tracked_image_ids)
        shared_points_per_pair.update(combinations(tracked_image_ids, 2))

    candidate_pairs: dict[tuple[str, str], tuple[int, float]] = {}
    for (image_id_a, image_id_b), shared_count in shared_points_per_pair.items():
        smaller_image_count = min(
            points_per_image[image_id_a], points_per_image[image_id_b]
        )
        if smaller_image_count == 0 or shared_count < min_shared_points:
            continue

        overlap_percent = 100.0 * shared_count / smaller_image_count
        if overlap_percent < min_overlap_percent:
            continue

        pair_key = tuple(sorted((image_names[image_id_a], image_names[image_id_b])))
        candidate_pairs[pair_key] = (int(shared_count), float(overlap_percent))

    return candidate_pairs


def load_observations(
    project: Path,
    detections_dir: Path,
    min_image_overlap_percent: float = 5.0,
    min_shared_points: int = 20,
) -> tuple[
    list[Observation],
    np.ndarray,
    dict[tuple[str, str], tuple[int, float]],
]:

    if not detections_dir.is_dir():
        raise FileNotFoundError(
            f"Detection directory does not exist: {detections_dir.resolve()}"
        )

    model_path = find_model_path(project)
    LOG.info("Loading COLMAP model: %s", model_path.resolve())
    reconstruction = pycolmap.Reconstruction(str(model_path))

    candidate_image_pairs = _find_candidate_image_pairs(
        reconstruction,
        min_overlap_percent=min_image_overlap_percent,
        min_shared_points=min_shared_points,
    )
    LOG.info(
        "COLMAP overlap filter kept %d image pairs (minimum %.1f%% overlap "
        "and %d shared 3D points)",
        len(candidate_image_pairs),
        min_image_overlap_percent,
        min_shared_points,
    )
    if not candidate_image_pairs:
        LOG.warning(
            "No image pairs passed the COLMAP overlap filter. Lower "
            "toothpick_min_image_overlap_percent or toothpick_min_shared_points "
            "in calibration.json if this is too restrictive."
        )

    observations: list[Observation] = []
    camera_centers: list[np.ndarray] = []

    counts = {
        "registered_images": 0,
        "matched_json": 0,
        "missing_json": 0,
        "json_errors": 0,
        "empty_json": 0,
        "invalid_segments": 0,
        "invalid_rays": 0,
    }

    missing_examples = []
    problem_examples = []

    for image in reconstruction.images.values():
        counts["registered_images"] += 1
        name = image.name

        camera: object | None = None
        R: np.ndarray | None = None
        t: np.ndarray | None = None
        center: np.ndarray | None = None
        pose_error: Exception | None = None
        try:
            camera = reconstruction.cameras[image.camera_id]
            cam_from_world = image.cam_from_world()
            R = np.asarray(cam_from_world.rotation.matrix(), dtype=float)
            t = np.asarray(cam_from_world.translation, dtype=float).reshape(3)

            if (
                R.shape != (3, 3)
                or not np.all(np.isfinite(R))
                or not np.all(np.isfinite(t))
            ):
                raise ValueError("Non-finite or malformed COLMAP camera pose")

            # COLMAP: X_cam = R * X_world + t  =>  center = -R.T @ t
            center = -R.T @ t
            if not np.all(np.isfinite(center)):
                raise ValueError("Computed camera centre is non-finite")
            camera_centers.append(center)
        except (KeyError, *PYCOLMAP_ERRORS, np.linalg.LinAlgError) as exc:
            pose_error = exc
            if len(problem_examples) < MAX_PROBLEM_EXAMPLES:
                problem_examples.append(
                    f"{name}: could not read COLMAP camera pose "
                    f"({type(exc).__name__}: {exc})"
                )

        json_path = _resolve_detection_json(detections_dir, name)
        if json_path is None:
            counts["missing_json"] += 1
            if len(missing_examples) < MAX_MISSING_EXAMPLES:
                missing_examples.append(name)
            continue

        counts["matched_json"] += 1

        try:
            payload = json.loads(json_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            counts["json_errors"] += 1
            if len(problem_examples) < MAX_PROBLEM_EXAMPLES:
                problem_examples.append(f"{json_path.name}: cannot read JSON ({exc})")
            continue

        if not isinstance(payload, dict) or not isinstance(payload.get("lines"), list):
            counts["json_errors"] += 1
            if len(problem_examples) < MAX_PROBLEM_EXAMPLES:
                problem_examples.append(
                    f"{json_path.name}: expected a JSON object "
                    "containing a 'lines' array"
                )
            continue

        raw_lines = payload["lines"]
        if not raw_lines:
            counts["empty_json"] += 1
            continue

        # Explicitly narrow the nullable values populated while reading the pose.
        # A failed pose must never leak into an Observation instance.
        if (
            pose_error is not None
            or camera is None
            or R is None
            or t is None
            or center is None
        ):
            counts["invalid_rays"] += len(raw_lines)
            continue

        for line_idx, raw in enumerate(raw_lines):
            try:
                segment = np.asarray(raw, dtype=float).reshape(2, 2)
                if not np.all(np.isfinite(segment)):
                    raise ValueError("Segment contains NaN or infinity")
                if np.linalg.norm(segment[1] - segment[0]) < EPS_SEGMENT:
                    raise ValueError("Segment endpoints are identical")
            except (TypeError, ValueError) as exc:
                counts["invalid_segments"] += 1
                if len(problem_examples) < MAX_PROBLEM_EXAMPLES:
                    problem_examples.append(
                        f"{json_path.name}, line {line_idx}: "
                        f"invalid segment ({exc}); expected [x1, y1, x2, y2]"
                    )
                continue

            try:
                ray1_cam = _camera_ray(camera, segment[0])
                ray2_cam = _camera_ray(camera, segment[1])

                # R maps world->camera, so R.T maps camera->world.
                ray1_world = R.T @ ray1_cam
                ray2_world = R.T @ ray2_cam

                normal = _unit(np.cross(ray1_world, ray2_world))
                if not np.all(np.isfinite(normal)):
                    raise ValueError("Interpretation plane normal is not finite")
            except (*PYCOLMAP_ERRORS, np.linalg.LinAlgError) as exc:
                counts["invalid_rays"] += 1
                if len(problem_examples) < MAX_PROBLEM_EXAMPLES:
                    problem_examples.append(
                        f"{json_path.name}, line {line_idx}: "
                        "cannot back-project endpoints into a valid "
                        f"interpretation plane "
                        f"({type(exc).__name__}: {exc}); "
                        f"pixels={segment.tolist()}, camera_id={image.camera_id}"
                    )
                continue

            observations.append(
                Observation(name, line_idx, segment, center, normal, camera, R, t)
            )

    LOG.info(
        "Detection loading: %d registered COLMAP images, "
        "%d matching JSON files, "
        "%d missing JSON files, "
        "%d empty JSON files, "
        "%d malformed JSON files, "
        "%d invalid segments, "
        "%d invalid back-projections, "
        "%d usable 2D segments, %d valid camera centres",
        counts["registered_images"],
        counts["matched_json"],
        counts["missing_json"],
        counts["empty_json"],
        counts["json_errors"],
        counts["invalid_segments"],
        counts["invalid_rays"],
        len(observations),
        len(camera_centers),
    )

    if missing_examples:
        LOG.warning(
            "Examples of registered images without JSON: %s",
            ", ".join(missing_examples),
        )
    for example in problem_examples:
        LOG.warning("Detection loading detail: %s", example)

    if not observations:
        all_json = sorted(detections_dir.glob(f"*{JSON_SUFFIX}"))
        registered_names = [image.name for image in reconstruction.images.values()]
        json_names = [p.name for p in all_json]
        raise RuntimeError(
            "No usable 2D line observations were loaded.\n"
            f"COLMAP model: {model_path.resolve()}\n"
            f"Detection directory: {detections_dir.resolve()}\n"
            f"Registered COLMAP images: {counts['registered_images']}\n"
            f"Matching JSON files: {counts['matched_json']}\n"
            f"Missing JSON files: {counts['missing_json']}\n"
            f"Empty JSON files: {counts['empty_json']}\n"
            f"Malformed JSON files: {counts['json_errors']}\n"
            f"Invalid line segments: {counts['invalid_segments']}\n"
            f"Failed endpoint back-projections: {counts['invalid_rays']}\n"
            f"JSON files present: {len(all_json)}\n"
            f"Example COLMAP image names: {registered_names[:5]}\n"
            f"Example JSON filenames: {json_names[:5]}\n"
            'Expected detector format: {"lines": [[x1, y1, x2, y2], ...]}\n'
            "The camera back-projection converts normalized 2D coordinates "
            "into 3D bearings [x, y, 1]. "
            "See the warnings above for individual failures."
        )

    if len(camera_centers) == 0:
        raise RuntimeError("No camera centres were loaded despite usable observations.")

    return observations, np.asarray(camera_centers), candidate_image_pairs


def _camera_model_name(camera) -> str:
    """Return the COLMAP camera model name across pycolmap versions."""
    name = getattr(camera, "model_name", None)
    if isinstance(name, str):
        return name
    # Current pycolmap: camera.model is a CameraModelId enum.
    model = getattr(camera, "model", None)
    if model is not None and hasattr(model, "name"):
        return model.name
    raise AttributeError(
        f"Cannot determine camera model name from {type(camera).__name__}"
    )


def _prepare_observations(observations: list[Observation]) -> PreparedObservations:
    n = len(observations)
    R_all = np.empty((n, 3, 3))
    t_all = np.empty((n, 3))
    p0_all = np.empty((n, 2))
    p1_all = np.empty((n, 2))
    image_ids = np.empty(n, dtype=np.int64)
    image_names: list[str] = []
    name_to_id: dict[str, int] = {}
    first_indices: list[int] = []
    cameras: list = [None] * n
    model_names: list[str] = [""] * n

    for k, obs in enumerate(observations):
        R_all[k] = obs.rotation
        t_all[k] = obs.translation
        p0_all[k] = obs.segment[0]
        p1_all[k] = obs.segment[1]
        cameras[k] = obs.camera
        model_names[k] = _camera_model_name(obs.camera)

        image_id = name_to_id.get(obs.image_name)
        if image_id is None:
            image_id = len(image_names)
            name_to_id[obs.image_name] = image_id
            image_names.append(obs.image_name)
            first_indices.append(k)
        image_ids[k] = image_id

    first = np.asarray(first_indices, dtype=np.int64)
    R_images = R_all[first]
    t_images = t_all[first]

    pinhole_ok = all(name in PINHOLE_MODELS for name in model_names)
    fx = fy = cx = cy = None
    fx_images = fy_images = cx_images = cy_images = None
    if pinhole_ok:
        fx = np.empty(n)
        fy = np.empty(n)
        cx = np.empty(n)
        cy = np.empty(n)
        for k, cam in enumerate(cameras):
            params = np.asarray(cam.params, dtype=float)
            if model_names[k] == "PINHOLE":
                fx[k], fy[k] = params[0], params[1]
                cx[k], cy[k] = params[2], params[3]
            else:  # SIMPLE_PINHOLE
                fx[k] = fy[k] = params[0]
                cx[k], cy[k] = params[1], params[2]

        fx_images = fx[first]
        fy_images = fy[first]
        cx_images = cx[first]
        cy_images = cy[first]

    return PreparedObservations(
        R_all=R_all,
        t_all=t_all,
        p0_all=p0_all,
        p1_all=p1_all,
        image_ids=image_ids,
        image_names=image_names,
        cameras=cameras,
        pinhole_ok=pinhole_ok,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        R_images=R_images,
        t_images=t_images,
        fx_images=fx_images,
        fy_images=fy_images,
        cx_images=cx_images,
        cy_images=cy_images,
        n=n,
    )


def _subset_prepared_observations(
    prep: PreparedObservations,
    indices: np.ndarray,
) -> PreparedObservations:
    """Return the prepared arrays for a selected subset of observations."""
    indices = np.asarray(indices, dtype=np.int64)
    return PreparedObservations(
        R_all=prep.R_all[indices],
        t_all=prep.t_all[indices],
        p0_all=prep.p0_all[indices],
        p1_all=prep.p1_all[indices],
        image_ids=prep.image_ids[indices],
        image_names=prep.image_names,
        cameras=[prep.cameras[int(i)] for i in indices],
        pinhole_ok=prep.pinhole_ok,
        fx=None if prep.fx is None else prep.fx[indices],
        fy=None if prep.fy is None else prep.fy[indices],
        cx=None if prep.cx is None else prep.cx[indices],
        cy=None if prep.cy is None else prep.cy[indices],
        R_images=prep.R_images,
        t_images=prep.t_images,
        fx_images=prep.fx_images,
        fy_images=prep.fy_images,
        cx_images=prep.cx_images,
        cy_images=prep.cy_images,
        n=len(indices),
    )


def _batch_line_errors(
    prep: PreparedObservations,
    point: np.ndarray,
    direction: np.ndarray,
    pixel_tol: float,
) -> np.ndarray:
    """Per-observation endpoint-to-line error, or +inf when rejected.

    Two points on the 3D line at positive camera depths are projected to
    define the 2D infinite line; the max perpendicular distance from the
    detected endpoints is returned.  No finite-segment overlap test.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        R_all = prep.R_all
        t_all = prep.t_all

        pc = np.einsum("nij,j->ni", R_all, point) + t_all
        dc = np.einsum("nij,j->ni", R_all, direction)

        dc_z = dc[:, 2]
        pc_z = pc[:, 2]

        target_z = np.maximum(LINE_MIN_OFFSET, np.abs(pc_z) * LINE_OFFSET_FRACTION)
        small_dc = np.abs(dc_z) < EPS_DIRECTION
        safe_dc_z = np.where(small_dc, 1.0, dc_z)
        t0 = np.where(small_dc, 0.0, (target_z - pc_z) / safe_dc_z)

        center_len = np.linalg.norm(pc + t0[:, None] * dc, axis=1)
        delta = np.maximum(center_len * LINE_SAMPLE_FRACTION, LINE_SAMPLE_MIN)

        a_3d = point[None, :] + t0[:, None] * direction[None, :]
        b_3d = point[None, :] + (t0 + delta)[:, None] * direction[None, :]

        cam_a = np.einsum("nij,nj->ni", R_all, a_3d) + t_all
        cam_b = np.einsum("nij,nj->ni", R_all, b_3d) + t_all

        valid = (cam_a[:, 2] > EPS_CAM_DEPTH) & (cam_b[:, 2] > EPS_CAM_DEPTH)

        if prep.pinhole_ok:
            za = cam_a[:, 2]
            zb = cam_b[:, 2]
            a_2d = np.stack(
                [
                    prep.fx * cam_a[:, 0] / za + prep.cx,
                    prep.fy * cam_a[:, 1] / za + prep.cy,
                ],
                axis=1,
            )
            b_2d = np.stack(
                [
                    prep.fx * cam_b[:, 0] / zb + prep.cx,
                    prep.fy * cam_b[:, 1] / zb + prep.cy,
                ],
                axis=1,
            )
        else:
            a_2d = np.full((prep.n, 2), np.nan)
            b_2d = np.full((prep.n, 2), np.nan)
            for k in np.where(valid)[0]:
                try:
                    a_2d[k] = prep.cameras[k].img_from_cam(cam_a[k].tolist())
                    b_2d[k] = prep.cameras[k].img_from_cam(cam_b[k].tolist())
                except (*PYCOLMAP_ERRORS, np.linalg.LinAlgError):
                    valid[k] = False

        v = b_2d - a_2d
        v_norm = np.linalg.norm(v, axis=1)
        valid &= v_norm >= EPS_SEGMENT
        safe_v = np.where(valid, v_norm, 1.0)
        v = v / safe_v[:, None]

        p0 = prep.p0_all
        p1 = prep.p1_all
        d0 = np.abs(
            v[:, 0] * (p0[:, 1] - a_2d[:, 1]) - v[:, 1] * (p0[:, 0] - a_2d[:, 0])
        )
        d1 = np.abs(
            v[:, 0] * (p1[:, 1] - a_2d[:, 1]) - v[:, 1] * (p1[:, 0] - a_2d[:, 0])
        )
        err = np.maximum(d0, d1)

        return np.where(valid & np.isfinite(err) & (err <= pixel_tol), err, np.inf)


def _best_per_image(errors: np.ndarray, image_ids: np.ndarray) -> list[int]:
    """Return the minimum-error inlier observation from each image in O(n)."""
    valid = np.isfinite(errors)
    if not np.any(valid):
        return []

    image_count = int(image_ids.max()) + 1
    best_errors = np.full(image_count, np.inf)
    np.minimum.at(best_errors, image_ids[valid], errors[valid])

    candidates = np.where(valid & (errors == best_errors[image_ids]))[0]
    best_indices = np.full(image_count, len(errors), dtype=np.int64)
    np.minimum.at(best_indices, image_ids[candidates], candidates)
    return best_indices[best_indices < len(errors)].tolist()


def _intersection_of_planes(a: Observation, b: Observation):
    """Intersect two interpretation planes (n . X = n . C)."""
    cross = np.cross(a.normal, b.normal)
    if np.linalg.norm(cross) < EPS_PARALLEL_SIN:
        return None

    direction = _unit(cross)
    A = np.vstack([a.normal, b.normal, direction])
    rhs = np.array([a.normal @ a.center, b.normal @ b.center, 0.0])

    point = sp_lstsq(A, rhs, lapack_driver="gelsy", check_finite=False)[0]
    return point, direction


def _batch_plane_intersections(
    normals: np.ndarray,
    centers: np.ndarray,
    pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersect many pairs of interpretation planes in one NumPy operation."""
    normal_a = normals[pairs[:, 0]]
    normal_b = normals[pairs[:, 1]]
    center_a = centers[pairs[:, 0]]
    center_b = centers[pairs[:, 1]]

    direction_raw = np.cross(normal_a, normal_b)
    direction_norm_sq = np.einsum("ij,ij->i", direction_raw, direction_raw)
    valid = np.isfinite(direction_norm_sq) & (direction_norm_sq >= EPS_PARALLEL_SIN**2)
    safe_norm_sq = np.where(valid, direction_norm_sq, 1.0)

    rhs_a = np.einsum("ij,ij->i", normal_a, center_a)
    rhs_b = np.einsum("ij,ij->i", normal_b, center_b)
    points = (
        rhs_a[:, None] * np.cross(normal_b, direction_raw)
        + rhs_b[:, None] * np.cross(direction_raw, normal_a)
    ) / safe_norm_sq[:, None]
    directions = direction_raw / np.sqrt(safe_norm_sq)[:, None]

    valid &= np.all(np.isfinite(points), axis=1)
    valid &= np.all(np.isfinite(directions), axis=1)
    return points, directions, valid


def _batch_line_errors_many(
    prep: PreparedObservations,
    points: np.ndarray,
    directions: np.ndarray,
    pixel_tol: float,
) -> np.ndarray:
    """Return endpoint-to-line errors for candidates against all observations.

    Candidate and image dimensions are evaluated together, avoiding thousands
    of small per-hypothesis NumPy calls during line generation.
    """
    if not prep.pinhole_ok:
        raise ValueError("Batched projection requires pinhole camera models")
    assert (
        prep.fx_images is not None
        and prep.fy_images is not None
        and prep.cx_images is not None
        and prep.cy_images is not None
    )

    candidate_count = len(points)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pc = np.einsum("ijk,bk->bij", prep.R_images, points) + prep.t_images[None, :, :]
        dc = np.einsum("ijk,bk->bij", prep.R_images, directions)
        plane_normals = np.cross(pc, dc)

        a = plane_normals[:, :, 0] / prep.fx_images[None, :]
        b = plane_normals[:, :, 1] / prep.fy_images[None, :]
        line_norm = np.hypot(a, b)

        dc_z = dc[:, :, 2]
        pc_z = pc[:, :, 2]
        target_z = np.maximum(LINE_MIN_OFFSET, np.abs(pc_z) * LINE_OFFSET_FRACTION)
        small_dc = np.abs(dc_z) < EPS_DIRECTION
        safe_dc_z = np.where(small_dc, 1.0, dc_z)
        t0 = np.where(small_dc, 0.0, (target_z - pc_z) / safe_dc_z)
        center_len = np.linalg.norm(pc + t0[:, :, None] * dc, axis=2)
        delta = np.maximum(center_len * LINE_SAMPLE_FRACTION, LINE_SAMPLE_MIN)

        depth_a = pc_z + t0 * dc_z
        depth_b = pc_z + (t0 + delta) * dc_z
        valid_images = (
            (depth_a > EPS_CAM_DEPTH)
            & (depth_b > EPS_CAM_DEPTH)
            & np.isfinite(line_norm)
            & (line_norm > EPS_UNIT)
        )

        # Retain the original projected-sample degeneracy check, computed once
        # per candidate and image rather than once per candidate and segment.
        sample_a = pc + t0[:, :, None] * dc
        sample_b = pc + (t0 + delta)[:, :, None] * dc
        safe_depth_a = np.where(valid_images, depth_a, 1.0)
        safe_depth_b = np.where(valid_images, depth_b, 1.0)
        ax = (
            prep.fx_images[None, :] * sample_a[:, :, 0] / safe_depth_a
            + prep.cx_images[None, :]
        )
        ay = (
            prep.fy_images[None, :] * sample_a[:, :, 1] / safe_depth_a
            + prep.cy_images[None, :]
        )
        bx = (
            prep.fx_images[None, :] * sample_b[:, :, 0] / safe_depth_b
            + prep.cx_images[None, :]
        )
        by = (
            prep.fy_images[None, :] * sample_b[:, :, 1] / safe_depth_b
            + prep.cy_images[None, :]
        )
        sample_length = np.hypot(bx - ax, by - ay)
        valid_images &= np.isfinite(sample_length) & (sample_length >= EPS_SEGMENT)

        safe_norm = np.where(valid_images, line_norm, 1.0)
        a = a / safe_norm
        b = b / safe_norm
        c = (
            plane_normals[:, :, 2]
            - (
                plane_normals[:, :, 0]
                * prep.cx_images[None, :]
                / prep.fx_images[None, :]
            )
            - (
                plane_normals[:, :, 1]
                * prep.cy_images[None, :]
                / prep.fy_images[None, :]
            )
        ) / safe_norm

        obs_a = a[:, prep.image_ids]
        obs_b = b[:, prep.image_ids]
        obs_c = c[:, prep.image_ids]
        d0 = np.abs(
            obs_a * prep.p0_all[None, :, 0] + obs_b * prep.p0_all[None, :, 1] + obs_c
        )
        d1 = np.abs(
            obs_a * prep.p1_all[None, :, 0] + obs_b * prep.p1_all[None, :, 1] + obs_c
        )
        errors = np.maximum(d0, d1)
        valid_observations = valid_images[:, prep.image_ids]
        errors = np.where(
            valid_observations & np.isfinite(errors) & (errors <= pixel_tol),
            errors,
            np.inf,
        )

    return errors


@njit(cache=True, parallel=True)
def _numba_best_per_image_kernel(
    points: np.ndarray,
    directions: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    pixel_tol: float,
) -> np.ndarray:
    """Score candidate lines without allocating candidate-by-segment arrays.

    Each candidate is projected once per image. Its projected 2D line is then
    tested against all segments in that image in compiled code. The result
    contains the best segment's row in the sorted observation arrays, or -1.
    """
    candidate_count = points.shape[0]
    image_count = rotations.shape[0]
    supports = np.full((candidate_count, image_count), -1, dtype=np.int64)

    for candidate_index in prange(candidate_count):
        px = points[candidate_index, 0]
        py = points[candidate_index, 1]
        pz = points[candidate_index, 2]
        dx = directions[candidate_index, 0]
        dy = directions[candidate_index, 1]
        dz = directions[candidate_index, 2]

        for image_index in range(image_count):
            first = starts[image_index]
            last = ends[image_index]
            if first >= last:
                continue

            rotation = rotations[image_index]
            translation = translations[image_index]

            pcx = (
                rotation[0, 0] * px
                + rotation[0, 1] * py
                + rotation[0, 2] * pz
                + translation[0]
            )
            pcy = (
                rotation[1, 0] * px
                + rotation[1, 1] * py
                + rotation[1, 2] * pz
                + translation[1]
            )
            pcz = (
                rotation[2, 0] * px
                + rotation[2, 1] * py
                + rotation[2, 2] * pz
                + translation[2]
            )
            dcx = rotation[0, 0] * dx + rotation[0, 1] * dy + rotation[0, 2] * dz
            dcy = rotation[1, 0] * dx + rotation[1, 1] * dy + rotation[1, 2] * dz
            dcz = rotation[2, 0] * dx + rotation[2, 1] * dy + rotation[2, 2] * dz

            # Plane through the camera centre containing the projected 3D line.
            n0 = pcy * dcz - pcz * dcy
            n1 = pcz * dcx - pcx * dcz
            n2 = pcx * dcy - pcy * dcx
            a = n0 / fx[image_index]
            b = n1 / fy[image_index]
            line_norm = np.sqrt(a * a + b * b)
            if not np.isfinite(line_norm) or line_norm <= EPS_UNIT:
                continue

            # Preserve the previous positive-depth and projected-sample checks.
            target_z = max(LINE_MIN_OFFSET, abs(pcz) * LINE_OFFSET_FRACTION)
            if abs(dcz) < EPS_DIRECTION:
                t0 = 0.0
            else:
                t0 = (target_z - pcz) / dcz
            center_x = pcx + t0 * dcx
            center_y = pcy + t0 * dcy
            center_z = pcz + t0 * dcz
            center_len = np.sqrt(
                center_x * center_x + center_y * center_y + center_z * center_z
            )
            delta = max(center_len * LINE_SAMPLE_FRACTION, LINE_SAMPLE_MIN)
            depth_a = pcz + t0 * dcz
            depth_b = pcz + (t0 + delta) * dcz
            if depth_a <= EPS_CAM_DEPTH or depth_b <= EPS_CAM_DEPTH:
                continue

            sample_ax = pcx + t0 * dcx
            sample_ay = pcy + t0 * dcy
            sample_bx = pcx + (t0 + delta) * dcx
            sample_by = pcy + (t0 + delta) * dcy
            image_ax = fx[image_index] * sample_ax / depth_a + cx[image_index]
            image_ay = fy[image_index] * sample_ay / depth_a + cy[image_index]
            image_bx = fx[image_index] * sample_bx / depth_b + cx[image_index]
            image_by = fy[image_index] * sample_by / depth_b + cy[image_index]
            sample_length = np.sqrt(
                (image_bx - image_ax) * (image_bx - image_ax)
                + (image_by - image_ay) * (image_by - image_ay)
            )
            if not np.isfinite(sample_length) or sample_length < EPS_SEGMENT:
                continue

            a /= line_norm
            b /= line_norm
            c = (
                n2
                - n0 * cx[image_index] / fx[image_index]
                - n1 * cy[image_index] / fy[image_index]
            ) / line_norm

            best_error = np.inf
            best_index = -1
            for observation_index in range(first, last):
                d0 = abs(
                    a * p0[observation_index, 0] + b * p0[observation_index, 1] + c
                )
                d1 = abs(
                    a * p1[observation_index, 0] + b * p1[observation_index, 1] + c
                )
                error = max(d0, d1)
                if np.isfinite(error) and error <= pixel_tol and error < best_error:
                    best_error = error
                    best_index = observation_index

            supports[candidate_index, image_index] = best_index

    return supports


def _prepare_numba_support_data(
    prep: PreparedObservations,
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Group segments by image and compact the camera arrays for Numba."""
    if not prep.pinhole_ok:
        raise ValueError("Numba scoring requires pinhole camera models")
    assert (
        prep.fx_images is not None
        and prep.fy_images is not None
        and prep.cx_images is not None
        and prep.cy_images is not None
    )

    observation_order = np.argsort(prep.image_ids, kind="stable").astype(np.int64)
    sorted_image_ids = prep.image_ids[observation_order]
    active_image_ids, starts = np.unique(sorted_image_ids, return_index=True)
    ends = np.concatenate((starts[1:], np.asarray([len(observation_order)])))

    data = (
        np.ascontiguousarray(prep.R_images[active_image_ids]),
        np.ascontiguousarray(prep.t_images[active_image_ids]),
        np.ascontiguousarray(prep.fx_images[active_image_ids]),
        np.ascontiguousarray(prep.fy_images[active_image_ids]),
        np.ascontiguousarray(prep.cx_images[active_image_ids]),
        np.ascontiguousarray(prep.cy_images[active_image_ids]),
        np.ascontiguousarray(prep.p0_all[observation_order]),
        np.ascontiguousarray(prep.p1_all[observation_order]),
        np.ascontiguousarray(starts.astype(np.int64)),
        np.ascontiguousarray(ends.astype(np.int64)),
    )
    return data, observation_order


def _batch_best_per_image_many(
    prep: PreparedObservations,
    points: np.ndarray,
    directions: np.ndarray,
    pixel_tol: float,
    support_data: tuple[tuple[np.ndarray, ...], np.ndarray] | None = None,
) -> list[list[int]]:
    """Find each candidate's best segment per image using compiled loops."""
    if support_data is None:
        support_data = _prepare_numba_support_data(prep)
    data, observation_order = support_data
    supports = _numba_best_per_image_kernel(
        np.ascontiguousarray(points),
        np.ascontiguousarray(directions),
        *data,
        float(pixel_tol),
    )

    result: list[list[int]] = []
    for row in supports:
        sorted_indices = row[row >= 0]
        result.append(observation_order[sorted_indices].tolist())
    return result


def _fit_line(obs_indices: list[int], observations: list[Observation]):
    """Least-squares intersection of all interpretation planes in obs_indices."""
    normals = np.vstack([observations[i].normal for i in obs_indices])
    centers = np.vstack([observations[i].center for i in obs_indices])

    rhs = np.einsum("ij,ij->i", normals, centers)
    point = sp_lstsq(normals, rhs, lapack_driver="gelsy", check_finite=False)[0]

    _, _, vh = sp_svd(normals, full_matrices=False, check_finite=False)
    direction = _unit(vh[-1])

    point = point - direction * np.dot(point, direction)
    return point, direction


def _build_observation_pairs(
    observations: list[Observation],
    max_hypotheses: int,
    image_pair_overlaps: dict[tuple[str, str], tuple[int, float]] | None,
) -> tuple[list[tuple[int, int]], int]:
    """Build segment pairs only across eligible image pairs.

    ``image_pair_overlaps`` maps sorted image-name pairs to
    ``(shared_3d_point_count, overlap_percent)``. When None, all image pairs
    are considered for backwards compatibility with direct callers.
    """
    observations_by_image: dict[str, list[int]] = defaultdict(list)
    for observation_index, observation in enumerate(observations):
        observations_by_image[observation.image_name].append(observation_index)

    if image_pair_overlaps is None:
        ordered_image_pairs = (
            (name_a, name_b)
            for name_a, name_b in combinations(sorted(observations_by_image), 2)
        )
    else:
        ordered_image_pairs = (
            pair
            for pair, _metrics in sorted(
                image_pair_overlaps.items(),
                key=lambda item: (item[1][1], item[1][0]),
                reverse=True,
            )
        )

    pairs: list[tuple[int, int]] = []
    used_image_pairs = 0
    for image_name_a, image_name_b in ordered_image_pairs:
        indices_a = observations_by_image.get(image_name_a, [])
        indices_b = observations_by_image.get(image_name_b, [])
        if not indices_a or not indices_b:
            continue

        used_image_pairs += 1
        for index_a in indices_a:
            for index_b in indices_b:
                pairs.append((index_a, index_b))
                if len(pairs) >= max_hypotheses:
                    return pairs, used_image_pairs

    return pairs, used_image_pairs


def match_lines(
    observations: list[Observation],
    pixel_tol: float,
    min_views: int,
    max_hypotheses: int,
    image_pair_overlaps: dict[tuple[str, str], tuple[int, float]] | None = None,
):
    if not observations:
        return []

    prep = _prepare_observations(observations)
    if not prep.pinhole_ok:
        LOG.info(
            "Non-pinhole camera model(s) detected; projection falls back "
            "to per-observation pycolmap calls (slower)."
        )

    pairs, used_image_pairs = _build_observation_pairs(
        observations,
        max_hypotheses,
        image_pair_overlaps,
    )
    LOG.info(
        "Generating 3D line hypotheses from %d segment pairs across %d "
        "eligible image pairs",
        len(pairs),
        used_image_pairs,
    )

    # For each seed image pair, initially score hypotheses only in the two
    # source images and in images that overlap either source image in COLMAP.
    # The final line refinement below still evaluates against every image.
    observations_by_image: dict[str, list[int]] = defaultdict(list)
    for observation_index, observation in enumerate(observations):
        observations_by_image[observation.image_name].append(observation_index)

    overlap_neighbors: dict[str, set[str]] = defaultdict(set)
    if image_pair_overlaps is not None:
        for name_a, name_b in image_pair_overlaps:
            overlap_neighbors[name_a].add(name_b)
            overlap_neighbors[name_b].add(name_a)

    hypotheses: list[Hypothesis] = []
    observation_normals = np.vstack(
        [observation.normal for observation in observations]
    )
    observation_centers = np.vstack(
        [observation.center for observation in observations]
    )

    # Pairs are emitted in image-pair order by _build_observation_pairs. Process
    # one image pair at a time so all candidates in a batch share the same
    # compact set of COLMAP-overlapping support images.
    # Keep progress accounting global across all eligible image pairs.
    progress_interval = max(1, (len(pairs) + 9) // 10)
    batch_size = min(256, progress_interval)
    processed_pairs = 0
    next_progress_percent = 10

    pair_start = 0
    while pair_start < len(pairs):
        first_i, first_j = pairs[pair_start]
        source_pair = tuple(
            sorted((observations[first_i].image_name, observations[first_j].image_name))
        )
        pair_end = pair_start + 1
        while pair_end < len(pairs):
            pair_i, pair_j = pairs[pair_end]
            pair_names = tuple(
                sorted(
                    (observations[pair_i].image_name, observations[pair_j].image_name)
                )
            )
            if pair_names != source_pair:
                break
            pair_end += 1

        if image_pair_overlaps is None:
            active_indices = np.arange(prep.n, dtype=np.int64)
            active_prep = prep
        else:
            support_names = (
                {source_pair[0], source_pair[1]}
                | overlap_neighbors[source_pair[0]]
                | overlap_neighbors[source_pair[1]]
            )
            selected_indices = sorted(
                observation_index
                for image_name in support_names
                for observation_index in observations_by_image.get(image_name, [])
            )
            active_indices = np.asarray(selected_indices, dtype=np.int64)
            active_prep = _subset_prepared_observations(prep, active_indices)

        pair_group = np.asarray(pairs[pair_start:pair_end], dtype=np.int64)
        support_data = (
            _prepare_numba_support_data(active_prep) if active_prep.pinhole_ok else None
        )
        # The compiled scorer uses bounded per-candidate scratch space, so
        # larger batches reduce Python/JIT dispatch overhead safely. The
        # global batch size also keeps progress updates timely for small runs.
        for batch_start in range(0, len(pair_group), batch_size):
            pair_batch = pair_group[batch_start : batch_start + batch_size]
            points, directions, valid_candidates = _batch_plane_intersections(
                observation_normals,
                observation_centers,
                pair_batch,
            )
            valid_indices = np.flatnonzero(valid_candidates)
            if len(valid_indices) > 0:
                points = points[valid_indices]
                directions = directions[valid_indices]
                if active_prep.pinhole_ok:
                    local_supports = _batch_best_per_image_many(
                        active_prep,
                        points,
                        directions,
                        pixel_tol,
                        support_data=support_data,
                    )
                else:
                    # Distorted camera models keep the established pycolmap
                    # projection fallback; plane intersections are batched.
                    local_supports = []
                    for point, direction in zip(points, directions, strict=True):
                        errors = _batch_line_errors(
                            active_prep, point, direction, pixel_tol
                        )
                        local_supports.append(
                            _best_per_image(errors, active_prep.image_ids)
                        )

                for candidate_index, local_inliers in enumerate(local_supports):
                    if len(local_inliers) < min_views:
                        continue
                    inliers = active_indices[
                        np.asarray(local_inliers, dtype=np.int64)
                    ].tolist()
                    hypotheses.append(
                        Hypothesis(
                            points[candidate_index],
                            directions[candidate_index],
                            inliers,
                            float(len(inliers)),
                        )
                    )

            processed_pairs += len(pair_batch)
            progress_percent = (processed_pairs * 100) // len(pairs)
            # Emit every crossed 10% boundary, even when a batch crosses more
            # than one boundary (or the final batch is shorter).
            while (
                next_progress_percent <= progress_percent
                and next_progress_percent <= 100
            ):
                LOG.info("Hypothesis generation progress: %d%%", next_progress_percent)
                next_progress_percent += 10

        pair_start = pair_end

    LOG.info("Generated %d valid 3D line hypotheses", len(hypotheses))

    results = []
    remaining = set(range(len(observations)))

    while remaining:
        best = None
        for h in hypotheses:
            support = [i for i in h.inliers if i in remaining]
            if len(support) >= min_views and (best is None or len(support) > best[0]):
                best = (len(support), support)

        if best is None:
            break

        support = best[1]
        point, direction = _fit_line(support, observations)

        errors = _batch_line_errors(prep, point, direction, pixel_tol)
        errors_masked = np.full(prep.n, np.inf)
        remaining_arr = np.fromiter(remaining, dtype=np.int64, count=len(remaining))
        errors_masked[remaining_arr] = errors[remaining_arr]

        refined = _best_per_image(errors_masked, prep.image_ids)
        if len(refined) < min_views:
            remaining.difference_update(support)
            continue

        point, direction = _fit_line(refined, observations)
        results.append(
            {"point": point, "direction": direction, "observations": refined}
        )
        remaining.difference_update(refined)

        LOG.info(
            "Accepted 3D line %d with support from %d images",
            len(results),
            len({observations[i].image_name for i in refined}),
        )

    return results


def merge_close_lines(
    results: list[dict],
    observations: list[Observation],
    plane_centroid: np.ndarray,
    plane_normal: np.ndarray,
    distance_colmap_units: float,
) -> tuple[list[dict], int]:
    """Merge lines whose bases on the AprilTag plane are within the threshold.

    Complete-link clustering ensures every pair of bases within a merged group
    is at most the configured distance apart (no chain-merging). Each group is
    refit from the union of its supporting 2D observations.
    """
    if len(results) < 2 or distance_colmap_units <= 0.0:
        return results, 0

    eligible_result_indices: list[int] = []
    base_points: list[np.ndarray] = []
    for result_index, result in enumerate(results):
        intersection = line_plane_intersection(
            np.asarray(result["point"], dtype=float),
            np.asarray(result["direction"], dtype=float),
            plane_centroid,
            plane_normal,
        )
        if intersection is None:
            continue
        base_point, _ = intersection
        eligible_result_indices.append(result_index)
        base_points.append(base_point)

    if len(base_points) < 2:
        return results, 0

    base_array = np.asarray(base_points)
    close_pairs = cKDTree(base_array).query_pairs(
        r=distance_colmap_units,
        output_type="ndarray",
    )
    if close_pairs.size == 0:
        return results, 0

    pair_distances = np.linalg.norm(
        base_array[close_pairs[:, 0]] - base_array[close_pairs[:, 1]], axis=1
    )
    pair_order = np.argsort(pair_distances, kind="stable")

    # Greedy complete-link clustering: only combine groups when every cross-
    # group pair is within the threshold. This avoids long chains of nearby
    # bases collapsing into one group whose endpoints are much farther apart.
    parent = list(range(len(base_points)))
    members_by_root = {i: [i] for i in range(len(base_points))}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for pair_index in pair_order:
        a, b = (int(v) for v in close_pairs[pair_index])
        root_a = find(a)
        root_b = find(b)
        if root_a == root_b:
            continue

        members_a = members_by_root[root_a]
        members_b = members_by_root[root_b]
        cross_distances = np.linalg.norm(
            base_array[np.asarray(members_a), None, :]
            - base_array[None, np.asarray(members_b), :],
            axis=2,
        )
        if float(np.max(cross_distances)) <= distance_colmap_units + 1e-12:
            parent[root_b] = root_a
            members_by_root[root_a] = members_a + members_b
            del members_by_root[root_b]

    clusters: dict[int, list[int]] = defaultdict(list)
    for root, local_members in members_by_root.items():
        clusters[root] = [eligible_result_indices[i] for i in local_members]

    # Lines with no finite plane intersection remain separate.
    clustered_indices = set(eligible_result_indices)
    output: list[tuple[int, dict]] = [
        (i, result) for i, result in enumerate(results) if i not in clustered_indices
    ]
    merged_groups = 0

    for members in clusters.values():
        members.sort()
        if len(members) == 1:
            result_index = members[0]
            output.append((result_index, results[result_index]))
            continue

        merged_groups += 1
        support_indices = sorted(
            {
                observation_index
                for result_index in members
                for observation_index in results[result_index]["observations"]
            }
        )
        point, direction = _fit_line(support_indices, observations)
        output.append(
            (
                members[0],
                {
                    "point": point,
                    "direction": direction,
                    "observations": support_indices,
                },
            )
        )

    output.sort(key=lambda item: item[0])
    return [result for _, result in output], merged_groups


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def match_toothpicks_cli():
    """Parse CLI arguments and delegate to run_matching with plain values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--project-dir", default="colmap_project")
    parser.add_argument("-d", "--detections-dir", default="tfd_toothpick_output")
    parser.add_argument("-o", "--output-dir", default="tf_toothpick_position")
    parser.add_argument(
        "-P",
        "--plane-dir",
        default=DEFAULT_PLANE_DIR,
        help=(
            "Directory containing apriltag_3d.json (the fitted plane). "
            "If missing, toothpick-plane intersections are omitted."
        ),
    )
    parser.add_argument(
        "--min-image-overlap",
        type=float,
        default=None,
        metavar="PERCENT",
        help=(
            "Minimum shared COLMAP 3D points as a percentage of the smaller "
            "image's triangulated points (default: calibration.json)."
        ),
    )
    parser.add_argument(
        "--min-shared-points",
        type=int,
        default=None,
        metavar="COUNT",
        help=(
            "Minimum number of shared triangulated COLMAP 3D points per image "
            "pair (default: calibration.json)."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    detections = Path(args.detections_dir)
    config = load_calibration(detections, create_if_missing=True)
    if args.min_image_overlap is not None:
        if not 0.0 <= args.min_image_overlap <= 100.0:
            parser.error("--min-image-overlap must be between 0 and 100")
        config.toothpick_min_image_overlap_percent = args.min_image_overlap
    if args.min_shared_points is not None:
        if args.min_shared_points < 1:
            parser.error("--min-shared-points must be at least 1")
        config.toothpick_min_shared_points = args.min_shared_points

    run_matching(
        Path(args.project_dir),
        detections,
        Path(args.plane_dir),
        Path(args.output_dir),
        config,
    )


def run_matching(
    project: Path,
    detections: Path,
    plane_dir: Path,
    output: Path,
    config: DetectConfig,
):
    """Run toothpick line matching and plane-intersection computation.

    This is the entry point for callers that are not using the CLI. The
    caller loads calibration once and passes the same settings object here.
    """
    output.mkdir(parents=True, exist_ok=True)

    LOG.info(
        "Matching config: toothpick_min_views=%d, pixel_tolerance=%.3g px, "
        "toothpick_max_hypotheses=%d, min_image_overlap=%.1f%%, "
        "min_shared_points=%d, merge_distance=%.3g cm",
        config.toothpick_min_views,
        config.pixel_tolerance,
        config.toothpick_max_hypotheses,
        config.toothpick_min_image_overlap_percent,
        config.toothpick_min_shared_points,
        config.toothpick_merge_distance_cm,
    )

    # Load AprilTag plane first so intersections can be reported alongside lines.
    plane_data = load_plane(plane_dir)
    if plane_data is None:
        LOG.warning(
            "No AprilTag plane available at %s; toothpick-plane intersections "
            "will be omitted from output.",
            (plane_dir / APRILTAG_PLANE_FILENAME).resolve(),
        )
        plane_source: str | None = None
    else:
        plane_source = str((plane_dir / APRILTAG_PLANE_FILENAME).resolve())
        LOG.info("Loaded AprilTag plane for toothpick-plane intersection.")

    cm_per_colmap_unit = (
        load_metric_scale(plane_dir)
        if config.toothpick_merge_distance_cm > 0.0 and plane_data is not None
        else None
    )

    observations, camera_centers, image_pair_overlaps = load_observations(
        project,
        detections,
        min_image_overlap_percent=config.toothpick_min_image_overlap_percent,
        min_shared_points=config.toothpick_min_shared_points,
    )
    LOG.info(
        "Loaded %d 2D segments from COLMAP-registered images (%d cameras); "
        "%d image pairs passed the overlap filter",
        len(observations),
        len(camera_centers),
        len(image_pair_overlaps),
    )

    results = match_lines(
        observations,
        config.pixel_tolerance,
        config.toothpick_min_views,
        config.toothpick_max_hypotheses,
        image_pair_overlaps=image_pair_overlaps,
    )

    original_line_count = len(results)
    merged_groups = 0
    merge_distance_colmap_units: float | None = None
    merge_enabled = config.toothpick_merge_distance_cm > 0.0
    if merge_enabled and plane_data is not None and cm_per_colmap_unit is not None:
        merge_distance_colmap_units = (
            config.toothpick_merge_distance_cm / cm_per_colmap_unit
        )
        results, merged_groups = merge_close_lines(
            results,
            observations,
            plane_data[0],
            plane_data[1],
            merge_distance_colmap_units,
        )
        LOG.info(
            "Merged %d close-base groups: %d lines reduced to %d (threshold %.3g cm)",
            merged_groups,
            original_line_count,
            len(results),
            config.toothpick_merge_distance_cm,
        )
    elif merge_enabled:
        LOG.warning(
            "Toothpick line merging skipped: a valid AprilTag plane and metric "
            "scale are required. Set toothpick_merge_distance_cm=0 to disable it."
        )

    serializable = []
    n_intersections = 0
    for idx, result in enumerate(results, 1):
        entry = {
            "toothpick_id": idx,
            "point": result["point"].tolist(),
            "direction": result["direction"].tolist(),
            "plane_intersection": None,
            "plane_t": None,
            "observations": [
                {
                    "image": observations[i].image_name,
                    "line_index": observations[i].line_index,
                }
                for i in result["observations"]
            ],
        }

        if plane_data is not None:
            plane_centroid, plane_normal = plane_data
            inter = line_plane_intersection(
                np.asarray(result["point"], dtype=float),
                np.asarray(result["direction"], dtype=float),
                plane_centroid,
                plane_normal,
            )
            if inter is not None:
                ip, t = inter
                entry["plane_intersection"] = ip.tolist()
                entry["plane_t"] = float(t)
                n_intersections += 1

        serializable.append(entry)

    json_output = output / "toothpick_lines_3d.json"
    json_output.write_text(
        json.dumps(
            {
                "coordinate_frame": "COLMAP world",
                "line_type": "infinite",
                "plane_source": plane_source,
                "matching_filter": {
                    "min_image_overlap_percent": (
                        config.toothpick_min_image_overlap_percent
                    ),
                    "min_shared_points": config.toothpick_min_shared_points,
                    "overlap_definition": (
                        "shared triangulated COLMAP 3D points divided by the "
                        "smaller image's triangulated 3D-point count"
                    ),
                },
                "line_merging": {
                    "enabled": merge_enabled
                    and merge_distance_colmap_units is not None,
                    "distance_cm": config.toothpick_merge_distance_cm,
                    "distance_colmap_units": merge_distance_colmap_units,
                    "criterion": "distance between intersections with the AprilTag plane",
                    "input_line_count": original_line_count,
                    "output_line_count": len(results),
                    "merged_groups": merged_groups,
                },
                "lines": serializable,
            },
            indent=2,
        )
    )

    LOG.info(
        "Found %d 3D toothpick lines (%d with plane intersections). Results: %s",
        len(results),
        n_intersections,
        output.resolve(),
    )


if __name__ == "__main__":
    match_toothpicks_cli()
