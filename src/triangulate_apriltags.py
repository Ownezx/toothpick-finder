"""Triangulate AprilTag corners via COLMAP and fit a 3D plane.

Run: tf-triangulate-apriltags -p colmap_project -d tfd_apriltag_output

Reads AprilTag detections from <image-filename>.json plus the COLMAP sparse
reconstruction. Each tag's four corners are triangulated across views via
DLT, then a plane is fit through all tag centroids.

Because the physical side length of each AprilTag is known, the reconstruction
is metrically scaled: the median observed tag side (in COLMAP units) is
compared to the known side length, yielding a cm-per-COLMAP-unit factor.

Triangulation parameters (min_views, rms_tolerance, tag_size_cm) come from
calibration.json in the detections directory (created with defaults on first
run). Results are written to JSON; use tf-show-estimation for combined 3D
visualization.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
from scipy.linalg import svd as sp_svd

from config import DetectConfig, load_calibration

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LOG = logging.getLogger("triangulate_apriltags")

JSON_SUFFIX = ".json"
COLMAP_MODEL_FILES = ("cameras.bin", "cameras.txt")
APRILTAG_KEY = "april_tags"
CORNERS_PER_TAG = 4

# Numeric tolerances
EPS_CAM_DEPTH = 1e-8
EPS_HOMOG = 1e-12
EPS_SCALE = 1e-12

# Plane-fit constants (structural; not user-tunable)
MIN_POINTS_FOR_PLANE = 3
PLANE_OUTLIER_FACTOR = 3.0

# Diagnostic caps
MAX_PROBLEM_EXAMPLES = 10
MAX_MISSING_EXAMPLES = 5


@dataclass
class TagObservation:
    """One AprilTag detection in one image."""

    image_name: str
    """COLMAP image name the tag was detected in."""

    tag_id: int
    """AprilTag ID (e.g. 21, 23, ...)."""

    corners_2d: np.ndarray
    """Detected tag corners in pixels, shape (4, 2), cyclic order."""

    corners_norm: np.ndarray
    """Corners in normalized image coordinates (pinhole model), shape (4, 2)."""

    camera: object
    """pycolmap.Camera used for that image; needed for exact reprojection."""

    rotation: np.ndarray
    """World-to-camera rotation R, shape (3, 3)."""

    translation: np.ndarray
    """World-to-camera translation t, shape (3,)."""


@dataclass
class TriangulatedTag:
    """A tag whose corners were successfully triangulated across views."""

    tag_id: int
    """AprilTag ID."""

    corners_3d: np.ndarray
    """Triangulated corners in COLMAP world frame, shape (4, 3). Rows that
    failed triangulation are NaN."""

    centroid: np.ndarray
    """Mean of the valid corners in COLMAP world frame, shape (3,)."""

    n_views: int
    """Number of images that observed this tag."""

    rms_px: float
    """Average corner reprojection RMS (pixels) across valid corners."""


@dataclass
class PlaneFit:
    """A robust plane fit through the tag centroids."""

    centroid: np.ndarray
    """Mean of the inlier tag centroids (point on the plane), shape (3,)."""

    normal: np.ndarray
    """Unit plane normal, shape (3,)."""

    u: np.ndarray
    """First in-plane basis vector (unit), shape (3,)."""

    v: np.ndarray
    """Second in-plane basis vector (unit), shape (3,). With `u` and
    `normal`, forms a right-handed frame."""

    rms_distance: float
    """RMS distance of inlier centroids to the fitted plane (COLMAP units)."""

    n_points: int
    """Number of tag centroids kept as inliers in the final fit."""


@dataclass
class ScaleEstimate:
    """Absolute scale recovered from the known AprilTag side length."""

    tag_size_cm: float
    """Known physical tag side length used as reference (cm)."""

    median_tag_side_colmap: float
    """Median observed tag side length in COLMAP units."""

    cm_per_colmap_unit: float
    """Scale factor: multiply COLMAP distances by this to get cm."""

    colmap_units_per_cm: float
    """Inverse scale factor: multiply cm distances by this to get COLMAP units."""

    n_sides: int
    """Number of side-length samples used in the median."""


# ---------------------------------------------------------------------------
# Loading helpers (same conventions as the toothpick matcher)
# ---------------------------------------------------------------------------


def _find_model_path(project: Path) -> Path:
    """Locate the first valid COLMAP sparse model in a project directory."""
    sparse = project / "sparse"
    if not sparse.is_dir():
        raise FileNotFoundError(
            f"COLMAP sparse directory does not exist: {sparse.resolve()}"
        )

    if any((sparse / name).is_file() for name in COLMAP_MODEL_FILES):
        return sparse

    valid_models = sorted(
        (
            p
            for p in sparse.iterdir()
            if p.is_dir() and any((p / name).is_file() for name in COLMAP_MODEL_FILES)
        ),
        key=lambda p: p.name,
    )
    if not valid_models:
        raise FileNotFoundError(
            f"No COLMAP model found under {sparse.resolve()}. "
            "Expected sparse/0/cameras.bin or cameras.txt."
        )
    if len(valid_models) > 1:
        LOG.warning("Multiple COLMAP models found; using %s", valid_models[0])
    return valid_models[0]


def _resolve_detection_json(detections_dir: Path, image_name: str) -> Path | None:
    """Resolve a detector JSON by full COLMAP name, then by basename."""
    candidates = (
        detections_dir / f"{image_name}{JSON_SUFFIX}",
        detections_dir / f"{Path(image_name).name}{JSON_SUFFIX}",
    )
    return next((c for c in candidates if c.is_file()), None)


def _normalize_corner(camera, pixel: np.ndarray) -> np.ndarray | None:
    """Pixel -> normalized 2D image coordinates via pycolmap's cam_from_img."""
    try:
        normalized = camera.cam_from_img(np.asarray(pixel, dtype=float).tolist())
    except Exception:
        return None
    if normalized is None:
        return None
    coords = np.asarray(normalized, dtype=float).reshape(-1)
    if coords.size < 2 or not np.all(np.isfinite(coords[:2])):
        return None
    return coords[:2]


def load_observations(
    project: Path, detections_dir: Path
) -> tuple[list[TagObservation], np.ndarray, np.ndarray]:
    """Load AprilTag observations and camera poses from COLMAP + JSON files."""

    if not detections_dir.is_dir():
        raise FileNotFoundError(
            f"Detection directory does not exist: {detections_dir.resolve()}"
        )

    model_path = _find_model_path(project)
    LOG.info("Loading COLMAP model: %s", model_path.resolve())
    reconstruction = pycolmap.Reconstruction(str(model_path))

    observations: list[TagObservation] = []
    camera_centers: list[np.ndarray] = []
    camera_forwards: list[np.ndarray] = []

    counts = {
        "registered_images": 0,
        "matched_json": 0,
        "missing_json": 0,
        "json_errors": 0,
        "empty_json": 0,
        "invalid_tags": 0,
        "invalid_corners": 0,
        "pose_skipped": 0,
    }
    missing_examples: list[str] = []
    problem_examples: list[str] = []

    for _image_id, image in reconstruction.images.items():
        counts["registered_images"] += 1
        name = image.name

        camera = R = t = center = pose_error = None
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

            center = -R.T @ t
            if not np.all(np.isfinite(center)):
                raise ValueError("Computed camera centre is non-finite")

            forward = R[2, :]
            if not np.all(np.isfinite(forward)):
                raise ValueError("Computed camera forward is non-finite")

            camera_centers.append(center)
            camera_forwards.append(forward)
        except Exception as exc:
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

        if not isinstance(payload, dict) or not isinstance(
            payload.get(APRILTAG_KEY), list
        ):
            counts["json_errors"] += 1
            if len(problem_examples) < MAX_PROBLEM_EXAMPLES:
                problem_examples.append(
                    f"{json_path.name}: expected a JSON object "
                    f"containing an '{APRILTAG_KEY}' array"
                )
            continue

        raw_tags = payload[APRILTAG_KEY]
        if not raw_tags:
            counts["empty_json"] += 1
            continue

        if pose_error is not None:
            counts["pose_skipped"] += len(raw_tags)
            continue

        seen_tag_ids: set[int] = set()
        for entry in raw_tags:
            try:
                tag_id = int(entry[0])
                corners_2d = np.asarray(entry[1], dtype=float).reshape(
                    CORNERS_PER_TAG, 2
                )
                if not np.all(np.isfinite(corners_2d)):
                    raise ValueError("Non-finite corners")
            except (TypeError, ValueError, IndexError) as exc:
                counts["invalid_tags"] += 1
                if len(problem_examples) < MAX_PROBLEM_EXAMPLES:
                    problem_examples.append(
                        f"{json_path.name}: invalid tag entry ({exc})"
                    )
                continue

            if tag_id in seen_tag_ids:
                continue
            seen_tag_ids.add(tag_id)

            corners_norm = np.empty((CORNERS_PER_TAG, 2))
            ok = True
            for k in range(CORNERS_PER_TAG):
                n = _normalize_corner(camera, corners_2d[k])
                if n is None:
                    ok = False
                    break
                corners_norm[k] = n
            if not ok:
                counts["invalid_corners"] += 1
                if len(problem_examples) < MAX_PROBLEM_EXAMPLES:
                    problem_examples.append(
                        f"{json_path.name}, tag {tag_id}: "
                        "could not normalize one or more corners"
                    )
                continue

            observations.append(
                TagObservation(name, tag_id, corners_2d, corners_norm, camera, R, t)
            )

    LOG.info(
        "Observation loading: %d registered images, "
        "%d matching JSONs, %d missing JSONs, %d malformed JSONs, "
        "%d empty JSONs, %d invalid tags, %d invalid corner sets, "
        "%d tags skipped due to pose errors, %d usable tag observations, "
        "%d camera centres",
        counts["registered_images"],
        counts["matched_json"],
        counts["missing_json"],
        counts["json_errors"],
        counts["empty_json"],
        counts["invalid_tags"],
        counts["invalid_corners"],
        counts["pose_skipped"],
        len(observations),
        len(camera_centers),
    )

    if missing_examples:
        LOG.warning(
            "Examples of registered images without JSON: %s",
            ", ".join(missing_examples),
        )
    for example in problem_examples:
        LOG.warning("Loading detail: %s", example)

    if not observations:
        raise RuntimeError(
            "No AprilTag observations were loaded.\n"
            f"COLMAP model: {model_path.resolve()}\n"
            f"Detection directory: {detections_dir.resolve()}\n"
            f"Registered images: {counts['registered_images']}\n"
            f"Matching JSONs: {counts['matched_json']}\n"
            f"Missing JSONs: {counts['missing_json']}\n"
            'Expected format: {"april_tags": [[id, [[x,y],...x4]], ...]}'
        )

    return (
        observations,
        np.asarray(camera_centers, dtype=float),
        np.asarray(camera_forwards, dtype=float),
    )


# ---------------------------------------------------------------------------
# Triangulation
# ---------------------------------------------------------------------------


def _project_point(
    R: np.ndarray, t: np.ndarray, camera, X_world: np.ndarray
) -> np.ndarray | None:
    """Project a world point to pixels using COLMAP pose + camera model."""
    X_cam = R @ X_world + t
    if X_cam[2] <= EPS_CAM_DEPTH:
        return None
    try:
        uv = camera.img_from_cam(X_cam.tolist())
        return np.asarray(uv, dtype=float).reshape(2)
    except Exception:
        return None


def _triangulate_dlt(views) -> np.ndarray | None:
    """Linear triangulation from normalized image coords."""
    A = np.empty((2 * len(views), 4))
    for i, (R, t, xy) in enumerate(views):
        P = np.hstack([R, t.reshape(3, 1)])
        A[2 * i] = xy[0] * P[2] - P[0]
        A[2 * i + 1] = xy[1] * P[2] - P[1]

    _, _, vh = sp_svd(A, full_matrices=False, check_finite=False)
    X_h = vh[-1]
    if abs(X_h[3]) < EPS_HOMOG:
        return None
    return X_h[:3] / X_h[3]


def _triangulate_corner_iterative(
    observations: list[TagObservation],
    corner_idx: int,
    min_views: int,
    rms_tol_px: float,
):
    """Triangulate one corner with iterative worst-error removal."""
    active = list(range(len(observations)))
    while len(active) >= min_views:
        views = [
            (
                observations[i].rotation,
                observations[i].translation,
                observations[i].corners_norm[corner_idx],
            )
            for i in active
        ]
        X = _triangulate_dlt(views)
        if X is None:
            return None

        errors = np.empty(len(active))
        for j, i in enumerate(active):
            proj = _project_point(
                observations[i].rotation,
                observations[i].translation,
                observations[i].camera,
                X,
            )
            if proj is None:
                errors[j] = np.inf
            else:
                errors[j] = np.linalg.norm(
                    proj - observations[i].corners_2d[corner_idx]
                )

        if not np.all(np.isfinite(errors)):
            return None

        rms = float(np.sqrt(np.mean(errors**2)))
        if rms <= rms_tol_px:
            return X, rms, active

        active.pop(int(np.argmax(errors)))

    return None


def triangulate_tags(
    observations: list[TagObservation],
    min_views: int,
    rms_tol_px: float,
) -> list[TriangulatedTag]:
    """Group observations by tag ID and triangulate each tag's four corners."""
    by_tag: dict[int, list[TagObservation]] = {}
    for obs in observations:
        by_tag.setdefault(obs.tag_id, []).append(obs)

    tags: list[TriangulatedTag] = []
    for tag_id in sorted(by_tag):
        obs_list = by_tag[tag_id]
        if len(obs_list) < min_views:
            continue

        corners_3d = np.full((CORNERS_PER_TAG, 3), np.nan)
        rms_values: list[float] = []
        for ci in range(CORNERS_PER_TAG):
            result = _triangulate_corner_iterative(obs_list, ci, min_views, rms_tol_px)
            if result is None:
                continue
            X, rms, _used = result
            corners_3d[ci] = X
            rms_values.append(rms)

        valid = np.isfinite(corners_3d).all(axis=1)
        if valid.sum() < 3:
            LOG.debug(
                "Tag %d: only %d corners triangulated; skipping",
                tag_id,
                int(valid.sum()),
            )
            continue

        centroid = corners_3d[valid].mean(axis=0)
        rms_avg = float(np.mean(rms_values)) if rms_values else float("inf")
        tags.append(
            TriangulatedTag(tag_id, corners_3d, centroid, len(obs_list), rms_avg)
        )

    return tags


# ---------------------------------------------------------------------------
# Plane fit
# ---------------------------------------------------------------------------


def fit_plane(tags: list[TriangulatedTag]) -> PlaneFit | None:
    """Robust SVD plane fit through tag centroids with iterative outlier drop."""
    if len(tags) < MIN_POINTS_FOR_PLANE:
        return None

    points = np.stack([tag.centroid for tag in tags])
    active = list(range(len(points)))

    while len(active) >= MIN_POINTS_FOR_PLANE:
        pts = points[active]
        centroid = pts.mean(axis=0)
        centered = pts - centroid
        _, _, vh = sp_svd(centered, full_matrices=False, check_finite=False)
        normal = vh[-1]
        distances = np.abs(centered @ normal)
        median_dist = float(np.median(distances))

        if median_dist < 1e-12:
            rms = float(np.sqrt(np.mean(distances**2)))
            return PlaneFit(centroid, normal, vh[0], vh[1], rms, len(active))

        worst = int(np.argmax(distances))
        if distances[worst] <= PLANE_OUTLIER_FACTOR * median_dist:
            rms = float(np.sqrt(np.mean(distances**2)))
            return PlaneFit(centroid, normal, vh[0], vh[1], rms, len(active))

        active.pop(worst)

    return None


# ---------------------------------------------------------------------------
# Scale estimation
# ---------------------------------------------------------------------------


def estimate_scale(
    tags: list[TriangulatedTag], tag_size_cm: float
) -> ScaleEstimate | None:
    """Estimate cm-per-COLMAP-unit from the known physical AprilTag size.

    For every tag with all four corners triangulated, the four side lengths are
    measured (adjacent corners in the detection's cyclic order). The median
    across all measured sides is the observed tag size in COLMAP units; the
    known physical size then gives the absolute scale.

    Returns None if the tag size is invalid or no fully-triangulated tags exist.
    """
    if tag_size_cm <= 0 or not np.isfinite(tag_size_cm):
        LOG.warning("Ignoring invalid tag size: %s cm", tag_size_cm)
        return None

    side_lengths: list[float] = []
    for tag in tags:
        if not np.isfinite(tag.corners_3d).all():
            continue  # need all four corners to identify true sides
        corners = tag.corners_3d
        for i in range(CORNERS_PER_TAG):
            j = (i + 1) % CORNERS_PER_TAG
            side_lengths.append(float(np.linalg.norm(corners[j] - corners[i])))

    if not side_lengths:
        return None

    sides = np.asarray(side_lengths, dtype=float)
    sides = sides[np.isfinite(sides) & (sides > EPS_SCALE)]
    if sides.size == 0:
        return None

    median_side_colmap = float(np.median(sides))
    if median_side_colmap < EPS_SCALE:
        return None

    cm_per_colmap_unit = tag_size_cm / median_side_colmap
    return ScaleEstimate(
        tag_size_cm=float(tag_size_cm),
        median_tag_side_colmap=median_side_colmap,
        cm_per_colmap_unit=cm_per_colmap_unit,
        colmap_units_per_cm=1.0 / cm_per_colmap_unit,
        n_sides=int(sides.size),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def triangulate_apriltags_cli() -> None:
    """Parse CLI arguments and delegate to run_triangulation with plain values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--project-dir", default="colmap_project")
    parser.add_argument("-d", "--detections-dir", default="tfd_apriltag_output")
    parser.add_argument("-o", "--output-dir", default="tf_apriltag_position")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    run_triangulation(
        Path(args.project_dir),
        Path(args.detections_dir),
        Path(args.output_dir),
    )


def run_triangulation(
    project: Path,
    detections: Path,
    output: Path,
) -> None:
    """Run AprilTag 3D triangulation, plane fitting, and scale estimation.

    This is the entry point for callers that are not using the CLI.
    Configuration is loaded from calibration.json inside the detections
    directory (created with defaults on first run).
    """
    output.mkdir(parents=True, exist_ok=True)

    config: DetectConfig = load_calibration(detections, True)
    LOG.info(
        "Triangulation config: min_views=%d, rms_tolerance=%.3g px, "
        "tag_size_cm=%.3g cm",
        config.min_views,
        config.rms_tolerance,
        config.tag_size_cm,
    )

    observations, camera_centers, _camera_forwards = load_observations(
        project, detections
    )
    LOG.info(
        "Loaded %d tag observations across %d registered cameras",
        len(observations),
        len(camera_centers),
    )

    tags = triangulate_tags(observations, config.min_views, config.rms_tolerance)
    LOG.info("Triangulated %d tags", len(tags))
    if not tags:
        raise RuntimeError(
            "No tags were successfully triangulated; check min_views in "
            "calibration.json and the AprilTag JSON format."
        )

    plane = fit_plane(tags)
    if plane is None:
        LOG.warning(
            "Plane fit skipped: need >= %d valid tags (have %d).",
            MIN_POINTS_FOR_PLANE,
            len(tags),
        )
    else:
        LOG.info(
            "Plane fit: %d tags, rms=%.4g COLMAP units",
            plane.n_points,
            plane.rms_distance,
        )

    scale = estimate_scale(tags, config.tag_size_cm)
    if scale is None:
        LOG.warning(
            "Scale estimation skipped: no tags with all 4 corners triangulated "
            "(needed to measure the known %.3g cm side length).",
            config.tag_size_cm,
        )
    else:
        LOG.info(
            "Scale estimate: %.4g cm per COLMAP unit "
            "(median tag side = %.4g COLMAP units over %d sides, "
            "physical tag size = %.3g cm)",
            scale.cm_per_colmap_unit,
            scale.median_tag_side_colmap,
            scale.n_sides,
            scale.tag_size_cm,
        )

    # ---- Serialize -----------------------------------------------------
    plane_dict: dict | None = None
    if plane is not None:
        plane_dict = {
            "centroid": plane.centroid.tolist(),
            "normal": plane.normal.tolist(),
            "u": plane.u.tolist(),
            "v": plane.v.tolist(),
            "rms_distance": float(plane.rms_distance),
            "n_points": int(plane.n_points),
        }
        if scale is not None:
            plane_dict["rms_distance_cm"] = (
                float(plane.rms_distance) * scale.cm_per_colmap_unit
            )

    scale_dict: dict | None = None
    if scale is not None:
        scale_dict = {
            "method": "median AprilTag side length (known physical size)",
            "tag_size_cm": scale.tag_size_cm,
            "median_tag_side_colmap": scale.median_tag_side_colmap,
            "cm_per_colmap_unit": scale.cm_per_colmap_unit,
            "colmap_units_per_cm": scale.colmap_units_per_cm,
            "n_sides": scale.n_sides,
        }

    serializable = {
        "coordinate_frame": "COLMAP world",
        "scale": scale_dict,
        "tags": [
            {
                "tag_id": int(tag.tag_id),
                "centroid": tag.centroid.tolist(),
                "corners": [
                    (
                        None
                        if not np.isfinite(tag.corners_3d[i]).all()
                        else tag.corners_3d[i].tolist()
                    )
                    for i in range(CORNERS_PER_TAG)
                ],
                "n_views": int(tag.n_views),
                "rms_px": float(tag.rms_px),
            }
            for tag in tags
        ],
        "plane": plane_dict,
    }
    json_output = output / "apriltag_3d.json"
    json_output.write_text(json.dumps(serializable, indent=2))

    LOG.info("Results written to: %s", output.resolve())


if __name__ == "__main__":
    triangulate_apriltags_cli()
