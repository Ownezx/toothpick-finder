"""Triangulate AprilTag corners via COLMAP and fit a 3D plane.

Run: tf-triangulate-apriltags -p colmap_project -d tfd_apriltag_output

Reads <image>.json detections + the COLMAP sparse reconstruction. Each tag's
four corners are triangulated across views via DLT, then a plane is fit
through all tag centroids. The known physical side length gives the absolute
scale (cm per COLMAP unit). Config (tag_min_views, rms_tolerance, tag_size_cm)
comes from calibration.json in the detections directory (created on first
run). Results go to apriltag_3d.json; use tf-show-estimation to visualize.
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

LOG = logging.getLogger("triangulate_apriltags")

JSON_SUFFIX = ".json"
COLMAP_MODEL_FILES = ("cameras.bin", "cameras.txt")
APRILTAG_KEY = "april_tags"
CORNERS_PER_TAG = 4

# Numerical tolerances
EPS_CAM_DEPTH = 1e-8  # min camera-frame z to accept a projection
EPS_HOMOG = 1e-12  # min homogeneous |w| before dehomogenizing
EPS_SCALE = 1e-12  # min valid side length / degeneracy guard

# Plane fit: need >= 3 points; drop a point if its distance > 3x median.
MIN_POINTS_FOR_PLANE = 3
PLANE_OUTLIER_FACTOR = 3.0

# Diagnostic example caps
MAX_PROBLEM_EXAMPLES = 10
MAX_MISSING_EXAMPLES = 5


# -- Data containers --------------------------------------------------------
@dataclass
class TagObservation:
    """One AprilTag detection in one image."""

    image_name: str
    tag_id: int
    corners_2d: np.ndarray  # (4, 2) pixels, cyclic order
    corners_norm: np.ndarray  # (4, 2) normalized image coords
    camera: object  # pycolmap.Camera
    rotation: np.ndarray  # (3, 3) world->camera R
    translation: np.ndarray  # (3,) world->camera t


@dataclass
class TriangulatedTag:
    """Tag with triangulated corners; NaN rows mark failed corners."""

    tag_id: int
    corners_3d: np.ndarray  # (4, 3) COLMAP world frame
    centroid: np.ndarray  # (3,) mean of valid corners
    n_views: int  # images that observed the tag
    rms_px: float  # avg corner reprojection RMS (pixels)


@dataclass
class PlaneFit:
    """Robust SVD plane fit through tag centroids."""

    centroid: np.ndarray  # (3,) point on plane
    normal: np.ndarray  # (3,) unit normal
    u: np.ndarray  # (3,) first in-plane unit basis
    v: np.ndarray  # (3,) second in-plane unit basis
    rms_distance: float  # RMS centroid-to-plane distance (COLMAP units)
    n_points: int  # inliers kept in final fit


@dataclass
class ScaleEstimate:
    """Absolute scale from the known physical AprilTag side length."""

    tag_size_cm: float  # physical side (reference)
    median_tag_side_colmap: float  # observed median side in COLMAP units
    cm_per_colmap_unit: float  # multiply COLMAP distances by this -> cm
    colmap_units_per_cm: float  # inverse
    n_sides: int  # sample count for the median


# -- Loading ----------------------------------------------------------------
def _find_model_path(project: Path) -> Path:
    """Locate the first valid COLMAP sparse model under a project directory."""
    sparse = project / "sparse"
    if not sparse.is_dir():
        raise FileNotFoundError(
            f"COLMAP sparse directory not found: {sparse.resolve()}"
        )
    if any((sparse / n).is_file() for n in COLMAP_MODEL_FILES):
        return sparse
    models = sorted(
        (
            p
            for p in sparse.iterdir()
            if p.is_dir() and any((p / n).is_file() for n in COLMAP_MODEL_FILES)
        ),
        key=lambda p: p.name,
    )
    if not models:
        raise FileNotFoundError(
            f"No COLMAP model under {sparse.resolve()} "
            "(expected sparse/0/cameras.bin or cameras.txt)"
        )
    if len(models) > 1:
        LOG.warning("Multiple COLMAP models found; using %s", models[0])
    return models[0]


def _resolve_detection_json(detections_dir: Path, image_name: str) -> Path | None:
    """Find a detector JSON for the image (full COLMAP name, then basename)."""
    for candidate in (
        detections_dir / f"{image_name}{JSON_SUFFIX}",
        detections_dir / f"{Path(image_name).name}{JSON_SUFFIX}",
    ):
        if candidate.is_file():
            return candidate
    return None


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
) -> tuple[list[TagObservation], np.ndarray]:
    """Load AprilTag observations and camera centres from COLMAP + JSON files."""

    if not detections_dir.is_dir():
        raise FileNotFoundError(
            f"Detection directory not found: {detections_dir.resolve()}"
        )

    model_path = _find_model_path(project)
    LOG.info("Loading COLMAP model: %s", model_path.resolve())
    reconstruction = pycolmap.Reconstruction(str(model_path))

    observations: list[TagObservation] = []
    centers: list[np.ndarray] = []
    counts = dict.fromkeys(
        (
            "registered",
            "matched",
            "missing",
            "bad_json",
            "empty",
            "bad_tags",
            "bad_corners",
            "pose_skipped",
        ),
        0,
    )
    missing_ex: list[str] = []
    problem_ex: list[str] = []

    for image in reconstruction.images.values():
        counts["registered"] += 1
        name = image.name

        # Camera pose: computed for every registered image, even ones without JSON.
        camera = R = t = center = pose_error = None
        try:
            camera = reconstruction.cameras[image.camera_id]
            world_to_cam = image.cam_from_world()
            R = np.asarray(world_to_cam.rotation.matrix(), dtype=float)
            t = np.asarray(world_to_cam.translation, dtype=float).reshape(3)
            if not (
                R.shape == (3, 3) and np.all(np.isfinite(R)) and np.all(np.isfinite(t))
            ):
                raise ValueError("non-finite or malformed pose")
            # COLMAP: X_cam = R X_world + t  =>  world centre = -R^T t
            center = -R.T @ t
            if not np.all(np.isfinite(center)):
                raise ValueError("non-finite centre")
            centers.append(center)
        except Exception as exc:
            pose_error = exc
            problem_ex.append(f"{name}: pose ({type(exc).__name__}: {exc})")

        json_path = _resolve_detection_json(detections_dir, name)
        if json_path is None:
            counts["missing"] += 1
            missing_ex.append(name)
            continue
        counts["matched"] += 1

        try:
            payload = json.loads(json_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            counts["bad_json"] += 1
            problem_ex.append(f"{json_path.name}: {exc}")
            continue

        raw_tags = payload.get(APRILTAG_KEY) if isinstance(payload, dict) else None
        if not isinstance(raw_tags, list):
            counts["bad_json"] += 1
            problem_ex.append(f"{json_path.name}: missing '{APRILTAG_KEY}' array")
            continue
        if not raw_tags:
            counts["empty"] += 1
            continue
        if pose_error is not None:
            counts["pose_skipped"] += len(raw_tags)
            continue

        seen: set[int] = set()
        for entry in raw_tags:
            try:
                tag_id = int(entry[0])
                corners_2d = np.asarray(entry[1], dtype=float).reshape(
                    CORNERS_PER_TAG, 2
                )
                if not np.all(np.isfinite(corners_2d)):
                    raise ValueError("non-finite corners")
            except (TypeError, ValueError, IndexError) as exc:
                counts["bad_tags"] += 1
                problem_ex.append(f"{json_path.name}: bad tag ({exc})")
                continue

            if tag_id in seen:
                continue  # keep first detection per tag per image
            seen.add(tag_id)

            corners_norm = np.empty((CORNERS_PER_TAG, 2))
            ok = True
            for k in range(CORNERS_PER_TAG):
                n = _normalize_corner(camera, corners_2d[k])
                if n is None:
                    ok = False
                    break
                corners_norm[k] = n
            if not ok:
                counts["bad_corners"] += 1
                problem_ex.append(f"{json_path.name}, tag {tag_id}: bad corners")
                continue

            observations.append(
                TagObservation(name, tag_id, corners_2d, corners_norm, camera, R, t)
            )

    LOG.info(
        "Loading: %d images, %d matched, %d missing, %d bad JSON, "
        "%d empty, %d bad tags, %d bad corners, %d pose-skipped, "
        "%d usable observations, %d camera centres",
        counts["registered"],
        counts["matched"],
        counts["missing"],
        counts["bad_json"],
        counts["empty"],
        counts["bad_tags"],
        counts["bad_corners"],
        counts["pose_skipped"],
        len(observations),
        len(centers),
    )
    if missing_ex:
        LOG.warning(
            "Images without JSON (first %d): %s",
            MAX_MISSING_EXAMPLES,
            ", ".join(missing_ex[:MAX_MISSING_EXAMPLES]),
        )
    for ex in problem_ex[:MAX_PROBLEM_EXAMPLES]:
        LOG.warning("Detail: %s", ex)

    if not observations:
        raise RuntimeError(
            f"No observations loaded from {detections_dir.resolve()}.\n"
            f"Registered images: {counts['registered']}, "
            f"matched JSONs: {counts['matched']}, "
            f"missing JSONs: {counts['missing']}.\n"
            'Expected format: {"april_tags": [[id, [[x,y],...x4]], ...]}'
        )

    return observations, np.asarray(centers, dtype=float)


# -- Triangulation ----------------------------------------------------------
def _project_point(R, t, camera, X_world) -> np.ndarray | None:
    """Project a world point to pixels via COLMAP pose + camera model."""
    X_cam = R @ X_world + t
    if X_cam[2] <= EPS_CAM_DEPTH:  # behind / on the camera plane
        return None
    try:
        return np.asarray(camera.img_from_cam(X_cam.tolist()), dtype=float).reshape(2)
    except Exception:
        return None


def _triangulate_dlt(views) -> np.ndarray | None:
    """Linear triangulation (DLT) from normalized image coordinates.

    Each view (R, t, xy) contributes two rows:
        A[2i]   = xy_x * P[2] - P[0]
        A[2i+1] = xy_y * P[2] - P[1]
    where P = [R | t]. The right null vector of A (smallest right singular
    vector) is the homogeneous 3D point; divide by w to dehomogenize.
    """
    A = np.empty((2 * len(views), 4))
    for i, (R, t, xy) in enumerate(views):
        P = np.hstack([R, t.reshape(3, 1)])
        A[2 * i] = xy[0] * P[2] - P[0]
        A[2 * i + 1] = xy[1] * P[2] - P[1]

    X_h = sp_svd(A, full_matrices=False, check_finite=False)[2][-1]
    if abs(X_h[3]) < EPS_HOMOG:
        return None
    return X_h[:3] / X_h[3]


def _triangulate_corner_iterative(observations, corner_idx, tag_min_views, rms_tol_px):
    """Triangulate one corner; drop the worst view until reprojection RMS <= tol."""
    active = list(range(len(observations)))
    while len(active) >= tag_min_views:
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

        # Pixel-space reprojection error vs. the detected corner.
        errors = np.empty(len(active))
        for j, i in enumerate(active):
            proj = _project_point(
                observations[i].rotation,
                observations[i].translation,
                observations[i].camera,
                X,
            )
            errors[j] = (
                np.inf
                if proj is None
                else np.linalg.norm(proj - observations[i].corners_2d[corner_idx])
            )
        if not np.all(np.isfinite(errors)):
            return None

        rms = float(np.sqrt(np.mean(errors**2)))
        if rms <= rms_tol_px:
            return X, rms, active

        active.pop(int(np.argmax(errors)))  # discard the worst reprojection

    return None


def triangulate_tags(
    observations: list[TagObservation], tag_min_views: int, rms_tol_px: float
) -> list[TriangulatedTag]:
    """Group by tag ID; triangulate each tag's four corners."""
    by_tag: dict[int, list[TagObservation]] = {}
    for obs in observations:
        by_tag.setdefault(obs.tag_id, []).append(obs)

    tags: list[TriangulatedTag] = []
    for tag_id in sorted(by_tag):
        obs_list = by_tag[tag_id]
        if len(obs_list) < tag_min_views:
            continue

        corners_3d = np.full((CORNERS_PER_TAG, 3), np.nan)
        rms_values: list[float] = []
        for ci in range(CORNERS_PER_TAG):
            result = _triangulate_corner_iterative(
                obs_list, ci, tag_min_views, rms_tol_px
            )
            if result is None:
                continue
            X, rms, _ = result
            corners_3d[ci] = X
            rms_values.append(rms)

        # Need >= 3 valid corners to span the tag plane.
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


# -- Plane fit + scale ------------------------------------------------------
def fit_plane(tags: list[TriangulatedTag]) -> PlaneFit | None:
    """Robust plane fit: SVD on centered centroids, drop outliers > 3x median."""
    if len(tags) < MIN_POINTS_FOR_PLANE:
        return None

    points = np.stack([tag.centroid for tag in tags])
    active = list(range(len(points)))

    while len(active) >= MIN_POINTS_FOR_PLANE:
        pts = points[active]
        centroid = pts.mean(axis=0)
        # Smallest right singular vector of the centered points = plane normal.
        _, _, vh = sp_svd(pts - centroid, full_matrices=False, check_finite=False)
        normal = vh[-1]
        distances = np.abs((pts - centroid) @ normal)
        median_dist = float(np.median(distances))
        worst = int(np.argmax(distances))

        # Accept when the worst point is not far above the median distance.
        if (
            median_dist < EPS_HOMOG
            or distances[worst] <= PLANE_OUTLIER_FACTOR * median_dist
        ):
            rms = float(np.sqrt(np.mean(distances**2)))
            return PlaneFit(centroid, normal, vh[0], vh[1], rms, len(active))

        active.pop(worst)

    return None


def estimate_scale(
    tags: list[TriangulatedTag], tag_size_cm: float
) -> ScaleEstimate | None:
    """cm-per-COLMAP-unit from the known physical AprilTag side length.

    For tags with all four corners triangulated, measure the four side lengths
    (adjacent corners in detection order). The median across all sides is the
    observed tag size in COLMAP units; the ratio to the known physical size
    gives the absolute scale.
    """
    if tag_size_cm <= 0 or not np.isfinite(tag_size_cm):
        LOG.warning("Ignoring invalid tag size: %s cm", tag_size_cm)
        return None

    sides = np.array(
        [
            float(
                np.linalg.norm(
                    tag.corners_3d[(i + 1) % CORNERS_PER_TAG] - tag.corners_3d[i]
                )
            )
            for tag in tags
            if np.isfinite(tag.corners_3d).all()
            for i in range(CORNERS_PER_TAG)
        ]
    )
    sides = sides[np.isfinite(sides) & (sides > EPS_SCALE)]
    if sides.size == 0:
        return None

    median_side_colmap = float(np.median(sides))
    cm_per_colmap_unit = tag_size_cm / median_side_colmap
    return ScaleEstimate(
        tag_size_cm=float(tag_size_cm),
        median_tag_side_colmap=median_side_colmap,
        cm_per_colmap_unit=cm_per_colmap_unit,
        colmap_units_per_cm=1.0 / cm_per_colmap_unit,
        n_sides=int(sides.size),
    )


# -- Entry point ------------------------------------------------------------
def triangulate_apriltags_cli() -> None:
    """Parse CLI arguments and delegate to run_triangulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--project-dir", default="colmap_project")
    parser.add_argument("-d", "--detections-dir", default="tfd_apriltag_output")
    parser.add_argument("-o", "--output-dir", default="tf_apriltag_position")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_triangulation(
        Path(args.project_dir), Path(args.detections_dir), Path(args.output_dir)
    )


def run_triangulation(project: Path, detections: Path, output: Path) -> None:
    """AprilTag 3D triangulation + plane fit + scale estimation (non-CLI entry)."""
    output.mkdir(parents=True, exist_ok=True)

    config: DetectConfig = load_calibration(detections, True)
    LOG.info(
        "Config: tag_min_views=%d, rms_tolerance=%.3g px, tag_size_cm=%.3g cm",
        config.tag_min_views,
        config.rms_tolerance,
        config.tag_size_cm,
    )

    observations, centers = load_observations(project, detections)
    LOG.info(
        "Loaded %d tag observations across %d cameras", len(observations), len(centers)
    )

    tags = triangulate_tags(observations, config.tag_min_views, config.rms_tolerance)
    LOG.info("Triangulated %d tags", len(tags))
    if not tags:
        raise RuntimeError(
            "No tags triangulated; check tag_min_views in calibration.json and "
            "the AprilTag JSON format."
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
            "Scale skipped: no fully-triangulated tag to measure "
            "the known %.3g cm side.",
            config.tag_size_cm,
        )
    else:
        LOG.info(
            "Scale: %.4g cm per COLMAP unit "
            "(median side = %.4g COLMAP units over %d sides, "
            "physical size = %.3g cm)",
            scale.cm_per_colmap_unit,
            scale.median_tag_side_colmap,
            scale.n_sides,
            scale.tag_size_cm,
        )

    plane_dict = None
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

    scale_dict = (
        None
        if scale is None
        else {
            "method": "median AprilTag side length (known physical size)",
            "tag_size_cm": scale.tag_size_cm,
            "median_tag_side_colmap": scale.median_tag_side_colmap,
            "cm_per_colmap_unit": scale.cm_per_colmap_unit,
            "colmap_units_per_cm": scale.colmap_units_per_cm,
            "n_sides": scale.n_sides,
        }
    )

    serializable = {
        "coordinate_frame": "COLMAP world",
        "scale": scale_dict,
        "tags": [
            {
                "tag_id": int(tag.tag_id),
                "centroid": tag.centroid.tolist(),
                # NaN corners (failed triangulation) become null in JSON.
                "corners": [
                    None if not np.isfinite(c).all() else c.tolist()
                    for c in tag.corners_3d
                ],
                "n_views": int(tag.n_views),
                "rms_px": float(tag.rms_px),
            }
            for tag in tags
        ],
        "plane": plane_dict,
    }
    (output / "apriltag_3d.json").write_text(json.dumps(serializable, indent=2))
    LOG.info("Results written to: %s", output.resolve())


if __name__ == "__main__":
    triangulate_apriltags_cli()
