"""Match 2D toothpick detections across COLMAP images and fit 3D infinite lines.

Run: tf-match-toothpicks -p colmap_project -d tfd_toothpick_output

Each detection file is named <image-filename>.json and contains:
    {"lines": [[x1, y1, x2, y2], ...]}

Output 3D lines are infinite; 2D segment endpoints are observations only.

If the AprilTag plane result is available (default: tf_apriltag_position/
apriltag_3d.json), each toothpick's intersection with that plane is also
computed and reported as the physical "base" of the toothpick.

Matching parameters (toothpick_min_views, pixel_tolerance,
toothpick_max_hypotheses) come from calibration.json in the detections
directory (created with defaults on first run). Results are written to JSON;
use tf-show-estimation for the combined 3D plot.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
from scipy.linalg import lstsq as sp_lstsq
from scipy.linalg import svd as sp_svd

from config import DetectConfig, load_calibration

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LOG = logging.getLogger("match_toothpicks")

JSON_SUFFIX = ".json"
COLMAP_MODEL_FILES = ("cameras.bin", "cameras.txt")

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


def load_observations(
    project: Path, detections_dir: Path
) -> tuple[list[Observation], np.ndarray]:

    if not detections_dir.is_dir():
        raise FileNotFoundError(
            f"Detection directory does not exist: {detections_dir.resolve()}"
        )

    model_path = _find_model_path(project)
    LOG.info("Loading COLMAP model: %s", model_path.resolve())
    reconstruction = pycolmap.Reconstruction(str(model_path))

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

            # COLMAP: X_cam = R * X_world + t  =>  center = -R.T @ t
            center = -R.T @ t
            if not np.all(np.isfinite(center)):
                raise ValueError("Computed camera centre is non-finite")
            camera_centers.append(center)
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

        if pose_error is not None:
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
            except Exception as exc:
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

    return observations, np.asarray(camera_centers)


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
        image_ids[k] = image_id

    pinhole_ok = all(name in PINHOLE_MODELS for name in model_names)
    fx = fy = cx = cy = None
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
        n=n,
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
                except Exception:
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
    """One observation index per image: the minimum-error inlier."""
    valid = np.where(np.isfinite(errors))[0]
    if len(valid) == 0:
        return []
    order = valid[np.lexsort((errors[valid], image_ids[valid]))]
    ids_sorted = image_ids[order]
    first_mask = np.concatenate(([True], ids_sorted[1:] != ids_sorted[:-1]))
    return [int(order[k]) for k in np.where(first_mask)[0]]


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


def match_lines(
    observations: list[Observation],
    pixel_tol: float,
    min_views: int,
    max_hypotheses: int,
):
    if not observations:
        return []

    prep = _prepare_observations(observations)
    if not prep.pinhole_ok:
        LOG.info(
            "Non-pinhole camera model(s) detected; projection falls back "
            "to per-observation pycolmap calls (slower)."
        )

    pairs = []
    for i in range(len(observations)):
        for j in range(i + 1, len(observations)):
            if observations[i].image_name == observations[j].image_name:
                continue
            pairs.append((i, j))
            if len(pairs) >= max_hypotheses:
                break
        if len(pairs) >= max_hypotheses:
            break

    LOG.info("Generating 3D line hypotheses from %d observation pairs", len(pairs))

    hypotheses: list[Hypothesis] = []
    for i, j in pairs:
        candidate = _intersection_of_planes(observations[i], observations[j])
        if candidate is None:
            continue
        point, direction = candidate

        errors = _batch_line_errors(prep, point, direction, pixel_tol)
        inliers = _best_per_image(errors, prep.image_ids)
        if len(inliers) >= min_views:
            hypotheses.append(
                Hypothesis(point, direction, inliers, float(len(inliers)))
            )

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
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    run_matching(
        Path(args.project_dir),
        Path(args.detections_dir),
        Path(args.plane_dir),
        Path(args.output_dir),
    )


def run_matching(
    project: Path,
    detections: Path,
    plane_dir: Path,
    output: Path,
):
    """Run toothpick line matching and plane-intersection computation.

    This is the entry point for callers that are not using the CLI.
    Configuration is loaded from calibration.json inside the detections
    directory (created with defaults on first run).
    """
    output.mkdir(parents=True, exist_ok=True)

    config: DetectConfig = load_calibration(detections, True)
    LOG.info(
        "Matching config: toothpick_min_views=%d, pixel_tolerance=%.3g px, "
        "toothpick_max_hypotheses=%d",
        config.toothpick_min_views,
        config.pixel_tolerance,
        config.toothpick_max_hypotheses,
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

    observations, camera_centers = load_observations(project, detections)
    LOG.info(
        "Loaded %d 2D segments from COLMAP-registered images (%d cameras)",
        len(observations),
        len(camera_centers),
    )

    results = match_lines(
        observations,
        config.pixel_tolerance,
        config.toothpick_min_views,
        config.toothpick_max_hypotheses,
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
