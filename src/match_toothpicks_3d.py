"""Match 2D toothpick detections across COLMAP images and fit 3D infinite lines.

Run: tf-match-toothpicks -p colmap_project -d tfd_toothpick_output

Each detection file is named <image-filename>.json and contains:
    {"lines": [[x1, y1, x2, y2], ...]}

Output 3D lines are infinite; 2D segment endpoints are observations only.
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
from scipy.spatial import cKDTree  # type: ignore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LOG = logging.getLogger("match_toothpicks")

JSON_SUFFIX = ".json"
COLMAP_MODEL_FILES = ("cameras.bin", "cameras.txt")

# Camera models with purely linear projection (no distortion) -> fast path.
PINHOLE_MODELS = frozenset({"PINHOLE", "SIMPLE_PINHOLE"})

# Numerical tolerances
EPS_UNIT = 1e-12
EPS_SEGMENT = 1e-6
EPS_CAM_DEPTH = 1e-8
EPS_DIRECTION = 1e-10
EPS_PARALLEL_SIN = float(np.sin(np.deg2rad(2.0)))

# 3D-line projection sampling (avoids fixed world-unit offsets in COLMAP scale)
LINE_MIN_OFFSET = 0.1
LINE_OFFSET_FRACTION = 0.1
LINE_SAMPLE_FRACTION = 0.25
LINE_SAMPLE_MIN = 0.01

# Matching defaults
DEFAULT_PIXEL_TOL = 8.0
DEFAULT_MIN_VIEWS = 2
DEFAULT_MAX_HYPOTHESES = 50_000

# Diagnostic example caps
MAX_PROBLEM_EXAMPLES = 10
MAX_MISSING_EXAMPLES = 5

# Plot style
PLOT_FIGSIZE = (13, 10)
PLOT_DPI = 200
PLOT_LINE_WIDTH = 2.8
PLOT_MARKER_SIZE = 95
PLOT_HALF_LINE_FRACTION = 0.65
PLOT_LABEL_OFFSET_FRACTION = 0.018
PLOT_MIN_SPAN = 0.1
PLOT_RADIUS_FRACTION = 0.55
PLOT_BOX_ASPECT = (1, 1, 1)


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

    R_all: np.ndarray  # (N, 3, 3)  rotation
    t_all: np.ndarray  # (N, 3)     translation
    p0_all: np.ndarray  # (N, 2)     segment start
    p1_all: np.ndarray  # (N, 2)     segment end
    image_ids: np.ndarray  # (N,) int64, one id per unique image
    image_names: list[str]  # len(image_names) unique names
    cameras: list  # per-observation pycolmap Camera
    pinhole_ok: bool  # all cameras are distortion-free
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
    """Project pixel to a unit 3D camera ray.

    pycolmap's cam_from_img returns 2D normalized image coordinates, so a
    third component z=1 is appended to form a bearing.
    """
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

        # Record pose for every registered image, even without a JSON file.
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


# ---------------------------------------------------------------------------
# Vectorized observation arrays
# ---------------------------------------------------------------------------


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
    detected endpoints is returned.  No finite-segment overlap test: distinct
    Hough fragments can represent the same physical toothpick.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        R_all = prep.R_all
        t_all = prep.t_all

        # Camera-space point and direction for every observation.
        pc = np.einsum("nij,j->ni", R_all, point) + t_all
        dc = np.einsum("nij,j->ni", R_all, direction)

        dc_z = dc[:, 2]
        pc_z = pc[:, 2]

        # Choose a sample parameter that keeps points in front of the camera;
        # this avoids arbitrary world-unit offsets in COLMAP scale.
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
            # Distortion-free cameras: fully vectorized linear projection.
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
            # Fall back to pycolmap per valid observation (distorted cameras).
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
    # Primary key = image_id, secondary key = error; first in each group wins.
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

    # Direct LAPACK call; 'gelsy' is fastest for over-determined systems.
    point = sp_lstsq(A, rhs, lapack_driver="gelsy", check_finite=False)[0]
    return point, direction


def _fit_line(obs_indices: list[int], observations: list[Observation]):
    """Least-squares intersection of all interpretation planes in obs_indices."""
    normals = np.vstack([observations[i].normal for i in obs_indices])
    centers = np.vstack([observations[i].center for i in obs_indices])

    rhs = np.einsum("ij,ij->i", normals, centers)
    point = sp_lstsq(normals, rhs, lapack_driver="gelsy", check_finite=False)[0]

    # Direction = smallest right-singular vector of the plane normals.
    _, _, vh = sp_svd(normals, full_matrices=False, check_finite=False)
    direction = _unit(vh[-1])

    # Re-anchor the point to the closest point to the world origin.
    point = point - direction * np.dot(point, direction)
    return point, direction


def match_lines(
    observations: list[Observation],
    pixel_tol: float = DEFAULT_PIXEL_TOL,
    min_views: int = DEFAULT_MIN_VIEWS,
    max_hypotheses: int = DEFAULT_MAX_HYPOTHESES,
):
    if not observations:
        return []

    prep = _prepare_observations(observations)
    if not prep.pinhole_ok:
        LOG.info(
            "Non-pinhole camera model(s) detected; projection falls back "
            "to per-observation pycolmap calls (slower)."
        )

    # Enumerate cross-image observation pairs as 3D-line hypotheses.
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

    # Greedy consensus: pick best-supported line, refit, re-evaluate, remove.
    results = []
    remaining = set(range(len(observations)))

    while remaining:
        best = None
        for h in hypotheses:
            # h.inliers already holds at most one observation per image,
            # so len(support) is the number of still-available views.
            support = [i for i in h.inliers if i in remaining]
            if len(support) >= min_views and (best is None or len(support) > best[0]):
                best = (len(support), support)

        if best is None:
            break

        support = best[1]
        point, direction = _fit_line(support, observations)

        # Refine against the infinite line, restricted to remaining observations.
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


def save_plot(results, observations, camera_centers, output: Path, show: bool = False):
    """Plot infinite toothpick lines and every available COLMAP camera centre."""
    import matplotlib.pyplot as plt

    camera_centers = np.asarray(camera_centers, dtype=float).reshape(-1, 3)
    if len(camera_centers) == 0:
        raise ValueError("No valid COLMAP camera centres are available to plot.")

    fig = plt.figure(figsize=PLOT_FIGSIZE)
    ax = fig.add_subplot(111, projection="3d")

    # Clip long lines for display using the scene's COLMAP scale.
    camera_min = camera_centers.min(axis=0)
    camera_max = camera_centers.max(axis=0)
    scene_span = max(float(np.max(camera_max - camera_min)), PLOT_MIN_SPAN)
    half_line_length = max(scene_span * PLOT_HALF_LINE_FRACTION, PLOT_MIN_SPAN)

    plotted_points = [camera_centers]
    line_segments = []
    for result in results:
        p = np.asarray(result["point"], dtype=float).reshape(3)
        d = _unit(np.asarray(result["direction"], dtype=float).reshape(3))
        q = (
            p[None, :]
            + np.array([-half_line_length, half_line_length])[:, None] * d[None, :]
        )
        line_segments.append(q)
        plotted_points.append(q)

    for idx, (result, q) in enumerate(zip(results, line_segments), 1):
        ax.plot(
            q[:, 0],
            q[:, 1],
            q[:, 2],
            linewidth=PLOT_LINE_WIDTH,
            label=f"Toothpick {idx} ({len(result['observations'])} views)",
        )

    ax.scatter(
        camera_centers[:, 0],
        camera_centers[:, 1],
        camera_centers[:, 2],
        s=PLOT_MARKER_SIZE,
        marker="^",
        alpha=0.95,
        edgecolors="black",
        linewidths=0.8,
        depthshade=False,
        label=f"COLMAP cameras ({len(camera_centers)})",
        zorder=10,
    )

    label_offset = scene_span * PLOT_LABEL_OFFSET_FRACTION
    for idx, (x, y, z) in enumerate(camera_centers, 1):
        ax.text(
            x,
            y,
            z + label_offset,
            f"C{idx}",
            fontsize=8,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

    # Median nearest-neighbour spacing via a KD-tree (O(N log N) not O(N^2)).
    spacing_text = "Median nearest-camera spacing: unavailable"
    if len(camera_centers) >= 2:
        tree = cKDTree(camera_centers)
        dists, _ = tree.query(camera_centers, k=2)
        nearest = dists[:, 1]
        nearest = nearest[np.isfinite(nearest)]
        if nearest.size:
            median_spacing = float(np.median(nearest))
            spacing_text = (
                f"Median nearest-camera spacing: {median_spacing:.4g} COLMAP units"
            )

    cloud = np.vstack(plotted_points)
    lower = cloud.min(axis=0)
    upper = cloud.max(axis=0)
    midpoint = (lower + upper) / 2.0
    max_range = max(float(np.max(upper - lower)), PLOT_MIN_SPAN)
    radius = max_range * PLOT_RADIUS_FRACTION

    ax.set_xlim(midpoint[0] - radius, midpoint[0] + radius)
    ax.set_ylim(midpoint[1] - radius, midpoint[1] + radius)
    ax.set_zlim(midpoint[2] - radius, midpoint[2] + radius)
    ax.set_box_aspect(PLOT_BOX_ASPECT)

    ax.set_xlabel("X (COLMAP units)")
    ax.set_ylabel("Y (COLMAP units)")
    ax.set_zlabel("Z (COLMAP units)")
    ax.set_title("Toothpick 3D infinite lines and registered COLMAP cameras")
    ax.text2D(
        0.02,
        0.97,
        spacing_text
        + "\nCOLMAP scale is arbitrary unless calibrated with a known distance.",
        transform=ax.transAxes,
        fontsize=9,
        va="top",
    )
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(output, dpi=PLOT_DPI, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--project-dir", default="colmap_project")
    parser.add_argument("-d", "--detections-dir", default="tfd_toothpick_output")
    parser.add_argument("-o", "--output-dir", default="tf_toothpick_position")
    parser.add_argument(
        "-s",
        "--show-figure",
        action="store_true",
        help="Show the generated figure interactively.",
    )
    parser.add_argument(
        "--pixel-tolerance",
        type=float,
        default=DEFAULT_PIXEL_TOL,
        help="Maximum endpoint distance from projected 3D line, in pixels.",
    )
    parser.add_argument(
        "--min-views",
        type=int,
        default=DEFAULT_MIN_VIEWS,
        help="Minimum distinct images required to accept a 3D line.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    project = Path(args.project_dir)
    detections = Path(args.detections_dir)
    output = Path(args.output_dir)
    show = args.show_figure

    output.mkdir(parents=True, exist_ok=True)

    observations, cameras = load_observations(project, detections)
    LOG.info("Loaded %d 2D segments from COLMAP-registered images", len(observations))

    results = match_lines(observations, args.pixel_tolerance, args.min_views)

    # Serialize infinite lines: point + direction per toothpick.
    serializable = []
    for idx, result in enumerate(results, 1):
        serializable.append(
            {
                "toothpick_id": idx,
                "point": result["point"].tolist(),
                "direction": result["direction"].tolist(),
                "observations": [
                    {
                        "image": observations[i].image_name,
                        "line_index": observations[i].line_index,
                    }
                    for i in result["observations"]
                ],
            }
        )

    json_output = output / "toothpick_lines_3d.json"
    json_output.write_text(
        json.dumps(
            {
                "coordinate_frame": "COLMAP world",
                "line_type": "infinite",
                "lines": serializable,
            },
            indent=2,
        )
    )

    plot_output = output / "toothpick_lines_3d.png"
    save_plot(results, observations, cameras, plot_output, show)

    LOG.info(
        "Found %d 3D toothpick lines. Results: %s",
        len(results),
        output.resolve(),
    )


if __name__ == "__main__":
    main()
