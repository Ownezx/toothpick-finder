"""Triangulate AprilTag corners via COLMAP and fit a 3D plane.

Run: tf-triangulate-apriltags -p colmap_project -d tfd_apriltag_output

Reads AprilTag detections from <image-filename>.json (same convention as the
toothpick matcher) plus the COLMAP sparse reconstruction. Each tag's four
corners are triangulated across views via DLT, then a plane is fit through
all tag centroids. The plot rebases the scene so the plane lies at z=0 and
cameras sit at z>0; the JSON output stays in the original COLMAP frame.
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
from scipy.spatial import cKDTree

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

# Triangulation / plane defaults
DEFAULT_MIN_VIEWS = 2
DEFAULT_RMS_TOL_PX = 8.0
MIN_POINTS_FOR_PLANE = 3
PLANE_OUTLIER_FACTOR = 3.0  # drop a point if its distance > factor * median

# Plot style
PLOT_FIGSIZE = (13, 10)
PLOT_DPI = 200
PLOT_MARKER_SIZE = 95
PLOT_TAG_MARKER_SIZE = 110
PLOT_TAG_SQUARE_COLOR = "tab:green"
PLOT_TAG_SQUARE_WIDTH = 1.6
PLOT_TAG_LABEL_PREFIX = "T"
PLOT_PLANE_COLOR = "tab:blue"
PLOT_PLANE_ALPHA = 0.20
PLOT_PLANE_EDGE_COLOR = "tab:blue"
PLOT_PLANE_EDGE_WIDTH = 1.2
PLOT_PLANE_MARGIN_FRACTION = 0.10
PLOT_PLANE_NORMAL_FRACTION = 0.20
PLOT_PLANE_NORMAL_COLOR = "tab:blue"
PLOT_LABEL_OFFSET_FRACTION = 0.018
PLOT_MIN_SPAN = 0.1
PLOT_RADIUS_FRACTION = 0.55
PLOT_BOX_ASPECT = (1, 1, 1)
PLOT_CAMERA_ARROW_FRACTION = 0.15
PLOT_CAMERA_ARROW_COLOR = "tab:orange"
PLOT_CAMERA_ARROW_HEAD = 0.25
PLOT_CAMERA_ARROW_WIDTH = 1.4

# Diagnostic caps
MAX_PROBLEM_EXAMPLES = 10
MAX_MISSING_EXAMPLES = 5


@dataclass
class TagObservation:
    image_name: str
    tag_id: int
    corners_2d: np.ndarray  # (4, 2) pixels
    corners_norm: np.ndarray  # (4, 2) normalized image coords
    camera: object
    rotation: np.ndarray  # (3, 3) world -> camera
    translation: np.ndarray  # (3,)


@dataclass
class TriangulatedTag:
    tag_id: int
    corners_3d: np.ndarray  # (4, 3); NaN rows mark failed corners
    centroid: np.ndarray  # (3,)
    n_views: int
    rms_px: float


@dataclass
class PlaneFit:
    centroid: np.ndarray
    normal: np.ndarray
    u: np.ndarray
    v: np.ndarray
    rms_distance: float
    n_points: int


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

            # COLMAP: X_cam = R X_world + t  =>  center = -R.T @ t
            center = -R.T @ t
            if not np.all(np.isfinite(center)):
                raise ValueError("Computed camera centre is non-finite")

            # Camera looks down +z in camera frame; world forward = R.T @ e3 = R[2, :]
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
                # Same tag detected twice in one image; keep the first.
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
    """Linear triangulation from normalized image coords.

    views: iterable of (R (3,3), t (3,), xy_norm (2,)).
    Returns the 3D world point, or None for degenerate input.
    """
    A = np.empty((2 * len(views), 4))
    for i, (R, t, xy) in enumerate(views):
        P = np.hstack([R, t.reshape(3, 1)])  # (3, 4)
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
    """Triangulate one corner with iterative worst-error removal.

    Returns (X_world, rms_px, active_obs_indices) or None.
    """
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

        # Drop the worst view and retry.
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
            # Degenerate (all points collinear or coincident) — accept as-is.
            rms = float(np.sqrt(np.mean(distances**2)))
            return PlaneFit(centroid, normal, vh[0], vh[1], rms, len(active))

        worst = int(np.argmax(distances))
        if distances[worst] <= PLANE_OUTLIER_FACTOR * median_dist:
            rms = float(np.sqrt(np.mean(distances**2)))
            return PlaneFit(centroid, normal, vh[0], vh[1], rms, len(active))

        active.pop(worst)

    return None


# ---------------------------------------------------------------------------
# Rebase to plane frame
# ---------------------------------------------------------------------------


def rebase_to_plane_frame(
    tags: list[TriangulatedTag],
    plane: PlaneFit,
    camera_centers: np.ndarray,
    camera_forwards: np.ndarray,
) -> tuple[list[TriangulatedTag], PlaneFit, np.ndarray, np.ndarray]:
    """Rigid transform: fitted plane -> z=0 through origin, cameras -> z>0.

    Builds a right-handed frame (u, v, w) where w is the plane normal oriented
    toward the cameras, u/v span the plane. The plane's centroid becomes the
    origin. Returns new tags, a canonical plane in this frame, and transformed
    camera centres / forward vectors (directions are rotated only).
    """
    w = np.asarray(plane.normal, dtype=float)
    w = w / np.linalg.norm(w)

    mean_camera_offset = (camera_centers - plane.centroid).mean(axis=0)
    if float(np.dot(w, mean_camera_offset)) < 0.0:
        w = -w

    u = np.asarray(plane.u, dtype=float)
    u = u - w * float(np.dot(u, w))  # safety re-orthogonalization
    u = u / np.linalg.norm(u)
    v = np.cross(w, u)  # right-handed: u x v = w

    R = np.column_stack([u, v, w])  # columns = new basis expressed in old frame
    origin = plane.centroid

    def to_new(p: np.ndarray) -> np.ndarray:
        return R.T @ (np.asarray(p, dtype=float) - origin)

    def vec_to_new(v_old: np.ndarray) -> np.ndarray:
        return R.T @ np.asarray(v_old, dtype=float)

    new_centers = np.array([to_new(c) for c in camera_centers])
    new_forwards = np.array([vec_to_new(f) for f in camera_forwards])

    new_tags: list[TriangulatedTag] = []
    for tag in tags:
        new_corners = np.full_like(tag.corners_3d, np.nan)
        valid = np.isfinite(tag.corners_3d).all(axis=1)
        for i in np.where(valid)[0]:
            new_corners[i] = to_new(tag.corners_3d[i])
        new_tags.append(
            TriangulatedTag(
                tag_id=tag.tag_id,
                corners_3d=new_corners,
                centroid=to_new(tag.centroid),
                n_views=tag.n_views,
                rms_px=tag.rms_px,
            )
        )

    # The plane in the new frame is exactly z=0 with normal +z.
    canonical_plane = PlaneFit(
        centroid=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        u=np.array([1.0, 0.0, 0.0]),
        v=np.array([0.0, 1.0, 0.0]),
        rms_distance=plane.rms_distance,
        n_points=plane.n_points,
    )

    return new_tags, canonical_plane, new_centers, new_forwards


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def save_plot(
    tags: list[TriangulatedTag],
    plane: PlaneFit | None,
    camera_centers: np.ndarray,
    camera_forwards: np.ndarray,
    output: Path,
    show: bool = False,
    frame_label: str = "COLMAP",
) -> None:
    """Render cameras, camera optical axes, tag squares/centroids, and plane."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    camera_centers = np.asarray(camera_centers, dtype=float).reshape(-1, 3)
    camera_forwards = np.asarray(camera_forwards, dtype=float).reshape(-1, 3)
    if len(camera_centers) == 0:
        raise ValueError("No camera centres available to plot.")
    if len(camera_forwards) != len(camera_centers):
        raise ValueError(
            "camera_forwards and camera_centers must have the same length "
            f"({len(camera_forwards)} != {len(camera_centers)})"
        )

    # Scene span from every plotted point so all markers/lines share a scale.
    all_pts = [camera_centers]
    if tags:
        all_pts.append(np.stack([tag.centroid for tag in tags]))
        for tag in tags:
            valid = np.isfinite(tag.corners_3d).all(axis=1)
            if valid.any():
                all_pts.append(tag.corners_3d[valid])
    cloud = np.vstack(all_pts)
    lo = cloud.min(axis=0)
    hi = cloud.max(axis=0)
    scene_span = max(float(np.max(hi - lo)), PLOT_MIN_SPAN)
    label_offset = scene_span * PLOT_LABEL_OFFSET_FRACTION
    arrow_len = scene_span * PLOT_CAMERA_ARROW_FRACTION

    fig = plt.figure(figsize=PLOT_FIGSIZE)
    ax = fig.add_subplot(111, projection="3d")

    # Plane patch (drawn first so tag/camera markers sit on top).
    if plane is not None:
        uv = (cloud - plane.centroid) @ np.column_stack([plane.u, plane.v])
        u_min, v_min = uv.min(axis=0)
        u_max, v_max = uv.max(axis=0)
        margin = PLOT_PLANE_MARGIN_FRACTION * max(u_max - u_min, v_max - v_min)
        u_min -= margin
        u_max += margin
        v_min -= margin
        v_max += margin
        corners_uv = np.array(
            [[u_min, v_min], [u_max, v_min], [u_max, v_max], [u_min, v_max]]
        )
        basis = np.column_stack([plane.u, plane.v])  # (3, 2)
        corners_3d = plane.centroid + corners_uv @ basis.T
        poly = Poly3DCollection(
            [corners_3d],
            facecolor=PLOT_PLANE_COLOR,
            edgecolor=PLOT_PLANE_EDGE_COLOR,
            linewidth=PLOT_PLANE_EDGE_WIDTH,
            alpha=PLOT_PLANE_ALPHA,
        )
        ax.add_collection3d(poly)

        # Plane normal arrow from centroid.
        ax.quiver(
            plane.centroid[0],
            plane.centroid[1],
            plane.centroid[2],
            plane.normal[0],
            plane.normal[1],
            plane.normal[2],
            length=scene_span * PLOT_PLANE_NORMAL_FRACTION,
            normalize=True,
            color=PLOT_PLANE_NORMAL_COLOR,
            arrow_length_ratio=0.2,
            linewidth=1.4,
            label="Plane normal",
        )

    # Tag squares (closed loops of the 4 triangulated corners).
    for tag in tags:
        valid = np.isfinite(tag.corners_3d).all(axis=1)
        if valid.all():
            loop = np.vstack([tag.corners_3d, tag.corners_3d[0:1]])
            ax.plot(
                loop[:, 0],
                loop[:, 1],
                loop[:, 2],
                color=PLOT_TAG_SQUARE_COLOR,
                linewidth=PLOT_TAG_SQUARE_WIDTH,
            )

    # Tag centroids + labels.
    if tags:
        centroids = np.stack([tag.centroid for tag in tags])
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            centroids[:, 2],
            s=PLOT_TAG_MARKER_SIZE,
            marker="s",
            color=PLOT_TAG_SQUARE_COLOR,
            edgecolors="black",
            linewidths=0.8,
            alpha=0.9,
            depthshade=False,
            zorder=9,
            label=f"AprilTags ({len(tags)})",
        )
        for tag in tags:
            x, y, z = tag.centroid
            ax.text(
                x,
                y,
                z + label_offset,
                f"{PLOT_TAG_LABEL_PREFIX}{tag.tag_id}",
                fontsize=8,
                fontweight="bold",
                ha="left",
                va="bottom",
            )

    # Cameras.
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
    ax.quiver(
        camera_centers[:, 0],
        camera_centers[:, 1],
        camera_centers[:, 2],
        camera_forwards[:, 0],
        camera_forwards[:, 1],
        camera_forwards[:, 2],
        length=arrow_len,
        normalize=True,
        color=PLOT_CAMERA_ARROW_COLOR,
        arrow_length_ratio=PLOT_CAMERA_ARROW_HEAD,
        linewidth=PLOT_CAMERA_ARROW_WIDTH,
        label="Camera direction",
    )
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

    # Median nearest-camera spacing via KD-tree (O(N log N)).
    spacing_text = "Median nearest-camera spacing: unavailable"
    if len(camera_centers) >= 2:
        tree = cKDTree(camera_centers)
        dists, _ = tree.query(camera_centers, k=2)
        nearest = dists[:, 1]
        nearest = nearest[np.isfinite(nearest)]
        if nearest.size:
            median_spacing = float(np.median(nearest))
            spacing_text = f"Median nearest-camera spacing: {median_spacing:.4g} {frame_label} units"

    # Bounds.
    midpoint = (lo + hi) / 2.0
    max_range = max(float(np.max(hi - lo)), PLOT_MIN_SPAN)
    radius = max_range * PLOT_RADIUS_FRACTION
    ax.set_xlim(midpoint[0] - radius, midpoint[0] + radius)
    ax.set_ylim(midpoint[1] - radius, midpoint[1] + radius)
    ax.set_zlim(midpoint[2] - radius, midpoint[2] + radius)
    ax.set_box_aspect(PLOT_BOX_ASPECT)

    info_lines = [
        f"Cameras: {len(camera_centers)}",
        f"AprilTags: {len(tags)}",
    ]
    if plane is not None:
        info_lines.append(
            f"Plane fit: {plane.n_points} tags, "
            f"rms={plane.rms_distance:.4g} {frame_label} units"
        )
    info_lines.append(spacing_text)
    info_lines.append(
        "Plot frame: plane = z=0, camera side = +z."
        if frame_label != "COLMAP"
        else "COLMAP scale is arbitrary unless calibrated."
    )

    ax.set_xlabel(f"X ({frame_label} units)")
    ax.set_ylabel(f"Y ({frame_label} units)")
    ax.set_zlabel(f"Z ({frame_label} units)")
    ax.set_title("Triangulated AprilTags and fitted plane")
    ax.text2D(
        0.02,
        0.97,
        "\n".join(info_lines),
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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--project-dir", default="colmap_project")
    parser.add_argument("-d", "--detections-dir", default="tfd_apriltag_output")
    parser.add_argument("-o", "--output-dir", default="tf_apriltag_position")
    parser.add_argument(
        "-s",
        "--show-figure",
        action="store_true",
        help="Show the generated figure interactively.",
    )
    parser.add_argument(
        "--min-views",
        type=int,
        default=DEFAULT_MIN_VIEWS,
        help="Minimum number of images required to triangulate a tag corner.",
    )
    parser.add_argument(
        "--rms-tolerance",
        type=float,
        default=DEFAULT_RMS_TOL_PX,
        help="Max corner reprojection RMS (pixels) before dropping a view.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    project = Path(args.project_dir)
    detections = Path(args.detections_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    observations, camera_centers, camera_forwards = load_observations(
        project, detections
    )
    LOG.info(
        "Loaded %d tag observations across %d registered cameras",
        len(observations),
        len(camera_centers),
    )

    tags = triangulate_tags(observations, args.min_views, args.rms_tolerance)
    LOG.info("Triangulated %d tags", len(tags))
    if not tags:
        raise RuntimeError(
            "No tags were successfully triangulated; check --min-views and "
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

    # Serialize results to JSON (COLMAP world frame).
    serializable = {
        "coordinate_frame": "COLMAP world",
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
        "plane": None
        if plane is None
        else {
            "centroid": plane.centroid.tolist(),
            "normal": plane.normal.tolist(),
            "u": plane.u.tolist(),
            "v": plane.v.tolist(),
            "rms_distance": float(plane.rms_distance),
            "n_points": int(plane.n_points),
        },
    }
    json_output = output / "apriltag_3d.json"
    json_output.write_text(json.dumps(serializable, indent=2))

    # Rebase the scene so the fitted plane lies at z=0 with cameras at z>0.
    if plane is not None:
        plot_tags, plot_plane, plot_centers, plot_forwards = rebase_to_plane_frame(
            tags, plane, camera_centers, camera_forwards
        )
        frame_label = "plane-frame"
    else:
        plot_tags, plot_plane, plot_centers, plot_forwards = (
            tags,
            None,
            camera_centers,
            camera_forwards,
        )
        frame_label = "COLMAP"

    plot_output = output / "apriltag_3d.png"
    save_plot(
        plot_tags,
        plot_plane,
        plot_centers,
        plot_forwards,
        plot_output,
        args.show_figure,
        frame_label=frame_label,
    )

    LOG.info("Results written to: %s", output.resolve())


if __name__ == "__main__":
    main()
