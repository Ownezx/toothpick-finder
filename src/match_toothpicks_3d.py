"""
Match 2D toothpick line detections across COLMAP images and fit 3D infinite lines.

Run:
    tf-match-toothpicks -p colmap_project -d tfd_toothpick_output

Detection JSON files are expected to be named <image-filename>.json
(for example IMG_3037.jpg.json) and contain:
    {"lines": [[x1, y1, x2, y2], ...]}

The reconstructed result is an INFINITE 3D supporting line for each toothpick.
2D segment endpoints are observations only and do not limit the 3D line.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap

LOG = logging.getLogger("match_toothpicks")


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


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)

    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("Degenerate or non-finite vector")

    return v / n


def _rotation_matrix(rotation) -> np.ndarray:
    """Convert a pycolmap rotation into a 3x3 matrix."""
    return np.asarray(rotation.matrix(), dtype=float)


def _camera_ray(camera, xy: np.ndarray) -> np.ndarray:
    """
    Convert an image pixel into a normalized 3D camera-coordinate ray.

    IMPORTANT:
    pycolmap Camera.cam_from_img() returns TWO normalized image-plane
    coordinates, not a three-dimensional ray.

    Therefore, we must convert:

        (x, y) -> (x, y, 1)

    before transforming the ray into world coordinates.
    """

    pixel = np.asarray(xy, dtype=float).reshape(2)

    normalized = camera.cam_from_img(pixel.tolist())

    if normalized is None:
        raise ValueError(f"cam_from_img returned None for pixel {pixel.tolist()}")

    coords = np.asarray(normalized, dtype=float).reshape(-1)

    if coords.size == 2:
        # Normalized image-plane coordinates.
        # Construct a bearing in camera coordinates.
        ray = np.array([coords[0], coords[1], 1.0], dtype=float)

    elif coords.size == 3:
        # Support API wrappers that return a 3D bearing directly.
        ray = coords

    else:
        raise ValueError(
            "Unexpected cam_from_img output. "
            f"Expected 2 or 3 coordinates, got {coords.size}. "
            f"Value: {coords}"
        )

    if not np.all(np.isfinite(ray)):
        raise ValueError(f"Non-finite camera ray returned: {ray}")

    return _unit(ray)


def _find_model_path(project: Path) -> Path:
    """Find the first valid COLMAP sparse model in a project directory."""

    sparse = project / "sparse"

    if not sparse.is_dir():
        raise FileNotFoundError(
            f"COLMAP sparse directory does not exist: {sparse.resolve()}"
        )

    direct_model = any(
        (sparse / name).is_file() for name in ("cameras.bin", "cameras.txt")
    )

    if direct_model:
        return sparse

    valid_models = sorted(
        (
            p
            for p in sparse.iterdir()
            if p.is_dir()
            and any((p / name).is_file() for name in ("cameras.bin", "cameras.txt"))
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
    """
    Resolve detector JSON by full COLMAP image name, then basename.

    Expected format:
        IMG_3037.jpg.json
    """

    candidates = (
        detections_dir / f"{image_name}.json",
        detections_dir / f"{Path(image_name).name}.json",
    )

    return next((candidate for candidate in candidates if candidate.is_file()), None)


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

        # Record the camera centre for every registered COLMAP image,
        # independently of whether a detection JSON exists or has lines.
        camera = None
        R = None
        t = None
        center = None
        pose_error = None
        try:
            camera = reconstruction.cameras[image.camera_id]
            cam_from_world = image.cam_from_world()
            R = _rotation_matrix(cam_from_world.rotation)
            t = np.asarray(cam_from_world.translation, dtype=float).reshape(3)

            if (
                R.shape != (3, 3)
                or not np.all(np.isfinite(R))
                or not np.all(np.isfinite(t))
            ):
                raise ValueError("Non-finite or malformed COLMAP camera pose")

            # COLMAP pose convention: X_camera = R * X_world + t.
            center = -R.T @ t
            if not np.all(np.isfinite(center)):
                raise ValueError("Computed camera centre is non-finite")
            camera_centers.append(center)
        except Exception as exc:
            pose_error = exc
            if len(problem_examples) < 10:
                problem_examples.append(
                    f"{name}: could not read COLMAP camera pose "
                    f"({type(exc).__name__}: {exc})"
                )

        json_path = _resolve_detection_json(detections_dir, name)

        if json_path is None:
            counts["missing_json"] += 1

            if len(missing_examples) < 5:
                missing_examples.append(name)

            continue

        counts["matched_json"] += 1

        # ---------------------------------------------------------
        # Load detector JSON
        # ---------------------------------------------------------

        try:
            payload = json.loads(json_path.read_text())

        except (OSError, json.JSONDecodeError) as exc:
            counts["json_errors"] += 1

            if len(problem_examples) < 10:
                problem_examples.append(f"{json_path.name}: cannot read JSON ({exc})")

            continue

        if not isinstance(payload, dict) or not isinstance(payload.get("lines"), list):
            counts["json_errors"] += 1

            if len(problem_examples) < 10:
                problem_examples.append(
                    f"{json_path.name}: expected a JSON object "
                    "containing a 'lines' array"
                )

            continue

        raw_lines = payload["lines"]

        if not raw_lines:
            counts["empty_json"] += 1
            continue

        # The camera centre has already been recorded above, even if this
        # image has no detection file. A valid pose is still required to
        # back-project this image's 2D line observations.
        if pose_error is not None:
            counts["invalid_rays"] += len(raw_lines)
            continue

        # ---------------------------------------------------------
        # Process individual 2D line segments
        # ---------------------------------------------------------

        for line_idx, raw in enumerate(raw_lines):
            # Validate segment.
            try:
                segment = np.asarray(raw, dtype=float).reshape(2, 2)

                if not np.all(np.isfinite(segment)):
                    raise ValueError("Segment contains NaN or infinity")

                if np.linalg.norm(segment[1] - segment[0]) < 1e-6:
                    raise ValueError("Segment endpoints are identical")

            except (TypeError, ValueError) as exc:
                counts["invalid_segments"] += 1

                if len(problem_examples) < 10:
                    problem_examples.append(
                        f"{json_path.name}, line {line_idx}: "
                        f"invalid segment ({exc}); "
                        "expected [x1, y1, x2, y2]"
                    )

                continue

            # -----------------------------------------------------
            # Back-project both endpoints into 3D camera rays.
            # -----------------------------------------------------

            try:
                ray1_cam = _camera_ray(camera, segment[0])

                ray2_cam = _camera_ray(camera, segment[1])

                # Transform camera-coordinate rays into world space.
                #
                # R maps world -> camera.
                # Therefore R.T maps camera -> world.

                ray1_world = R.T @ ray1_cam
                ray2_world = R.T @ ray2_cam

                # The two rays and the camera centre define
                # an interpretation plane.

                normal = _unit(np.cross(ray1_world, ray2_world))

                if not np.all(np.isfinite(normal)):
                    raise ValueError("Interpretation plane normal is not finite")

            except Exception as exc:
                counts["invalid_rays"] += 1

                if len(problem_examples) < 10:
                    problem_examples.append(
                        f"{json_path.name}, line {line_idx}: "
                        "cannot back-project endpoints into a valid "
                        f"interpretation plane "
                        f"({type(exc).__name__}: {exc}); "
                        f"pixels={segment.tolist()}, "
                        f"camera_id={image.camera_id}"
                    )

                continue

            observations.append(
                Observation(name, line_idx, segment, center, normal, camera, R, t)
            )

    # -------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------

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
        all_json = sorted(detections_dir.glob("*.json"))

        registered_names = [image.name for image in reconstruction.images.values()]

        json_names = [p.name for p in all_json]

        raise RuntimeError(
            "No usable 2D line observations were loaded.\n"
            f"COLMAP model: {model_path.resolve()}\n"
            f"Detection directory: {detections_dir.resolve()}\n"
            f"Registered COLMAP images: "
            f"{counts['registered_images']}\n"
            f"Matching JSON files: "
            f"{counts['matched_json']}\n"
            f"Missing JSON files: "
            f"{counts['missing_json']}\n"
            f"Empty JSON files: "
            f"{counts['empty_json']}\n"
            f"Malformed JSON files: "
            f"{counts['json_errors']}\n"
            f"Invalid line segments: "
            f"{counts['invalid_segments']}\n"
            f"Failed endpoint back-projections: "
            f"{counts['invalid_rays']}\n"
            f"JSON files present: {len(all_json)}\n"
            f"Example COLMAP image names: "
            f"{registered_names[:5]}\n"
            f"Example JSON filenames: "
            f"{json_names[:5]}\n"
            "Expected detector format: "
            '{"lines": [[x1, y1, x2, y2], ...]}\n'
            "The camera back-projection converts normalized 2D "
            "coordinates into 3D bearings [x, y, 1]. "
            "See the warnings above for individual failures."
        )

    if len(camera_centers) == 0:
        raise RuntimeError("No camera centres were loaded despite usable observations.")

    return observations, np.asarray(camera_centers)


def _project(obs: Observation, xyz: np.ndarray) -> np.ndarray | None:

    cam = obs.rotation @ xyz + obs.translation

    if cam[2] <= 1e-8:
        return None

    try:
        uv = obs.camera.img_from_cam(cam.tolist())

        return np.asarray(uv, dtype=float).reshape(2)

    except Exception:
        return None


def _line_observation_error(
    point: np.ndarray, direction: np.ndarray, obs: Observation, pixel_tol: float
) -> float | None:

    # A 3D infinite line projects to a 2D infinite line.
    #
    # Choose two points on the 3D line at positive camera depths.
    # This avoids using an arbitrary fixed world-unit offset because
    # COLMAP reconstructions generally have arbitrary scale.

    pc = obs.rotation @ point + obs.translation

    dc = obs.rotation @ direction

    if abs(dc[2]) < 1e-10:
        t0 = 0.0

    else:
        t0 = (max(0.1, abs(pc[2]) * 0.1) - pc[2]) / dc[2]

    delta = max(np.linalg.norm(pc + t0 * dc) * 0.25, 0.01)

    a = _project(obs, point + t0 * direction)

    b = _project(obs, point + (t0 + delta) * direction)

    if a is None or b is None or np.linalg.norm(b - a) < 1e-6:
        return None

    v = b - a
    v /= np.linalg.norm(v)

    p0, p1 = obs.segment

    # Both detected endpoints must lie close to the projected
    # infinite 3D line.
    #
    # There is intentionally NO finite-segment overlap test.
    # Different Hough fragments can represent the same toothpick.

    d0 = abs(v[0] * (p0[1] - a[1]) - v[1] * (p0[0] - a[0]))

    d1 = abs(v[0] * (p1[1] - a[1]) - v[1] * (p1[0] - a[0]))

    err = max(d0, d1)

    return err if err <= pixel_tol else None


def _intersection_of_planes(a: Observation, b: Observation):

    cross = np.cross(a.normal, b.normal)

    if np.linalg.norm(cross) < np.sin(np.deg2rad(2.0)):
        return None

    direction = _unit(cross)

    # Each interpretation plane satisfies:
    #
    # n . X = n . C
    #
    # The third equation constrains the point to the plane
    # perpendicular to the direction through the world origin.

    A = np.vstack([a.normal, b.normal, direction])

    rhs = np.array([a.normal @ a.center, b.normal @ b.center, 0.0])

    point = np.linalg.lstsq(A, rhs, rcond=None)[0]

    return point, direction


def _fit_line(obs_indices: list[int], observations: list[Observation]):

    # Least-squares intersection of all interpretation planes.
    #
    # Point: minimizes squared point-to-plane distance.
    # Direction: smallest right-singular vector of the plane normals.

    normals = np.vstack([observations[i].normal for i in obs_indices])

    centers = np.vstack([observations[i].center for i in obs_indices])

    rhs = np.einsum("ij,ij->i", normals, centers)

    point = np.linalg.lstsq(normals, rhs, rcond=None)[0]

    _, _, vh = np.linalg.svd(normals)

    direction = _unit(vh[-1])

    # Choose the closest point to the world origin along the line.
    # This gives the line a stable point representation.

    point = point - direction * np.dot(point, direction)

    return point, direction


def match_lines(
    observations: list[Observation],
    pixel_tol: float = 8.0,
    min_views: int = 2,
    max_hypotheses: int = 50000,
):

    # -------------------------------------------------------------
    # Generate candidate 3D lines.
    #
    # Every pair of interpretation planes from different images
    # produces a potential 3D line.
    # -------------------------------------------------------------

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

        inliers = []

        # Test candidate line against every 2D observation.

        for k, obs in enumerate(observations):
            err = _line_observation_error(point, direction, obs, pixel_tol)

            if err is not None:
                inliers.append(k)

        # At most one segment from each image can vote for
        # a particular physical toothpick.
        #
        # This prevents multiple Hough fragments in one image
        # from artificially increasing support.

        by_image = {}

        for k in inliers:
            name = observations[k].image_name

            err = _line_observation_error(point, direction, observations[k], pixel_tol)

            if name not in by_image or err < by_image[name][1]:
                by_image[name] = (k, err)

        unique = [value[0] for value in by_image.values()]

        if len(unique) >= min_views:
            hypotheses.append(Hypothesis(point, direction, unique, float(len(unique))))

    LOG.info("Generated %d valid 3D line hypotheses", len(hypotheses))

    # -------------------------------------------------------------
    # Greedy consensus.
    #
    # Repeatedly:
    #   1. Find the best-supported candidate.
    #   2. Refine its 3D line.
    #   3. Re-evaluate supporting observations.
    #   4. Remove assigned observations.
    #
    # Multiple Hough fragments from one toothpick can therefore
    # support the same reconstructed infinite line.
    # -------------------------------------------------------------

    results = []

    remaining = set(range(len(observations)))

    while remaining:
        best = None

        for h in hypotheses:
            support = [i for i in h.inliers if i in remaining]

            unique_views = len({observations[i].image_name for i in support})

            if unique_views >= min_views and (best is None or unique_views > best[0]):
                best = (unique_views, support)

        if best is None:
            break

        support = best[1]

        point, direction = _fit_line(support, observations)

        # Re-evaluate against the refined infinite line.
        # Keep only the best matching segment in each image.

        per_image = {}

        for i in list(remaining):
            err = _line_observation_error(point, direction, observations[i], pixel_tol)

            if err is not None:
                name = observations[i].image_name

                if name not in per_image or err < per_image[name][1]:
                    per_image[name] = (i, err)

        refined = [value[0] for value in per_image.values()]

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

    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Use the camera trajectory to establish the scene's natural COLMAP
    # scale. Toothpick lines are clipped for display only; their saved
    # point/direction representation remains mathematically infinite.
    camera_min = camera_centers.min(axis=0)
    camera_max = camera_centers.max(axis=0)
    camera_span = float(np.max(camera_max - camera_min))
    scene_span = max(camera_span, 0.1)
    half_line_length = max(scene_span * 0.65, 0.1)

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

    # Toothpick lines share exactly the same COLMAP world coordinate frame
    # as the camera centres.
    for idx, (result, q) in enumerate(zip(results, line_segments), 1):
        ax.plot(
            q[:, 0],
            q[:, 1],
            q[:, 2],
            linewidth=2.8,
            label=f"Toothpick {idx} ({len(result['observations'])} views)",
        )

    # Prominent camera markers and labels. Enumeration follows the order
    # of registered images in the COLMAP reconstruction.
    ax.scatter(
        camera_centers[:, 0],
        camera_centers[:, 1],
        camera_centers[:, 2],
        s=95,
        marker="^",
        alpha=0.95,
        edgecolors="black",
        linewidths=0.8,
        depthshade=False,
        label=f"COLMAP cameras ({len(camera_centers)})",
        zorder=10,
    )

    label_offset = scene_span * 0.018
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

    # Median nearest-neighbour camera spacing is a useful visual scale
    # reference, but remains in arbitrary COLMAP units.
    spacing_text = "Median nearest-camera spacing: unavailable"
    if len(camera_centers) >= 2:
        differences = camera_centers[:, None, :] - camera_centers[None, :, :]
        distances = np.linalg.norm(differences, axis=2)
        np.fill_diagonal(distances, np.inf)
        nearest = np.min(distances, axis=1)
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
    max_range = max(float(np.max(upper - lower)), 0.1)
    radius = max_range * 0.55

    ax.set_xlim(midpoint[0] - radius, midpoint[0] + radius)
    ax.set_ylim(midpoint[1] - radius, midpoint[1] + radius)
    ax.set_zlim(midpoint[2] - radius, midpoint[2] + radius)
    ax.set_box_aspect((1, 1, 1))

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
    fig.savefig(output, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("-p", "--project-dir", default="colmap_project")

    parser.add_argument("-d", "--detections-dir", default="tfd_toothpick_output")

    parser.add_argument("-o", "--output-dir", default="toothpick_3d")

    _ = parser.add_argument(
        "-s",
        "--show-figure",
        action="store_true",
        help="Shows the figure as they are generated.",
    )

    parser.add_argument(
        "--pixel-tolerance",
        type=float,
        default=8.0,
        help="Maximum endpoint distance from projected 3D line, in pixels.",
    )

    parser.add_argument(
        "--min-views",
        type=int,
        default=2,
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

    # -------------------------------------------------------------
    # Save 3D infinite lines to JSON.
    # -------------------------------------------------------------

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

    # -------------------------------------------------------------
    # Save 3D visualization.
    # -------------------------------------------------------------

    plot_output = output / "toothpick_lines_3d.png"

    save_plot(results, observations, cameras, plot_output, show)

    LOG.info("Found %d 3D toothpick lines. Results: %s", len(results), output.resolve())


if __name__ == "__main__":
    main()
