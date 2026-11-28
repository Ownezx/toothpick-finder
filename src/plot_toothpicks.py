"""Combined 3D visualization of toothpick lines, AprilTags, and fitted plane.

Run: tf-show-estimation -p colmap_project

Loads camera poses from COLMAP plus saved results from tf-match-toothpicks
and tf-triangulate-apriltags. If AprilTag plane data is available, the scene
is rebased so the fitted plane lies at z=0 and cameras sit at z>0 (the JSON
files themselves stay in the original COLMAP frame). Toothpick "bases" — their
intersections with the plane — are shown as distinct markers, and each
toothpick is drawn as a finite segment starting at its base and extending
toward the camera side.

If the AprilTag result includes a scale estimate (cm per COLMAP unit, derived
from the known physical tag size), the plot is rendered in centimeters;
otherwise it stays in arbitrary COLMAP units and the toothpick length falls
back to a scene-relative value. The drawn toothpick length is taken from
calibration.json in the config directory (default: tfd_toothpick_output).
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial import cKDTree

from config import DetectConfig, load_calibration

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LOG = logging.getLogger("plot_toothpicks")

COLMAP_MODEL_FILES = ("cameras.bin", "cameras.txt")
TOOTHPICK_FILENAME = "toothpick_lines_3d.json"
APRILTAG_FILENAME = "apriltag_3d.json"

# Plot style
PLOT_FIGSIZE = (13, 10)
PLOT_DPI = 200
PLOT_LINE_WIDTH = 2.8
PLOT_MARKER_SIZE = 95
PLOT_TAG_MARKER_SIZE = 110
PLOT_HALF_LINE_FRACTION = 0.65  # only used as no-scale fallback
PLOT_LABEL_OFFSET_FRACTION = 0.018
PLOT_MIN_SPAN = 0.1
PLOT_RADIUS_FRACTION = 0.55
PLOT_BOX_ASPECT = (1, 1, 1)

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

PLOT_CAMERA_ARROW_FRACTION = 0.15
PLOT_CAMERA_ARROW_COLOR = "tab:orange"
PLOT_CAMERA_ARROW_HEAD = 0.25
PLOT_CAMERA_ARROW_WIDTH = 1.4

# Toothpick base (plane-intersection) marker
PLOT_INTERSECTION_MARKER = "o"
PLOT_INTERSECTION_SIZE = 70
PLOT_INTERSECTION_COLOR = "tab:red"
PLOT_INTERSECTION_EDGE_COLOR = "black"
PLOT_INTERSECTION_EDGE_WIDTH = 1.0
PLOT_INTERSECTION_LABEL_PREFIX = "B"

# Rebase / numeric
EPS_UNIT = 1e-12
EPS_PARALLEL = 1e-6
PLANE_Z = 0.0

# Unit labels
UNITS_CM = "cm"
UNITS_COLMAP = "COLMAP units"


@dataclass
class RebaseFrame:
    """Rigid transform: point -> R.T @ (p - origin); vector -> R.T @ v."""

    R: np.ndarray
    origin: np.ndarray

    def point(self, p: np.ndarray) -> np.ndarray:
        return self.R.T @ (np.asarray(p, dtype=float) - self.origin)

    def vector(self, v: np.ndarray) -> np.ndarray:
        return self.R.T @ np.asarray(v, dtype=float)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _find_model_path(project: Path) -> Path:
    sparse = project / "sparse"
    if not sparse.is_dir():
        raise FileNotFoundError(
            f"COLMAP sparse directory does not exist: {sparse.resolve()}"
        )
    if any((sparse / n).is_file() for n in COLMAP_MODEL_FILES):
        return sparse
    valid = sorted(
        (
            p
            for p in sparse.iterdir()
            if p.is_dir() and any((p / n).is_file() for n in COLMAP_MODEL_FILES)
        ),
        key=lambda p: p.name,
    )
    if not valid:
        raise FileNotFoundError(f"No COLMAP model found under {sparse.resolve()}.")
    return valid[0]


def load_cameras(project: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return camera centres and forward unit vectors from COLMAP."""
    model_path = _find_model_path(project)
    LOG.info("Loading COLMAP model: %s", model_path.resolve())
    reconstruction = pycolmap.Reconstruction(str(model_path))

    centers: list[np.ndarray] = []
    forwards: list[np.ndarray] = []
    for image in reconstruction.images.values():
        try:
            cam_from_world = image.cam_from_world()
            R = np.asarray(cam_from_world.rotation.matrix(), dtype=float)
            t = np.asarray(cam_from_world.translation, dtype=float).reshape(3)
            center = -R.T @ t
            forward = R[2, :]
            if np.all(np.isfinite(center)) and np.all(np.isfinite(forward)):
                centers.append(center)
                forwards.append(forward)
        except Exception as exc:
            LOG.warning("Skipping %s: %s", image.name, exc)

    if not centers:
        raise RuntimeError("No camera poses could be loaded from COLMAP.")

    return np.asarray(centers, dtype=float), np.asarray(forwards, dtype=float)


def load_toothpicks(directory: Path) -> list[dict] | None:
    path = directory / TOOTHPICK_FILENAME
    if not path.is_file():
        LOG.warning("Toothpick results not found at %s", path)
        return None
    data = json.loads(path.read_text())
    return data.get("lines", [])


def load_apriltags(
    directory: Path,
) -> tuple[list[dict], dict | None, dict | None] | None:
    path = directory / APRILTAG_FILENAME
    if not path.is_file():
        LOG.warning("AprilTag results not found at %s", path)
        return None
    data = json.loads(path.read_text())
    return data.get("tags", []), data.get("plane"), data.get("scale")


def _extract_scale_cm(scale_data: dict | None) -> float | None:
    """Return cm-per-COLMAP-unit from a scale block, or None if unavailable."""
    if not isinstance(scale_data, dict):
        return None
    value = scale_data.get("cm_per_colmap_unit")
    if value is None:
        return None
    try:
        value = float(value)
    except TypeError, ValueError:
        LOG.warning("Non-numeric cm_per_colmap_unit in AprilTag file; ignoring.")
        return None
    if not np.isfinite(value) or value <= 0:
        LOG.warning("Invalid cm_per_colmap_unit=%s; ignoring.", value)
        return None
    return value


# ---------------------------------------------------------------------------
# Rebase
# ---------------------------------------------------------------------------


def compute_rebase(plane: dict, camera_centers: np.ndarray) -> RebaseFrame:
    """Build a frame with the plane at z=0 and cameras on +z."""
    normal = np.asarray(plane["normal"], dtype=float)
    normal = normal / np.linalg.norm(normal)
    origin = np.asarray(plane["centroid"], dtype=float)
    u_hint = np.asarray(plane["u"], dtype=float)

    mean_offset = (camera_centers - origin).mean(axis=0)
    if float(np.dot(normal, mean_offset)) < 0.0:
        normal = -normal

    u = u_hint - normal * float(np.dot(u_hint, normal))
    if np.linalg.norm(u) < EPS_UNIT:
        tmp = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(tmp, normal))) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0])
        u = tmp - normal * float(np.dot(tmp, normal))
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    R = np.column_stack([u, v, normal])
    return RebaseFrame(R=R, origin=origin)


def _compute_intersection_old(
    point: np.ndarray,
    direction: np.ndarray,
    plane: dict | None,
) -> np.ndarray | None:
    """Fallback intersection when JSON does not include it."""
    if plane is None:
        return None
    pc = np.asarray(plane["centroid"], dtype=float)
    pn = np.asarray(plane["normal"], dtype=float)
    n = np.linalg.norm(pn)
    if n < EPS_UNIT:
        return None
    pn = pn / n
    denom = float(np.dot(pn, direction))
    if abs(denom) < EPS_PARALLEL:
        return None
    t = float(np.dot(pn, pc - point)) / denom
    if not np.isfinite(t):
        return None
    return point + t * direction


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def save_plot(
    camera_centers: np.ndarray,
    camera_forwards: np.ndarray,
    toothpicks: list[dict] | None,
    tags: list[dict] | None,
    plane: dict | None,
    rebase: RebaseFrame | None,
    scale_cm: float | None,
    toothpick_length_cm: float,
    output: Path,
    show: bool = False,
) -> None:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    # cm-per-COLMAP-unit; 1.0 keeps COLMAP units when no scale is available.
    scale = scale_cm if scale_cm is not None else 1.0
    units = UNITS_CM if scale_cm is not None else UNITS_COLMAP

    def xf_point(p):
        v = np.asarray(p, dtype=float)
        if rebase is not None:
            v = rebase.point(v)
        return v * scale

    def xf_vec(v):
        v = np.asarray(v, dtype=float)
        if rebase is not None:
            v = rebase.vector(v)
        return v  # direction only; magnitude set by caller

    centers = np.stack([xf_point(c) for c in camera_centers])
    forwards = np.stack([xf_vec(f) for f in camera_forwards])

    # -- Gather plot points ----------------------------------------------
    cloud_parts = [centers]
    tag_centroids_list: list[np.ndarray] = []
    if tags:
        for tag in tags:
            tag_centroids_list.append(xf_point(tag["centroid"]))
            corners = [c for c in tag["corners"] if c is not None]
            if corners:
                cloud_parts.append(np.stack([xf_point(c) for c in corners]))
        if tag_centroids_list:
            cloud_parts.append(np.stack(tag_centroids_list))

    # -- Toothpick segments ---------------------------------------------
    # Anchor = plane intersection; direction oriented toward +z (camera side).
    toothpick_segments: list[dict] = []
    intersection_points: list[tuple[np.ndarray, int]] = []
    if toothpicks:
        for tp in toothpicks:
            p_old = np.asarray(tp["point"], dtype=float).reshape(3)
            d_old = np.asarray(tp["direction"], dtype=float).reshape(3)
            d_old = d_old / np.linalg.norm(d_old)

            inter_old = tp.get("plane_intersection")
            if inter_old is not None:
                anchor_old = np.asarray(inter_old, dtype=float).reshape(3)
            else:
                anchor_old = _compute_intersection_old(p_old, d_old, plane)

            anchor = xf_point(anchor_old) if anchor_old is not None else xf_point(p_old)
            d_new = xf_vec(d_old)
            d_new = d_new / np.linalg.norm(d_new)

            # Only meaningful in the rebased frame (plane at z=0, cams on +z).
            if rebase is not None and d_new[2] < 0:
                d_new = -d_new

            toothpick_segments.append(
                {
                    "anchor": anchor,
                    "direction": d_new,
                    "n_views": len(tp.get("observations", [])),
                    "has_intersection": anchor_old is not None,
                    "toothpick_id": tp.get("toothpick_id", -1),
                }
            )
            if anchor_old is not None:
                intersection_points.append((anchor, tp.get("toothpick_id", -1)))

    if toothpick_segments:
        cloud_parts.extend(seg["anchor"] for seg in toothpick_segments)

    cloud = np.vstack(cloud_parts)
    lo = cloud.min(axis=0)
    hi = cloud.max(axis=0)
    scene_span = max(float(np.max(hi - lo)), PLOT_MIN_SPAN)
    label_offset = scene_span * PLOT_LABEL_OFFSET_FRACTION
    arrow_len = scene_span * PLOT_CAMERA_ARROW_FRACTION

    # Toothpick length: config value if scale is known, otherwise a
    # scene-relative fallback (matches the previous full-line span).
    if scale_cm is not None:
        toothpick_length = toothpick_length_cm
    else:
        toothpick_length = 2.0 * max(
            scene_span * PLOT_HALF_LINE_FRACTION, PLOT_MIN_SPAN
        )
        LOG.warning(
            "No scale available; drawing toothpicks with a scene-relative "
            "length instead of %.1f cm.",
            toothpick_length_cm,
        )

    fig = plt.figure(figsize=PLOT_FIGSIZE)
    ax = fig.add_subplot(111, projection="3d")

    # -- Plane (drawn first, behind everything) --------------------------
    if plane is not None and rebase is not None:
        half = scene_span * 0.5 * (1.0 + PLOT_PLANE_MARGIN_FRACTION)
        plane_corners = np.array(
            [
                [-half, -half, PLANE_Z],
                [half, -half, PLANE_Z],
                [half, half, PLANE_Z],
                [-half, half, PLANE_Z],
            ]
        )
        poly = Poly3DCollection(
            [plane_corners],
            facecolor=PLOT_PLANE_COLOR,
            edgecolor=PLOT_PLANE_EDGE_COLOR,
            linewidth=PLOT_PLANE_EDGE_WIDTH,
            alpha=PLOT_PLANE_ALPHA,
        )
        ax.add_collection3d(poly)
        ax.quiver(
            0.0,
            0.0,
            PLANE_Z,
            0.0,
            0.0,
            1.0,
            length=scene_span * PLOT_PLANE_NORMAL_FRACTION,
            normalize=True,
            color=PLOT_PLANE_NORMAL_COLOR,
            arrow_length_ratio=0.2,
            linewidth=1.4,
            label="Plane normal",
        )

    # -- Toothpick finite segments (from base, upward) -------------------
    for idx, seg in enumerate(toothpick_segments, 1):
        anchor = seg["anchor"]
        end = anchor + toothpick_length * seg["direction"]
        ax.plot(
            [anchor[0], end[0]],
            [anchor[1], end[1]],
            [anchor[2], end[2]],
            linewidth=PLOT_LINE_WIDTH,
            label=f"Toothpick {idx} ({seg['n_views']} views)",
        )

    # -- Toothpick bases (plane intersections) --------------------------
    if intersection_points:
        pts = np.stack([p for p, _ in intersection_points])
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            s=PLOT_INTERSECTION_SIZE,
            marker=PLOT_INTERSECTION_MARKER,
            color=PLOT_INTERSECTION_COLOR,
            edgecolors=PLOT_INTERSECTION_EDGE_COLOR,
            linewidths=PLOT_INTERSECTION_EDGE_WIDTH,
            alpha=0.95,
            depthshade=False,
            zorder=11,
            label=f"Toothpick bases ({len(pts)})",
        )
        for p, tid in intersection_points:
            ax.text(
                p[0],
                p[1],
                p[2] + label_offset,
                f"{PLOT_INTERSECTION_LABEL_PREFIX}{tid}",
                fontsize=8,
                fontweight="bold",
                ha="left",
                va="bottom",
                color=PLOT_INTERSECTION_COLOR,
            )

    # -- Tags ----------------------------------------------------------
    if tags:
        for tag in tags:
            corners_3d = [xf_point(c) for c in tag["corners"] if c is not None]
            if len(corners_3d) == 4:
                arr = np.stack(corners_3d)
                loop = np.vstack([arr, arr[0:1]])
                ax.plot(
                    loop[:, 0],
                    loop[:, 1],
                    loop[:, 2],
                    color=PLOT_TAG_SQUARE_COLOR,
                    linewidth=PLOT_TAG_SQUARE_WIDTH,
                )
        if tag_centroids_list:
            tag_centroids = np.stack(tag_centroids_list)
            ax.scatter(
                tag_centroids[:, 0],
                tag_centroids[:, 1],
                tag_centroids[:, 2],
                s=PLOT_TAG_MARKER_SIZE,
                marker="s",
                color=PLOT_TAG_SQUARE_COLOR,
                edgecolors="black",
                linewidths=0.8,
                alpha=0.9,
                depthshade=False,
                zorder=9,
                label=f"AprilTags ({len(tag_centroids)})",
            )
        for tag, c in zip(tags, tag_centroids_list):
            ax.text(
                c[0],
                c[1],
                c[2] + label_offset,
                f"{PLOT_TAG_LABEL_PREFIX}{tag['tag_id']}",
                fontsize=8,
                fontweight="bold",
                ha="left",
                va="bottom",
            )

    # -- Cameras -------------------------------------------------------
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
        s=PLOT_MARKER_SIZE,
        marker="^",
        alpha=0.95,
        edgecolors="black",
        linewidths=0.8,
        depthshade=False,
        label=f"COLMAP cameras ({len(centers)})",
        zorder=10,
    )
    ax.quiver(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
        forwards[:, 0],
        forwards[:, 1],
        forwards[:, 2],
        length=arrow_len,
        normalize=True,
        color=PLOT_CAMERA_ARROW_COLOR,
        arrow_length_ratio=PLOT_CAMERA_ARROW_HEAD,
        linewidth=PLOT_CAMERA_ARROW_WIDTH,
        label="Camera direction",
    )
    for idx, (x, y, z) in enumerate(centers, 1):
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

    # -- Camera spacing note -------------------------------------------
    spacing_text = "Median nearest-camera spacing: unavailable"
    if len(centers) >= 2:
        tree = cKDTree(centers)
        dists, _ = tree.query(centers, k=2)
        nearest = dists[:, 1]
        nearest = nearest[np.isfinite(nearest)]
        if nearest.size:
            median_spacing = float(np.median(nearest))
            spacing_text = (
                f"Median nearest-camera spacing: {median_spacing:.4g} {units}"
            )

    # -- Bounds --------------------------------------------------------
    midpoint = (lo + hi) / 2.0
    max_range = max(float(np.max(hi - lo)), PLOT_MIN_SPAN)
    radius = max_range * PLOT_RADIUS_FRACTION
    ax.set_xlim(midpoint[0] - radius, midpoint[0] + radius)
    ax.set_ylim(midpoint[1] - radius, midpoint[1] + radius)
    ax.set_zlim(midpoint[2] - radius, midpoint[2] + radius)
    ax.set_box_aspect(PLOT_BOX_ASPECT)

    n_toothpicks = len(toothpick_segments)
    n_bases = len(intersection_points)
    info_lines = [
        f"Cameras: {len(centers)}",
        f"Toothpicks: {n_toothpicks} ({n_bases} with plane bases)",
        f"AprilTags: {len(tags) if tags else 0}",
    ]
    if scale_cm is not None:
        info_lines.append(f"Scale: {scale_cm:.4g} cm per COLMAP unit")
        info_lines.append(f"Toothpick length: {toothpick_length_cm:.1f} cm")
    else:
        info_lines.append("Toothpick length: scene-relative (no scale)")
    if plane is not None:
        rms_colmap = float(plane["rms_distance"])
        rms_text = (
            f"rms={rms_colmap * scale:.4g} {units}"
            if scale_cm is not None
            else f"rms={rms_colmap:.4g} {units}"
        )
        info_lines.append(f"Plane fit: {plane['n_points']} tags, {rms_text}")
    info_lines.append(spacing_text)
    info_lines.append(
        "Frame: plane = z=0, cameras on +z."
        if rebase is not None
        else "Frame: original COLMAP world (no plane available)."
    )

    ax.set_xlabel(f"X ({units})")
    ax.set_ylabel(f"Y ({units})")
    ax.set_zlabel(f"Z ({units})")
    ax.set_title("Combined 3D estimation: cameras, toothpicks, tags, plane")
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


def show_estimation_cli() -> None:
    """Parse CLI arguments and delegate to run_show with plain values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--project-dir", default="colmap_project")
    parser.add_argument(
        "-t",
        "--toothpicks-dir",
        default="tf_toothpick_position",
        help="Directory containing toothpick_lines_3d.json.",
    )
    parser.add_argument(
        "-a",
        "--apriltags-dir",
        default="tf_apriltag_position",
        help="Directory containing apriltag_3d.json.",
    )
    parser.add_argument(
        "-c",
        "--config-dir",
        default="tfd_toothpick_output",
        help=(
            "Directory containing calibration.json (toothpick_length_cm, etc). "
            "If missing, defaults are used."
        ),
    )
    parser.add_argument("-o", "--output-dir", default="tf_estimation_plot")
    parser.add_argument(
        "-s",
        "--show-figure",
        action="store_true",
        help="Show the generated figure interactively.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    run_show(
        Path(args.project_dir),
        Path(args.toothpicks_dir),
        Path(args.apriltags_dir),
        Path(args.config_dir),
        Path(args.output_dir),
        args.show_figure,
    )


def run_show(
    project: Path,
    toothpicks_dir: Path,
    apriltags_dir: Path,
    config_dir: Path,
    output: Path,
    show: bool,
) -> None:
    """Build the combined 3D estimation plot.

    This is the entry point for callers that are not using the CLI.
    Configuration is loaded from calibration.json in `config_dir` when
    present; otherwise defaults are used.
    """
    output.mkdir(parents=True, exist_ok=True)

    try:
        config: DetectConfig = load_calibration(config_dir, create_if_missing=False)
        LOG.info("Loaded config from %s", (config_dir).resolve())
    except FileNotFoundError:
        config = DetectConfig()
        LOG.info(
            "No calibration.json at %s; using defaults.",
            (config_dir).resolve(),
        )

    LOG.info("Display config: toothpick_length_cm=%.3g cm", config.toothpick_length_cm)

    camera_centers, camera_forwards = load_cameras(project)
    LOG.info("Loaded %d COLMAP cameras", len(camera_centers))

    toothpicks = load_toothpicks(toothpicks_dir)
    apriltags = load_apriltags(apriltags_dir)
    tags = plane = None
    scale_data = None
    if apriltags is not None:
        tags, plane, scale_data = apriltags

    if toothpicks is None and tags is None:
        raise RuntimeError(
            "Neither toothpick nor AprilTag results were found. Run "
            "tf-match-toothpicks and/or tf-triangulate-apriltags first."
        )

    scale_cm = _extract_scale_cm(scale_data)
    if scale_cm is None:
        LOG.warning(
            "No usable scale in %s; plotting in COLMAP units.",
            (apriltags_dir / APRILTAG_FILENAME).resolve(),
        )
    else:
        LOG.info("Using scale %.4g cm per COLMAP unit (plot in cm).", scale_cm)

    rebase = compute_rebase(plane, camera_centers) if plane is not None else None
    if rebase is not None:
        LOG.info("Rebasing scene: plane -> z=0, cameras -> z>0")
    else:
        LOG.warning("No plane available; plotting in original COLMAP frame.")

    plot_output = output / "estimation_3d.png"
    save_plot(
        camera_centers,
        camera_forwards,
        toothpicks,
        tags,
        plane,
        rebase,
        scale_cm,
        config.toothpick_length_cm,
        plot_output,
        show,
    )
    LOG.info("Results written to: %s", output.resolve())
