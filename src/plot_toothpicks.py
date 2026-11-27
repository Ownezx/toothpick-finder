"""Combined 3D visualization of toothpick lines, AprilTags, and fitted plane.

Run: tf-show-estimation -p colmap_project

Loads camera poses from COLMAP plus saved results from tf-match-toothpicks
and tf-triangulate-apriltags. If AprilTag plane data is available, the scene
is rebased so the fitted plane lies at z=0 and cameras sit at z>0 (the JSON
files themselves stay in the original COLMAP frame).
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

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LOG = logging.getLogger("show_estimation")

COLMAP_MODEL_FILES = ("cameras.bin", "cameras.txt")
TOOTHPICK_FILENAME = "toothpick_lines_3d.json"
APRILTAG_FILENAME = "apriltag_3d.json"

# Plot style
PLOT_FIGSIZE = (13, 10)
PLOT_DPI = 200
PLOT_LINE_WIDTH = 2.8
PLOT_MARKER_SIZE = 95
PLOT_TAG_MARKER_SIZE = 110
PLOT_HALF_LINE_FRACTION = 0.65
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

# Rebase
EPS_UNIT = 1e-12
EPS_PARALLEL = 1e-6
PLANE_Z = 0.0


@dataclass
class RebaseFrame:
    """Rigid transform: old -> new. Point: R.T @ (p - origin). Vec: R.T @ v."""

    R: np.ndarray  # (3, 3) columns are new basis in old frame
    origin: np.ndarray  # (3,) origin in old frame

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


def load_apriltags(directory: Path) -> tuple[list[dict], dict | None] | None:
    path = directory / APRILTAG_FILENAME
    if not path.is_file():
        LOG.warning("AprilTag results not found at %s", path)
        return None
    data = json.loads(path.read_text())
    return data.get("tags", []), data.get("plane")


# ---------------------------------------------------------------------------
# Rebase
# ---------------------------------------------------------------------------


def compute_rebase(plane: dict, camera_centers: np.ndarray) -> RebaseFrame:
    """Build a frame with the plane at z=0 and cameras on +z."""
    normal = np.asarray(plane["normal"], dtype=float)
    normal /= np.linalg.norm(normal)
    origin = np.asarray(plane["centroid"], dtype=float)
    u_hint = np.asarray(plane["u"], dtype=float)

    # Orient plane normal toward the cameras so cameras end up on +z.
    mean_offset = (camera_centers - origin).mean(axis=0)
    if float(np.dot(normal, mean_offset)) < 0.0:
        normal = -normal

    # Orthonormal basis (u, v, w = normal), right-handed: u x v = w.
    u = u_hint - normal * float(np.dot(u_hint, normal))
    if np.linalg.norm(u) < EPS_UNIT:
        # Fallback: pick any axis orthogonal to normal.
        tmp = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(tmp, normal))) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0])
        u = tmp - normal * float(np.dot(tmp, normal))
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    R = np.column_stack([u, v, normal])
    return RebaseFrame(R=R, origin=origin)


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
    output: Path,
    show: bool = False,
) -> None:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    # Apply rebase to every point (identity if rebase is None).
    def xf_point(p):
        return rebase.point(p) if rebase is not None else np.asarray(p, dtype=float)

    def xf_vec(v):
        return rebase.vector(v) if rebase is not None else np.asarray(v, dtype=float)

    centers = np.stack([xf_point(c) for c in camera_centers])
    forwards = np.stack([xf_vec(f) for f in camera_forwards])

    # -- Gather plot points to establish scene span -----------------------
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

    # Toothpick anchors (rebased).
    toothpick_segments: list[tuple[np.ndarray, np.ndarray, int]] = []
    if toothpicks:
        for tp in toothpicks:
            p_new = xf_point(tp["point"])
            d_new = xf_vec(tp["direction"])
            d_new /= np.linalg.norm(d_new)
            toothpick_segments.append((p_new, d_new, len(tp.get("observations", []))))

    cloud = np.vstack(cloud_parts)
    lo = cloud.min(axis=0)
    hi = cloud.max(axis=0)
    scene_span = max(float(np.max(hi - lo)), PLOT_MIN_SPAN)
    label_offset = scene_span * PLOT_LABEL_OFFSET_FRACTION
    arrow_len = scene_span * PLOT_CAMERA_ARROW_FRACTION
    half_line_length = max(scene_span * PLOT_HALF_LINE_FRACTION, PLOT_MIN_SPAN)

    fig = plt.figure(figsize=PLOT_FIGSIZE)
    ax = fig.add_subplot(111, projection="3d")

    # -- Plane (drawn first, behind everything) ---------------------------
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

    # -- Toothpick lines --------------------------------------------------
    for idx, (p, d, n_views) in enumerate(toothpick_segments, 1):
        # Anchor at intersection with z = PLANE_Z (rebased frame).
        if rebase is not None and abs(d[2]) > EPS_PARALLEL:
            t = (PLANE_Z - p[2]) / d[2]
            anchor = p + t * d
        elif rebase is not None:
            anchor = p.copy()
            anchor[2] = PLANE_Z
        else:
            anchor = p - float(np.dot(p, d)) * d
        seg = np.stack([anchor - half_line_length * d, anchor + half_line_length * d])
        ax.plot(
            seg[:, 0],
            seg[:, 1],
            seg[:, 2],
            linewidth=PLOT_LINE_WIDTH,
            label=f"Toothpick {idx} ({n_views} views)",
        )

    # -- Tag squares + centroids + labels ---------------------------------
    if tags:
        for tag in tags:
            corners_3d = [xf_point(c) for c in tag["corners"] if c is not None]
            if len(corners_3d) == 4:
                loop = np.vstack([np.stack(corners_3d), np.stack(corners_3d)[0:1]])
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

    # -- Cameras ----------------------------------------------------------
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

    # -- Camera spacing note ----------------------------------------------
    spacing_text = "Median nearest-camera spacing: unavailable"
    if len(centers) >= 2:
        tree = cKDTree(centers)
        dists, _ = tree.query(centers, k=2)
        nearest = dists[:, 1]
        nearest = nearest[np.isfinite(nearest)]
        if nearest.size:
            median_spacing = float(np.median(nearest))
            spacing_text = (
                f"Median nearest-camera spacing: {median_spacing:.4g} scene units"
            )

    # -- Bounds -----------------------------------------------------------
    midpoint = (lo + hi) / 2.0
    max_range = max(float(np.max(hi - lo)), PLOT_MIN_SPAN)
    radius = max_range * PLOT_RADIUS_FRACTION
    ax.set_xlim(midpoint[0] - radius, midpoint[0] + radius)
    ax.set_ylim(midpoint[1] - radius, midpoint[1] + radius)
    ax.set_zlim(midpoint[2] - radius, midpoint[2] + radius)
    ax.set_box_aspect(PLOT_BOX_ASPECT)

    info_lines = [
        f"Cameras: {len(centers)}",
        f"Toothpicks: {len(toothpick_segments)}",
        f"AprilTags: {len(tags) if tags else 0}",
    ]
    if plane is not None:
        info_lines.append(
            f"Plane fit: {plane['n_points']} tags, "
            f"rms={plane['rms_distance']:.4g} COLMAP units"
        )
    info_lines.append(spacing_text)
    info_lines.append(
        "Frame: plane = z=0, cameras on +z."
        if rebase is not None
        else "Frame: original COLMAP world (no plane available)."
    )

    ax.set_xlabel("X (scene units)")
    ax.set_ylabel("Y (scene units)")
    ax.set_zlabel("Z (scene units)")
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


def main() -> None:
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
    parser.add_argument("-o", "--output-dir", default="tf_estimation_plot")
    parser.add_argument(
        "-s",
        "--show-figure",
        action="store_true",
        help="Show the generated figure interactively.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    project = Path(args.project_dir)
    toothpicks_dir = Path(args.toothpicks_dir)
    apriltags_dir = Path(args.apriltags_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    camera_centers, camera_forwards = load_cameras(project)
    LOG.info("Loaded %d COLMAP cameras", len(camera_centers))

    toothpicks = load_toothpicks(toothpicks_dir)
    apriltags = load_apriltags(apriltags_dir)
    tags = plane = None
    if apriltags is not None:
        tags, plane = apriltags

    if toothpicks is None and tags is None:
        raise RuntimeError(
            "Neither toothpick nor AprilTag results were found. Run "
            "tf-match-toothpicks and/or tf-triangulate-apriltags first."
        )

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
        plot_output,
        args.show_figure,
    )
    LOG.info("Results written to: %s", output.resolve())


if __name__ == "__main__":
    main()
