"""SciPy-based grouping and orthogonal fitting of 2D Hough line segments."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import norm, svd
from scipy.spatial.distance import cosine, pdist

_Fit = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]
_ZERO_TOL = 1e-9


def _fit_line(points: NDArray[np.float64]) -> _Fit:
    """Fit an orthogonal least-squares line with SciPy's SVD routine."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("At least two finite 2D points are required")

    center = points.mean(axis=0)
    _, _, right_vectors = svd(points - center, full_matrices=False, check_finite=False)
    direction = right_vectors[0]
    if direction[0] < 0 or (abs(direction[0]) <= _ZERO_TOL and direction[1] < 0):
        direction = -direction

    offsets = (points - center) @ direction
    projections = center + offsets[:, None] * direction
    endpoints = center + np.array([offsets.min(), offsets.max()])[:, None] * direction
    max_residual = float(norm(points - projections, axis=1).max(initial=0.0))
    return center, direction, endpoints, max_residual


def _threshold_ratio(value: float, threshold: float) -> float:
    """Normalize a measurement; a zero threshold accepts only zero distance."""
    if threshold == 0:
        return 0.0 if value <= _ZERO_TOL else 2.0
    return value / threshold


def _pair_distance(
    index_a: int,
    index_b: int,
    points: list[NDArray[np.float64]],
    fits: list[_Fit],
    max_angle_deg: float,
    max_distance_px: float,
    max_gap_px: float,
) -> float:
    """Return a normalized distance for SciPy complete-link clustering."""
    center_a, direction_a, _ends_a, _residual_a = fits[index_a]
    center_b, direction_b, _ends_b, _residual_b = fits[index_b]

    # scipy.spatial.distance.cosine returns 1 - cosine similarity.
    cosine_similarity = abs(1.0 - cosine(direction_a, direction_b))
    angle_deg = float(np.degrees(np.arccos(np.clip(cosine_similarity, 0.0, 1.0))))

    relative_a = points[index_a] - center_b
    projected_a = relative_a @ direction_b
    distance_a = norm(relative_a - projected_a[:, None] * direction_b, axis=1).max()

    relative_b = points[index_b] - center_a
    projected_b = relative_b @ direction_a
    distance_b = norm(relative_b - projected_b[:, None] * direction_a, axis=1).max()
    separation = float(max(distance_a, distance_b))

    # Measure the empty space between the finite segment extents along their
    # shared direction. Perpendicular distance alone treats two separated,
    # perfectly collinear toothpicks as duplicates, because both lie on the
    # same infinite line. Align direction signs before averaging so segments
    # with opposite endpoint ordering are handled identically.
    aligned_direction_b = direction_b
    if float(direction_a @ aligned_direction_b) < 0.0:
        aligned_direction_b = -aligned_direction_b
    common_direction = direction_a + aligned_direction_b
    common_norm = norm(common_direction)
    if common_norm > _ZERO_TOL:
        common_direction = common_direction / common_norm
    else:
        common_direction = direction_a

    projected_a = points[index_a] @ common_direction
    projected_b = points[index_b] @ common_direction
    interval_a = (float(projected_a.min()), float(projected_a.max()))
    interval_b = (float(projected_b.min()), float(projected_b.max()))
    gap = max(
        0.0,
        max(interval_a[0], interval_b[0]) - min(interval_a[1], interval_b[1]),
    )

    return max(
        _threshold_ratio(angle_deg, max_angle_deg),
        _threshold_ratio(separation, max_distance_px),
        _threshold_ratio(gap, max_gap_px),
    )


def merge_hough_lines(
    segments: list[NDArray[np.float64]],
    *,
    max_angle_deg: float,
    max_distance_px: float,
    max_gap_px: float = 0.0,
) -> list[list[int]]:
    """Cluster compatible segments and refit each group from all endpoints.

    SciPy's complete-link hierarchical clustering prevents chaining: every
    pair of original segments in a cluster must satisfy all configured limits.
    In addition to angle and perpendicular separation, finite segment extents
    must overlap, touch, or be within ``max_gap_px`` along their shared axis.
    This prevents distinct, disjoint toothpicks on the same infinite line from
    being merged. The merged segment is refitted with total least squares (SVD).
    """
    if not segments:
        return []

    points = [np.asarray(segment, dtype=float).reshape(2, 2) for segment in segments]
    if len(points) == 1:
        return [np.rint(_fit_line(points[0])[2]).astype(int).reshape(-1).tolist()]

    fits = [_fit_line(segment) for segment in points]
    indexes = np.arange(len(points), dtype=float).reshape(-1, 1)
    distances = pdist(
        indexes,
        metric=lambda a, b: _pair_distance(
            int(a[0]),
            int(b[0]),
            points,
            fits,
            max_angle_deg,
            max_distance_px,
            max_gap_px,
        ),
    )
    hierarchy = linkage(distances, method="complete")
    labels = fcluster(hierarchy, t=1.0, criterion="distance")

    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    groups.sort(key=lambda group: int(group[0]))

    merged: list[list[int]] = []
    for group in groups:
        combined_points = np.concatenate([points[int(i)] for i in group], axis=0)
        _center, _direction, endpoints, residual = _fit_line(combined_points)

        # Do not merge if the joint orthogonal fit exceeds the distance limit.
        if len(group) > 1 and residual > max_distance_px + _ZERO_TOL:
            merged.extend(
                np.rint(_fit_line(points[int(i)])[2]).astype(int).reshape(-1).tolist()
                for i in group
            )
        else:
            merged.append(np.rint(endpoints).astype(int).reshape(-1).tolist())

    return merged
