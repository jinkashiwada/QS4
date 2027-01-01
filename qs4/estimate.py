"""Shared direct correspondence fit and inlier set for M1–M4."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .masks import sample_mask, support_metrics
from .models import project
from .quality import PairQualityConfig, evaluate_pair_quality


@dataclass
class PointSet:
    p: np.ndarray
    q: np.ndarray
    backend: np.ndarray
    rank: np.ndarray
    contributors: np.ndarray
    original_index: np.ndarray

    def subset(self, indices):
        return PointSet(*(getattr(self, k)[indices] for k in self.__dataclass_fields__))

    def arrays(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def deduplicate(points, radius=2.0):
    """Count a nearby pair once; callers set representative precedence explicitly."""
    if not len(points.p):
        return points, np.zeros(0, int)
    tree = cKDTree(np.c_[points.p, points.q])
    assigned = np.full(len(points.p), -1, int)
    kept = []
    bits = []
    for i in range(len(points.p)):
        if assigned[i] >= 0:
            continue
        neighbors = tree.query_ball_point(
            np.r_[points.p[i], points.q[i]], np.sqrt(2) * radius
        )
        group = [
            j
            for j in neighbors
            if assigned[j] < 0
            and np.linalg.norm(points.p[i] - points.p[j]) <= radius
            and np.linalg.norm(points.q[i] - points.q[j]) <= radius
        ]
        assigned[group] = len(kept)
        kept.append(i)
        bits.append(np.bitwise_or.reduce(points.contributors[group]))
    result = points.subset(np.array(kept, int))
    result.contributors = np.array(bits, np.uint8)
    return result, assigned


def endpoint_filter(points, source_mask, reference_mask):
    return sample_mask(source_mask, points.p) & sample_mask(reference_mask, points.q)


def point_ids(points):
    return np.rint(np.asarray(points) * 10000).astype(np.int64)


def shared_holdout(points):
    """Reserve ~10% by source coordinate, independent of mask/order/backend."""
    p = point_ids(points)
    return ((p[:, 0] * 73856093) ^ (p[:, 1] * 19349663)) % 10 == 0


def _pair_seed(base_seed: int, src_id: str, dst_id: str) -> int:
    value = int(base_seed) & 0x7FFFFFFF
    for char in f"{src_id}->{dst_id}":
        value = (value * 131 + ord(char)) & 0x7FFFFFFF
    return value


def estimate_homography(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    config: MatchingConfig,
    src_id: str,
    dst_id: str,
    image_size: tuple[int, int],
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    if len(src_points) < 4:
        return None, None, "not_enough_matches"
    src = np.asarray(src_points, dtype=np.float32).reshape(-1, 1, 2)
    dst = np.asarray(dst_points, dtype=np.float32).reshape(-1, 1, 2)
    cv2.setRNGSeed(_pair_seed(config.random_seed, src_id, dst_id))
    method_name = "MAGSAC++"
    matrix, mask = cv2.findHomography(
        src, dst, cv2.USAC_MAGSAC, config.reprojection_threshold_processing_px,
        None, config.magsac_max_iters, config.magsac_confidence,
    )
    if matrix is None:
        return None, None, f"{method_name}_failed"
    matrix = normalize_homography(matrix)
    if not np.isfinite(matrix).all() or not homography_is_sane(matrix, image_shape=(image_size[1], image_size[0])):
        return None, None, "invalid_homography"
    if mask is None:
        mask = np.ones((len(src_points),), dtype=bool)
    return matrix, mask.reshape(-1).astype(bool), method_name


def normalize_homography(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if abs(matrix[2, 2]) > 1e-12:
        matrix = matrix / matrix[2, 2]
    return matrix


def homography_is_sane(
    matrix: Optional[np.ndarray],
    image_shape: Optional[tuple[int, int]] = None,
    max_translation_factor: float = 6.0,
) -> bool:
    """Reject numerically explosive homographies before they contaminate a run."""

    if matrix is None:
        return False
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return False
    det = float(np.linalg.det(matrix[:2, :2]))
    if abs(det) < 0.02 or abs(det) > 50.0:
        return False
    if image_shape is not None:
        h, w = image_shape
        limit = max(h, w) * max_translation_factor
        if np.any(np.abs(matrix[:2, 2]) > limit):
            return False
    return True


def image_edges(size):
    w, h = size
    return np.array(
        [[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]]
    )


def safe_footprint(matrix, size, *, box=None, max_shape_factor=10.0):
    H = np.asarray(matrix, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        raise ValueError("nonfinite_or_singular_full_frame_projection")
    H = H / np.max(np.abs(H))
    if box is None:
        p = image_edges(size)
    else:
        x, y, w, h = box
        p = image_edges((w, h)) + [x, y]
        size = (w, h)
    denominator = np.c_[p, np.ones(4)] @ H[2]
    if not (np.all(denominator > 0) or np.all(denominator < 0)):
        raise ValueError("full_frame_crosses_projective_horizon")
    if np.min(np.abs(denominator)) < np.max(np.abs(denominator)) * 1e-5:
        raise ValueError("full_frame_approaches_projective_horizon")
    q = project(p, H)
    if not np.isfinite(q).all() or not cv2.isContourConvex(q.astype(np.float32)):
        raise ValueError("unsafe_full_frame_footprint")
    if np.any(np.ptp(q, axis=0) > np.asarray(size) * max_shape_factor):
        raise ValueError("excessive_full_frame_extrapolation")
    return q


@dataclass(frozen=True)
class MatchingConfig:
    reprojection_threshold_processing_px: float = 5.0
    magsac_max_iters: int = 10000
    magsac_confidence: float = 0.999
    random_seed: int = 12345


@dataclass
class DirectFit:
    projective: np.ndarray | None
    train: np.ndarray
    test: np.ndarray
    candidates: int
    reasons: list[str]
    quality: dict

    @property
    def valid(self):
        return not self.reasons


def fit_direct(matches, current_mask, reference_mask, index, reference, *, box=None,
               config=MatchingConfig(), quality_config=PairQualityConfig()):
    p, q = np.asarray(matches.source, float), np.asarray(matches.target, float)
    n = len(p)
    rank = np.asarray(matches.quality.get("overlap", np.ones(n)), float)
    points = PointSet(p, q, np.zeros(n, np.uint8), rank, np.ones(n, np.uint8), np.arange(n))
    points = points.subset(endpoint_filter(points, current_mask, reference_mask))
    points = points.subset(np.argsort(-points.rank, kind="stable"))
    points, _ = deduplicate(points, 2.0)
    held = shared_holdout(points.p)
    p, q = points.p[~held], points.q[~held]
    h, w = current_mask.shape
    roi = (0, 0, w, h)
    matrix, inliers, _ = estimate_homography(
        p, q, config, f"frame_{index:06d}", f"frame_{reference:06d}", (w, h)
    )
    adjusted = replace(quality_config, min_hull_area_ratio=0.0, min_grid_occupancy=0.0)
    quality, final, reasons, _ = evaluate_pair_quality(
        p, q, matrix, inliers, roi, roi, adjusted, mutual_match_count=len(p)
    )
    for pts, mask, prefix in [(p, current_mask, "src"), (q, reference_mask, "dst")]:
        hull, grid = support_metrics(pts[final], mask)
        setattr(quality, prefix + "_hull_area_ratio", hull)
        setattr(quality, prefix + "_grid_occupancy", grid)
        if hull < quality_config.min_hull_area_ratio:
            reasons.append(prefix + "_low_static_hull_coverage")
        if grid < quality_config.min_grid_occupancy:
            reasons.append(prefix + "_low_static_grid_occupancy")
        if final.sum() >= 3:
            sv = np.linalg.svd(pts[final] - pts[final].mean(0), compute_uv=False)
            if sv[0] <= 0 or sv[1] / sv[0] < 0.01:
                reasons.append(prefix + "_collinear")
    if not current_mask.any() or not reference_mask.any():
        reasons = ["no_eligible_background_mask"]
    if not reasons:
        try:
            safe_footprint(matrix, (w, h), box=box)
        except ValueError as error:
            reasons.append(str(error))
    return DirectFit(matrix, np.c_[p[final], q[final]],
                     np.c_[points.p[held], points.q[held]], len(points.p), reasons,
                     quality.to_dict())
