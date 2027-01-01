"""Pairwise homography quality metrics for QS4v4 Phase 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Optional

import numpy as np
from scipy.signal import correlate

from .models import project

Point = tuple[float, float]


def _as_point_array(points: Sequence[Point] | np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if pts.ndim == 1:
        if pts.shape[0] != 2:
            raise ValueError("Point arrays must have shape (n, 2) or (2,).")
        return pts.reshape(1, 2)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("Point arrays must have shape (n, 2).")
    return pts


def transform_points(points: Sequence[Point] | np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = _as_point_array(points)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    homogeneous = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        projected = (matrix @ homogeneous.T).T
        return projected[:, :2] / projected[:, 2:3]


@dataclass(frozen=True)
class PairQualityConfig:
    min_mutual_matches: int = 12
    min_final_inliers: int = 10
    min_inlier_ratio: float = 0.20
    post_inlier_threshold_raw_px: float = 6.0
    max_median_symmetric_error_raw_px: float = 3.0
    max_p95_symmetric_error_raw_px: float = 8.0
    min_hull_area_ratio: float = 0.01
    min_grid_occupancy: float = 0.20
    min_transformed_corner_area_ratio: float = 0.05
    max_transformed_corner_area_ratio: float = 20.0
    max_local_anisotropy: float = 25.0
    jacobian_grid_rows: int = 5
    jacobian_grid_cols: int = 5
    coverage_grid_rows: int = 4
    coverage_grid_cols: int = 4
    target_hull_ratio: float = 0.10
    target_grid_occupancy: float = 0.50
    edge_cost_weight_median: float = 1.00
    edge_cost_weight_p95: float = 0.50
    edge_cost_weight_inlier: float = 0.50
    edge_cost_weight_hull: float = 0.50
    edge_cost_weight_grid: float = 0.25

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass
class PairQuality:
    knn_query_count: int = 0
    ratio_pass_count: int = 0
    mutual_match_count: int = 0
    magsac_inlier_count: int = 0
    final_inlier_count: int = 0
    inlier_ratio: float = 0.0
    symmetric_error_median_processing_px: float = math.nan
    symmetric_error_rmse_processing_px: float = math.nan
    symmetric_error_p95_processing_px: float = math.nan
    symmetric_error_median_raw_px: float = math.nan
    symmetric_error_rmse_raw_px: float = math.nan
    symmetric_error_p95_raw_px: float = math.nan
    src_hull_area_ratio: float = 0.0
    dst_hull_area_ratio: float = 0.0
    src_grid_occupancy: float = 0.0
    dst_grid_occupancy: float = 0.0
    transformed_corner_area_ratio: float = math.nan
    min_local_jacobian_det: float = math.nan
    max_local_anisotropy: float = math.nan
    has_nonfinite_projection: bool = False
    has_foldover: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _finite_stats(values: np.ndarray) -> tuple[float, float, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return math.nan, math.nan, math.nan
    median = float(np.median(finite))
    rmse = float(np.sqrt(np.mean(np.square(finite))))
    p95 = float(np.percentile(finite, 95))
    return median, rmse, p95


def symmetric_transfer_errors(src_points: np.ndarray, dst_points: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst):
        raise ValueError("Source and destination point counts do not match.")
    if len(src) == 0:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty
    matrix = np.asarray(matrix, dtype=np.float64)
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        errors = np.full((len(src),), np.inf, dtype=np.float64)
        return errors, errors, errors
    forward_projected = transform_points(src, matrix)
    backward_projected = transform_points(dst, inverse)
    forward = np.linalg.norm(forward_projected - dst, axis=1)
    backward = np.linalg.norm(backward_projected - src, axis=1)
    symmetric = np.sqrt((np.square(forward) + np.square(backward)) / 2.0)
    bad = ~np.isfinite(forward_projected).all(axis=1) | ~np.isfinite(backward_projected).all(axis=1)
    symmetric[bad] = np.inf
    forward[bad] = np.inf
    backward[bad] = np.inf
    return symmetric, forward, backward


def _convex_hull(points: np.ndarray) -> np.ndarray:
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points, dtype=np.float64).reshape(-1, 2)})
    if len(pts) <= 1:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def polygon_area(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3 or not np.isfinite(pts).all():
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def convex_hull_area_ratio(points: np.ndarray, roi: tuple[int, int, int, int]) -> float:
    _, _, width, height = roi
    roi_area = max(float(width * height), 1.0)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    return polygon_area(_convex_hull(pts)) / roi_area


def grid_occupancy(points: np.ndarray, roi: tuple[int, int, int, int], rows: int = 4, cols: int = 4) -> float:
    x0, y0, width, height = roi
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0 or width <= 0 or height <= 0:
        return 0.0
    col = np.floor((pts[:, 0] - x0) / width * cols).astype(int)
    row = np.floor((pts[:, 1] - y0) / height * rows).astype(int)
    valid = (0 <= col) & (col < cols) & (0 <= row) & (row < rows)
    occupied = {(int(r), int(c)) for r, c in zip(row[valid], col[valid])}
    return len(occupied) / float(rows * cols)


def transformed_corner_area_ratio(matrix: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[float, bool]:
    x, y, width, height = roi
    corners = np.asarray(
        [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
        dtype=np.float64,
    )
    projected = transform_points(corners, matrix)
    nonfinite = not np.isfinite(projected).all()
    area = polygon_area(projected)
    source_area = max(float(width * height), 1.0)
    return area / source_area, nonfinite


def local_jacobian_stats(matrix: np.ndarray, roi: tuple[int, int, int, int], rows: int = 5, cols: int = 5) -> tuple[float, float, bool, bool]:
    x, y, width, height = roi
    xs = np.linspace(x, x + width, cols)
    ys = np.linspace(y, y + height, rows)
    h = np.asarray(matrix, dtype=np.float64)
    dets: list[float] = []
    anisotropies: list[float] = []
    nonfinite = False
    foldover = False
    for yy in ys:
        for xx in xs:
            den = h[2, 0] * xx + h[2, 1] * yy + h[2, 2]
            if abs(den) <= 1e-12:
                nonfinite = True
                continue
            u_num = h[0, 0] * xx + h[0, 1] * yy + h[0, 2]
            v_num = h[1, 0] * xx + h[1, 1] * yy + h[1, 2]
            jac = np.array(
                [
                    [(h[0, 0] * den - h[2, 0] * u_num) / den**2, (h[0, 1] * den - h[2, 1] * u_num) / den**2],
                    [(h[1, 0] * den - h[2, 0] * v_num) / den**2, (h[1, 1] * den - h[2, 1] * v_num) / den**2],
                ],
                dtype=np.float64,
            )
            if not np.isfinite(jac).all():
                nonfinite = True
                continue
            det = float(np.linalg.det(jac))
            dets.append(det)
            if det <= 0:
                foldover = True
            svals = np.linalg.svd(jac, compute_uv=False)
            if svals[-1] <= 1e-12:
                anisotropies.append(math.inf)
            else:
                anisotropies.append(float(svals[0] / svals[-1]))
    min_det = min(dets) if dets else math.nan
    max_anisotropy = max(anisotropies) if anisotropies else math.inf
    return min_det, max_anisotropy, nonfinite, foldover


def evaluate_pair_quality(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    matrix: Optional[np.ndarray],
    magsac_mask: Optional[np.ndarray],
    src_roi: tuple[int, int, int, int],
    dst_roi: tuple[int, int, int, int],
    config: PairQualityConfig,
    *,
    knn_query_count: int = 0,
    ratio_pass_count: int = 0,
    mutual_match_count: Optional[int] = None,
    raw_error_scale: float = 1.0,
) -> tuple[PairQuality, np.ndarray, list[str], Optional[float]]:
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(-1, 2)
    n = len(src)
    if mutual_match_count is None:
        mutual_match_count = n
    quality = PairQuality(
        knn_query_count=knn_query_count,
        ratio_pass_count=ratio_pass_count,
        mutual_match_count=mutual_match_count,
    )
    reject: list[str] = []
    if n < config.min_mutual_matches:
        reject.append("not_enough_mutual_matches")
    if matrix is None:
        reject.append("magsac_failed")
        return quality, np.zeros((n,), dtype=bool), reject, None
    h = np.asarray(matrix, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all():
        reject.append("nonfinite_homography")
        return quality, np.zeros((n,), dtype=bool), reject, None
    try:
        np.linalg.inv(h)
    except np.linalg.LinAlgError:
        reject.append("singular_inverse")
        return quality, np.zeros((n,), dtype=bool), reject, None
    symmetric_processing, _, _ = symmetric_transfer_errors(src, dst, h)
    symmetric_raw = symmetric_processing * raw_error_scale
    if magsac_mask is None:
        magsac = np.ones((n,), dtype=bool)
    else:
        magsac = np.asarray(magsac_mask, dtype=bool).reshape(-1)
        if len(magsac) != n:
            raise ValueError("MAGSAC mask length does not match point count.")
    finite = np.isfinite(symmetric_raw)
    final = magsac & finite & (symmetric_raw <= config.post_inlier_threshold_raw_px)
    quality.magsac_inlier_count = int(magsac.sum())
    quality.final_inlier_count = int(final.sum())
    quality.inlier_ratio = float(quality.final_inlier_count / n) if n else 0.0
    med_p, rmse_p, p95_p = _finite_stats(symmetric_processing[final])
    med_r, rmse_r, p95_r = _finite_stats(symmetric_raw[final])
    quality.symmetric_error_median_processing_px = med_p
    quality.symmetric_error_rmse_processing_px = rmse_p
    quality.symmetric_error_p95_processing_px = p95_p
    quality.symmetric_error_median_raw_px = med_r
    quality.symmetric_error_rmse_raw_px = rmse_r
    quality.symmetric_error_p95_raw_px = p95_r
    in_src = src[final]
    in_dst = dst[final]
    quality.src_hull_area_ratio = convex_hull_area_ratio(in_src, src_roi)
    quality.dst_hull_area_ratio = convex_hull_area_ratio(in_dst, dst_roi)
    quality.src_grid_occupancy = grid_occupancy(in_src, src_roi, config.coverage_grid_rows, config.coverage_grid_cols)
    quality.dst_grid_occupancy = grid_occupancy(in_dst, dst_roi, config.coverage_grid_rows, config.coverage_grid_cols)
    area_ratio, corner_nonfinite = transformed_corner_area_ratio(h, src_roi)
    quality.transformed_corner_area_ratio = area_ratio
    min_det, max_aniso, jac_nonfinite, foldover = local_jacobian_stats(
        h,
        src_roi,
        config.jacobian_grid_rows,
        config.jacobian_grid_cols,
    )
    quality.min_local_jacobian_det = min_det
    quality.max_local_anisotropy = max_aniso
    quality.has_nonfinite_projection = bool(corner_nonfinite or jac_nonfinite or np.any(~finite))
    quality.has_foldover = bool(foldover)
    if quality.final_inlier_count < config.min_final_inliers:
        reject.append("not_enough_final_inliers")
    if quality.inlier_ratio < config.min_inlier_ratio:
        reject.append("low_inlier_ratio")
    if not math.isfinite(quality.symmetric_error_median_raw_px) or quality.symmetric_error_median_raw_px > config.max_median_symmetric_error_raw_px:
        reject.append("high_median_symmetric_error")
    if not math.isfinite(quality.symmetric_error_p95_raw_px) or quality.symmetric_error_p95_raw_px > config.max_p95_symmetric_error_raw_px:
        reject.append("high_p95_symmetric_error")
    if quality.src_hull_area_ratio < config.min_hull_area_ratio:
        reject.append("low_source_hull_coverage")
    if quality.dst_hull_area_ratio < config.min_hull_area_ratio:
        reject.append("low_destination_hull_coverage")
    if quality.src_grid_occupancy < config.min_grid_occupancy:
        reject.append("low_source_grid_occupancy")
    if quality.dst_grid_occupancy < config.min_grid_occupancy:
        reject.append("low_destination_grid_occupancy")
    if (
        not math.isfinite(quality.transformed_corner_area_ratio)
        or quality.transformed_corner_area_ratio < config.min_transformed_corner_area_ratio
        or quality.transformed_corner_area_ratio > config.max_transformed_corner_area_ratio
    ):
        reject.append("corner_area_ratio_out_of_range")
    if quality.has_foldover:
        reject.append("foldover_detected")
    if not math.isfinite(quality.max_local_anisotropy) or quality.max_local_anisotropy > config.max_local_anisotropy:
        reject.append("excessive_local_anisotropy")
    if quality.has_nonfinite_projection:
        reject.append("nonfinite_projection")
    cost = edge_cost(quality, config) if not reject else None
    return quality, final, reject, cost


def edge_cost(quality: PairQuality, config: PairQualityConfig) -> float:
    min_hull = min(quality.src_hull_area_ratio, quality.dst_hull_area_ratio)
    min_grid = min(quality.src_grid_occupancy, quality.dst_grid_occupancy)
    q_med = quality.symmetric_error_median_raw_px / config.max_median_symmetric_error_raw_px
    q_p95 = quality.symmetric_error_p95_raw_px / config.max_p95_symmetric_error_raw_px
    q_inlier = 1.0 - quality.inlier_ratio
    q_hull = 1.0 - min(1.0, min_hull / config.target_hull_ratio)
    q_grid = 1.0 - min(1.0, min_grid / config.target_grid_occupancy)
    value = (
        config.edge_cost_weight_median * q_med
        + config.edge_cost_weight_p95 * q_p95
        + config.edge_cost_weight_inlier * q_inlier
        + config.edge_cost_weight_hull * q_hull
        + config.edge_cost_weight_grid * q_grid
    )
    if not math.isfinite(value):
        raise ValueError("Edge cost is non-finite.")
    return max(0.0, float(value))


def residual(a, b, matrix):
    if matrix is None or not len(a):
        return None
    errors = np.linalg.norm(project(a,matrix)-b,axis=1)
    return float(np.median(errors)) if np.isfinite(errors).all() else None


R, SEARCH = 30, 60


def patch(gray, transform, wh, center, radius):
    """Crop in memory. The padding outside the transformed source is never signal."""
    x,y = center
    sl = np.s_[y-radius:y+radius+1,x-radius:x+radius+1]
    z = gray[sl].astype(float)
    assert z.shape == (2*radius+1,)*2
    j,i = np.mgrid[-radius:radius+1,-radius:radius+1]
    pixels = np.stack([x+i,y+j,np.ones_like(i)]).reshape(3,-1)
    u,v,w = np.einsum('ij,jk->ik',np.linalg.inv(transform),pixels)
    finite = np.isfinite([u, v, w]).all(axis=0) & (abs(w) > 1.e-10)
    source_x = np.divide(u, w, out=np.full_like(u, np.nan), where=finite)
    source_y = np.divide(v, w, out=np.full_like(v, np.nan), where=finite)
    valid = ((source_x >= 0) & (source_x <= wh[0]-1)
             & (source_y >= 0) & (source_y <= wh[1]-1))
    mask = valid.reshape(z.shape).astype(float)
    return z*mask, mask


def refine(z, x, y):
    """Quadratic peak location within one sample. Score is the measured integer peak."""
    if min(x,y,2*SEARCH-x,2*SEARCH-y) <= 0:
        return 0.,0.,'search_edge'
    p = z[y-1:y+2, x-1:x+2]
    if not np.isfinite(p).all():
        return 0.,0.,'mask_edge'
    gx = (p[1,2]-p[1,0])/2
    gy = (p[2,1]-p[0,1])/2
    xx = p[1,0]+p[1,2]-2*p[1,1]
    yy = p[0,1]+p[2,1]-2*p[1,1]
    xy = (p[2,2]+p[0,0]-p[2,0]-p[0,2])/4
    if xx < 0 and xx*yy > xy*xy:
        delta = np.linalg.solve([[xx,xy],[xy,yy]],[-gx,-gy])
        if max(abs(delta)) <= 1:
            return *delta, 'quadratic'
    return 0.,0.,'integer'


def match(template, sample):
    a, ma = template
    b, mb = sample
    n0 = int(ma.sum())
    region = np.s_[SEARCH:-SEARCH,SEARCH:-SEARCH]
    info = dict(ref_pixels=n0, overlap_at_zero=int((ma*mb[region]).sum()))
    if info['overlap_at_zero']*2 < n0:
        return dict(info, result='insufficient_overlap')
    def cc(large, small):
        return correlate(large,small,mode='valid',method='fft')
    # Recompute BOTH means and variances on each candidate's common pixels.
    n = np.rint(cc(mb,ma))
    den = np.maximum(n,1.)
    sa,sb = cc(mb,a),cc(b,ma)
    va = cc(mb,a*a)-sa**2/den
    vb = cc(b*b,ma)-sb**2/den
    ok = (2*n >= n0) & (va > 1.e-5) & (vb > 1.e-5)
    if not ok.any():
        return dict(info,result='no_texture')
    scores = np.full(den.shape,-np.inf)
    scores[ok] = (cc(b,a)-sa*sb/den)[ok] / np.sqrt(va[ok]*vb[ok])
    y,x = np.unravel_index(scores.argmax(), scores.shape)
    # Direct spatial check of the peak, independent of FFT centering/normalization.
    sl = np.s_[y:y+a.shape[0],x:x+a.shape[1]]
    keep = (ma*mb[sl]).astype(bool)
    qa,qb = a[keep],b[sl][keep]
    qa,qb = qa-qa.mean(),qb-qb.mean()
    peak = np.sum(qa*qb) / np.sqrt(np.sum(qa*qa)*np.sum(qb*qb))
    assert keep.sum() == n[y,x] and abs(peak-scores[y,x]) < 1.e-7
    # Convert the local-patch check to the native-pixel grid.
    competitors = scores.copy()
    competitors[max(0,y-16):y+17,max(0,x-16):x+17] = -np.inf
    gap = peak - competitors.max()
    if peak < .77:
        return dict(info,result='weak_peak',ncc=float(peak),peak_gap=float(gap))
    if gap < .025:
        return dict(info,result='ambiguous_peak',ncc=float(peak),peak_gap=float(gap))
    if min(x,y,2*SEARCH-x,2*SEARCH-y) <= 0:
        return dict(info,result='search_edge',ncc=float(peak),peak_gap=float(gap))
    dx0,dy0 = int(x)-SEARCH,int(y)-SEARCH
    # A perfect correlation cannot be improved by an asymmetric local parabola.
    sx,sy,method = (0.,0.,'perfect') if peak >= 1.-1.e-12 else refine(scores,x,y)
    dx,dy = dx0+sx,dy0+sy
    return dict(info,result='ok',pixels=int(keep.sum()),dx_integer=dx0,dy_integer=dy0,
                ncc=float(np.clip(peak,-1,1)),dx_px=dx,dy_px=dy,
                shift_px=np.hypot(dx,dy),peak_method=method,peak_gap=float(gap))


def fixed_window(reference_gray, rendered_gray, matrix, source_size, center):
    """Support-aware 61×61 reference window, searched out to 60 pixels."""
    x, y = center
    if matrix is None:
        return {"result": "no_estimate"}
    h, w = reference_gray.shape
    radius = R + SEARCH
    if not (radius <= x < w-radius and radius <= y < h-radius):
        return {"result": "window_outside_canvas"}
    template = patch(reference_gray, np.eye(3), source_size, center, R)
    sample = patch(rendered_gray, matrix, source_size, center, radius)
    return match(template, sample)
