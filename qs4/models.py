"""Similarity and camera rotation fits in source pixel coordinates."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


def translation(x, y):
    return np.array([[1.,0.,x],[0.,1.,y],[0.,0.,1.]])


def project(points, H):
    a = np.asarray(points,dtype=float).reshape(-1,2)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        b = np.c_[a, np.ones(len(a))] @ np.asarray(H).T
        return b[:,:2] / b[:,2,None]


def fit_similarity(a, b):
    if len(a) < 3:
        return None
    a0 = a.mean(axis=0)
    b0 = b.mean(axis=0)
    x = a-a0
    y = b-b0
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        covariance = y.T @ x
    u, s, vt = np.linalg.svd(covariance)
    signs = np.diag([1.0,np.sign(np.linalg.det(u@vt))])
    similarity = np.eye(3)
    similarity[:2,:2] = (u@signs@vt)*np.sum(s*np.diag(signs))/np.sum(x*x)
    similarity[:2,2] = b0-similarity[:2,:2]@a0
    return similarity


@dataclass
class Frame:
    i: int
    train: np.ndarray
    test: np.ndarray
    m2: np.ndarray


@dataclass
class Solution:
    H: np.ndarray
    R: np.ndarray
    s: float
    rss: float
    converged: bool
    nfev: int


def start_from_similarity(H, a, rays, f, center, scale, unit_zoom):
    s = float(np.hypot(H[0, 0], H[1, 0])) if scale and not unit_zoom else 1.
    # Lift the M2 image predictions to rays, removing its scale before fitting R.
    dest = np.column_stack(((project(a, H) - center) / (f * s), np.ones(len(a))))
    unit_src = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    unit_dst = dest / np.linalg.norm(dest, axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum("ni,nj->ij", unit_dst, unit_src))
    rot = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    vector = cv2.Rodrigues(rot)[0].ravel()
    return np.r_[vector, np.log(s)] if scale else vector


def matrix(R, s, f, center):
    K = translation(*center) @ np.diag([f, f, 1.])
    return K @ np.diag([s, s, 1.]) @ R @ np.linalg.inv(K)


def fit(frame, f, center, scale=True, unit_zoom=False):
    a, target = frame.train[:, :2], frame.train[:, 2:]
    rays = np.column_stack(((a - center) / f, np.ones(len(a))))
    b = target - center
    initial = start_from_similarity(frame.m2, a, rays, f, center, scale, unit_zoom)

    def values(x):
        R, derivative = cv2.Rodrigues(x[:3])
        projection = np.einsum("ni,ji->nj", rays, R)
        sf = f * np.exp(x[3]) if scale else f
        xy = sf * projection[:, :2] / projection[:, 2, None]
        return xy, projection[:, 2], derivative.reshape(3, 3, 3), sf

    def fun(x):
        xy, _, _, _ = values(x)
        return (xy - b).ravel()

    def jac(x):
        xy, z, derivative, sf = values(x)
        d = np.einsum("ni,kji->njk", rays, derivative)
        j = (sf * d[:, :2, :] - xy[:, :, None] * d[:, 2:3, :]) / z[:, None, None]
        if scale:
            j = np.concatenate((j, xy[:, :, None]), axis=2)
        return j.reshape(2 * len(a), len(x))

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        try:
            result = least_squares(fun, initial, jac=jac, method="lm",
                                   ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=80)
        except (ValueError, FloatingPointError):
            # Fitters may leave the valid projection domain while taking a trial step.
            result = least_squares(fun, initial, jac=jac, method="trf",
                                   ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=120)
        if not result.success:
            result = least_squares(fun, result.x, jac=jac, method="lm",
                                   ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=200)
    R = cv2.Rodrigues(result.x[:3])[0]
    s = float(np.exp(result.x[3])) if scale else 1.
    positive_depth = np.all(np.einsum("ni,i->n", rays, R[2]) > 0)
    return Solution(matrix(R, s, f, center), R, s, 2 * float(result.cost),
                    bool(result.success and np.isfinite(result.cost) and positive_depth), result.nfev)


def run_fit(frame, f, center, scale=True):
    center = np.asarray(center, dtype=float)
    # Handle invalid numerical projections as optimization failures.
    try:
        initial = fit(frame, f, center, scale)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        initial = None
    if not scale or initial and initial.converged and initial.rss < len(frame.train) * 25**2:
        return initial
    try:
        retry = fit(frame, f, center, scale, unit_zoom=True)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return initial
    if retry.converged and (initial is None or not initial.converged or retry.rss < initial.rss):
        return retry
    return initial


def fit_model(direct, model, focal=None, center=None):
    """Fit a model to the common MAGSAC++ inliers and report its effective model."""
    if model not in ("M1", "M2", "M3", "M4"):
        raise ValueError(f"Unknown model: {model}")
    if not direct.valid:
        return None, "no_estimate"
    if model == "M1":
        return direct.projective, "M1"
    train = direct.train
    similarity = fit_similarity(train[:, :2], train[:, 2:])
    if model == "M2":
        return similarity, "M2"
    if focal is None or not np.isfinite(focal) or focal <= 0 or center is None:
        raise ValueError("M3/M4 require a positive focal length and a principal point.")
    result = run_fit(Frame(0, train, direct.test, similarity), focal, center, scale=model == "M4")
    if result is None or not result.converged:
        return similarity, "inherited_M2"
    return result.H, model
