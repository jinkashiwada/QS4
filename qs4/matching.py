"""AKAZE and RoMa v2 correspondence adapters."""

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np

from .masks import sample_mask
from .models import project


class BackendUnavailable(RuntimeError):
    pass


@dataclass
class Correspondences:
    source: np.ndarray
    target: np.ndarray
    quality: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


class AKAZE:
    def __init__(self, max_width=1920, ratio=0.8):
        if max_width < 1 or not 0 < ratio < 1:
            raise ValueError("Invalid AKAZE size/ratio")
        self.max_width = max_width
        self.ratio = ratio
        self.detector = cv2.AKAZE_create()
        self.low_contrast_detector = cv2.AKAZE_create(threshold=0.0003)
        self.identity = {
            "backend": "akaze",
            "opencv": cv2.__version__,
            "max_width": max_width,
            "ratio": ratio,
        }

    def prepare(self, frame, mask):
        w, h = frame.size
        size = (min(w, self.max_width), max(1, round(h * min(1, self.max_width / w))))
        image = cv2.resize(frame.image, size) if size != frame.size else frame.image
        m = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        k, d = self.detector.detectAndCompute(image, m)
        # A narrow mask or low contrast can leave very few usable features.
        # Scale the retry threshold with the processed raster, including masked pixels.
        if len(k) < max(60, 400 * size[0] * size[1] / 1_000_000):
            k, d = self.low_contrast_detector.detectAndCompute(image, m)
        p = np.array([v.pt for v in k], float).reshape(-1, 2)
        p = project(p, np.linalg.inv(resize_map(frame.size, size)))
        keep = sample_mask(mask, p)
        return p[keep], d[keep] if d is not None else None

    def match(self, a, b, *, ratio=None):
        pa, da = a.keypoints_xy, a.descriptors
        pb, db = b.keypoints_xy, b.descriptors
        ratio = self.ratio if ratio is None else ratio
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            return Correspondences(np.empty((0, 2)), np.empty((0, 2)))
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        def good(d1, d2):
            return [
                (m.queryIdx, m.trainIdx, m.distance)
                for pair in matcher.knnMatch(d1, d2, k=2)
                if len(pair) == 2
                for m, n in [pair]
                if m.distance < ratio * n.distance
            ]

        forward = good(da, db)
        reverse = {(j, i) for i, j, _ in good(db, da)}
        pairs = [(i, j, d) for i, j, d in forward if (i, j) in reverse]
        return Correspondences(
            np.array([pa[i] for i, j, d in pairs]).reshape(-1, 2),
            np.array([pb[j] for i, j, d in pairs]).reshape(-1, 2),
            {"descriptor_distance": np.array([d for i, j, d in pairs])},
        )


def resize_map(raw_size, processing_size):
    """OpenCV integer centers: proc = scale*(raw+.5)-.5."""
    sx, sy = np.asarray(processing_size, dtype=float) / raw_size
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])


class ReferenceDescriptor:
    """Memoize the unchanged reference descriptor within one RoMa worker."""
    def __init__(self, forward):
        self.forward = forward
        self.references = {}
        self.reference = None
        self.call = 0

    def __call__(self, image):
        self.call += 1
        if self.call == 1:
            return self.forward(image)
        assert self.call == 2
        if self.reference not in self.references:
            self.references[self.reference] = self.forward(image)
        return self.references[self.reference]


class RoMa:
    @staticmethod
    def _pick(indices, overlap, cells, limit):
        if limit is None or len(indices) <= limit:
            return indices
        chosen = []
        quota = max(1, limit // max(1, len(np.unique(cells[indices]))))
        for cell in np.unique(cells[indices]):
            ix = indices[cells[indices] == cell]
            chosen.extend(ix[np.argsort(-overlap[ix], kind="stable")[:quota]])
        rest = np.setdiff1d(indices, np.asarray(chosen), assume_unique=False)
        chosen.extend(
            rest[
                np.argsort(-overlap[rest], kind="stable")[: max(0, limit - len(chosen))]
            ]
        )
        return np.array(chosen[:limit], dtype=int)

    def _prediction_pool(self, a, b):
        pred = self.model.match(
            cv2.cvtColor(a.image, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(b.image, cv2.COLOR_BGR2RGB),
        )
        warp = pred["warp_AB"][0].float().cpu().numpy()
        overlap = pred["overlap_AB"][0].float().cpu().numpy().reshape(-1)
        h, w = warp.shape[:2]
        yy, xx = np.mgrid[:h, :w]
        source = np.stack(
            (
                (xx + 0.5) * a.image.shape[1] / w - 0.5,
                (yy + 0.5) * a.image.shape[0] / h - 0.5,
            ),
            axis=-1,
        ).reshape(-1, 2)
        target = (warp.reshape(-1, 2) + 1) * np.array(
            [b.image.shape[1], b.image.shape[0]]
        ) / 2 - 0.5
        ok = (
            np.isfinite(overlap)
            & (overlap >= self.min_overlap)
            & np.isfinite(source).all(axis=1)
            & np.isfinite(target).all(axis=1)
        )
        return Correspondences(source[ok], target[ok], {"overlap": overlap[ok]})

    def __init__(self, device="cpu"):
        try:
            import romav2.device as device_module
            import torch
            from romav2 import RoMaV2
        except ImportError as error:
            raise BackendUnavailable("Install QS4 with the roma extra.") from error
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "romav2.0.1.pt"
        if not checkpoint.is_file():
            raise BackendUnavailable(f"Place the RoMa v2.0.1 checkpoint at {checkpoint}.")
        actual = torch.device(device)
        if actual.type == "mps" and not torch.backends.mps.is_available():
            raise BackendUnavailable("Requested MPS device is unavailable.")
        if actual.type == "cuda" and not torch.cuda.is_available():
            raise BackendUnavailable("Requested CUDA device is unavailable.")
        if device_module.device != actual:
            for name, module in list(sys.modules.items()):
                if name.startswith("romav2") and isinstance(
                    getattr(module, "device", None), torch.device
                ):
                    module.device = actual
        self.torch = torch
        self.min_overlap = 0.5
        self.model = RoMaV2()
        self.model.apply_setting("base")
        self.autocast = torch.autocast
        self.cpu = actual.type == "cpu"
        if self.cpu:
            self.model.float()
        self.reference_image = None
        self.cache = ReferenceDescriptor(self.model.f.forward)
        self.model.f.forward = self.cache

    def match(self, a, b, current_mask, reference_mask):
        if self.reference_image is not b:
            self.cache.references.clear()
            self.reference_image = b
        self.cache.reference = 0
        self.cache.call = 0

        def autocast(device_type, dtype=None, enabled=True, cache_enabled=None):
            if device_type == "cpu" and dtype == self.torch.bfloat16:
                return nullcontext()
            return self.autocast(device_type, dtype, enabled, cache_enabled)

        # Match the paper's CPU FP32 path and restore PyTorch's function after inference.
        if self.cpu:
            self.torch.autocast = autocast
        try:
            pool = self._prediction_pool(SimpleNamespace(image=a), SimpleNamespace(image=b))
        finally:
            if self.cpu:
                self.torch.autocast = self.autocast
        return select_standard(pool.source, pool.target, pool.quality["overlap"],
                               current_mask, reference_mask)


def select_standard(source, target, overlap, current, reference):
    subset = np.flatnonzero(sample_mask(current, source) & sample_mask(reference, target))
    h, w = current.shape
    cells = (np.floor((source[:, 1]+.5)/h*16).astype(int)*16
             + np.floor((source[:, 0]+.5)/w*16).astype(int))
    indices = RoMa._pick(subset, overlap, cells, 5000)
    return Correspondences(source[indices], target[indices], {"overlap": overlap[indices]})


def features(backend, image, mask):
    h, w = image.shape[:2]
    keypoints, descriptors = backend.prepare(SimpleNamespace(image=image, size=(w, h)), mask)
    return SimpleNamespace(keypoints_xy=keypoints, descriptors=descriptors)
