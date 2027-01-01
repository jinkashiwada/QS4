"""Static-region masks and optional reference-side inverse depth."""

import importlib
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def sample_mask(mask, points):
    pts = np.asarray(points).reshape(-1, 2)
    finite = np.isfinite(pts).all(axis=1)
    ij = np.rint(np.where(np.isfinite(pts), pts, -1)).astype(np.int64)
    valid = (
        finite
        & (pts[:, 0] >= 0)
        & (pts[:, 1] >= 0)
        & (pts[:, 0] <= mask.shape[1] - 1)
        & (pts[:, 1] <= mask.shape[0] - 1)
    )
    inside = np.zeros(len(pts), bool)
    idx = np.flatnonzero(valid)
    inside[idx] = mask[ij[idx, 1], ij[idx, 0]] > 0
    return inside


def support_metrics(points, mask, rows=4, cols=4):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0.0, 0.0
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    area = cv2.contourArea(cv2.convexHull(pts)) if len(pts) >= 3 else 0.0
    grid = np.zeros((rows, cols), bool)
    occupied = np.zeros_like(grid)
    gx = np.minimum(xs * cols // mask.shape[1], cols - 1)
    gy = np.minimum(ys * rows // mask.shape[0], rows - 1)
    grid[gy, gx] = True
    ok = sample_mask(mask, pts)
    p = pts[ok]
    if len(p):
        occupied[
            np.minimum((p[:, 1] * rows / mask.shape[0]).astype(int), rows - 1),
            np.minimum((p[:, 0] * cols / mask.shape[1]).astype(int), cols - 1),
        ] = True
    return float(area / len(xs)), float((occupied & grid).sum() / grid.sum())


def inverse_depth_gate(depth, threshold):
    """True means eligible; high relative inverse depth is nearer, not metres."""
    d = np.asarray(depth)
    if d.ndim != 2 or not np.isfinite(threshold):
        raise ValueError("A 2D inverse-depth map and finite threshold are required")
    return np.isfinite(d) & (d >= 0) & (d <= threshold)


class RelativeDepthEstimator:
    def __init__(self, source_dir, checkpoint, device="cpu", input_size=518, threads=2):
        import torch
        from torchvision.transforms import Compose
        if device not in ("cpu", "mps", "cuda"):
            raise ValueError("Explicit device must be cpu, mps, or cuda")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Requested MPS is unavailable; explicitly select cpu")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable; explicitly select cpu")
        if input_size < 14 or threads < 1:
            raise ValueError("Invalid input size or thread count")
        source_dir = Path(source_dir).resolve()
        if not (source_dir / "depth_anything_v2/dpt.py").is_file():
            raise FileNotFoundError("Official Depth Anything V2 source directory required")
        sys.path.insert(0, str(source_dir))
        dpt = importlib.import_module("depth_anything_v2.dpt")
        transforms = importlib.import_module("depth_anything_v2.util.transform")
        torch.set_num_threads(threads)
        self.torch, self.device = torch, device
        self.model = dpt.DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model = self.model.eval().to(device)
        self.transform = Compose([
            transforms.Resize(width=input_size, height=input_size, resize_target=False,
                              keep_aspect_ratio=True, ensure_multiple_of=14,
                              resize_method="lower_bound", image_interpolation_method=cv2.INTER_CUBIC),
            transforms.NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225]),
            transforms.PrepareForNet(),
        ])
        self.identity = {"model":"Depth-Anything-V2-Small", "device":device,
                         "parameter_device":str(next(self.model.parameters()).device),
                         "input_size":input_size, "threads":threads,
                         "semantics":"relative inverse depth; larger=nearer; not metric distance",
                         "resize":"official aspect ratio preserving lower_bound / multiple of 14; output align_corners=True"}

    def infer(self, image_bgr):
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected upright BGR image")
        torch = self.torch
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        a = self.transform({"image":rgb})["image"]
        tensor = torch.from_numpy(a).unsqueeze(0).to(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            d = self.model(tensor)
            d = torch.nn.functional.interpolate(d[:, None], (h,w), mode="bilinear", align_corners=True)[0,0]
        depth = d.float().cpu().numpy()
        if not np.isfinite(depth).all():
            raise RuntimeError("Nonfinite depth; no mask adopted")
        return depth, {**self.identity, "input_shape":list(tensor.shape),
                       "source_size":[w,h], "seconds":time.perf_counter()-start}


def polygon_mask(size, index, polygons):
    """Rasterize a polygon list or interpolate corresponding vertices by frame."""
    w, h = size
    if isinstance(polygons, dict):
        if not polygons:
            return np.zeros((h, w), dtype=np.uint8)
        if any(not isinstance(key, str) or not key.isascii() or not key.isdecimal()
               or str(int(key)) != key
               for key in polygons):
            raise ValueError("Polygon anchor keys must be nonnegative frame indices.")
        ordered = sorted(polygons.items(), key=lambda item: int(item[0]))
        keys = [int(key) for key, _ in ordered]
        anchors = [anchor for _, anchor in ordered]
        if (not all(isinstance(anchor, list) for anchor in anchors)
                or len({len(anchor) for anchor in anchors}) != 1):
            raise ValueError("Polygon anchors must list the same number of polygons.")
        left = max(0, np.searchsorted(keys, index, side="right") - 1)
        right = min(left + 1, len(keys) - 1)
        fraction = (np.clip((index - keys[left]) / (keys[right] - keys[left]), 0, 1)
                    if left != right else 0.0)
        interpolated = []
        for corresponding in zip(*anchors):
            vertices = np.asarray(corresponding, dtype=float)
            interpolated.append(vertices[left] + fraction * (vertices[right] - vertices[left]))
        polygons = interpolated
    if not isinstance(polygons, (list, tuple)):
        raise ValueError("Polygons must be a list or an object keyed by frame.")
    mask = np.zeros((h, w), dtype=np.uint8)
    for polygon in polygons:
        vertices = np.asarray(polygon, dtype=float)
        if (vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3
                or not np.isfinite(vertices).all()
                or np.any(vertices < 0) or np.any(vertices > [w - 1, h - 1])):
            raise ValueError("Each polygon needs at least three finite pixel vertices inside the frame.")
        cv2.fillPoly(mask, [np.rint(vertices * 16).astype(np.int32)], 1, shift=4)
    return mask


def static_masks(size, index, bands, rectangles, *, include_polygons=(), exclude_polygons=()):
    """Intersect the band and inclusion regions, then subtract exclusions."""
    w, h = size
    keep = np.ones((h, w), dtype=np.uint8)
    water = None
    if bands:
        keys = sorted(map(int, bands))
        points = np.array([bands[str(k)] for k in keys], dtype=float)
        if (points.ndim != 3 or points.shape[1] < 2 or points.shape[2] != 2
                or not np.isfinite(points).all()
                or np.any(np.diff(points[..., 0], axis=1) <= 0)
                or not np.all(points[..., 0] == points[0, :, 0])):
            raise ValueError("Band anchors must share the same increasing x coordinates.")
        y = [np.interp(index, keys, points[:, j, 1]) for j in range(points.shape[1])]
        boundary = np.interp(np.arange(w), points[0, :, 0], y)
        water = np.arange(h)[:, None] >= boundary[None, :]
        keep[water] = 0
    for x0, y0, x1, y1 in rectangles:
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Exclusion rectangles must be nonempty and inside the frame.")
        keep[y0:y1, x0:x1] = 0
    if include_polygons:
        keep &= polygon_mask(size, index, include_polygons)
    if exclude_polygons:
        keep[polygon_mask(size, index, exclude_polygons) > 0] = 0
    if bands or rectangles or include_polygons or exclude_polygons:
        # The archived five-pixel erosion acted on a half-resolution mask.
        keep = cv2.erode(keep, np.ones((9, 9), np.uint8))
    return keep * 255, water


def water_core(scores, margin=4):
    """Exclude only the positive SAM core with an eroded boundary."""
    core = (scores > 2.0).astype(np.uint8)
    return cv2.erode(core, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def sam_water_masks(frames, bands, rectangles, checkpoint, device):
    """Propagate a single water object from local hand-band anchors."""
    from tempfile import TemporaryDirectory

    import torch
    from sam2.build_sam import build_sam2_video_predictor

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not bands:
        raise ValueError("SAM needs at least one static band as a water prompt.")
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint), device=device,
        apply_postprocessing=False, vos_optimized=False,
    )
    predictor.add_all_frames_to_correct_as_cond = True
    predictor.clear_non_cond_mem_around_input = False
    scores_by_frame = {}
    indices = sorted(int(key) for key in bands)
    seed = indices[0]
    with TemporaryDirectory(prefix="qs4-sam-") as directory, torch.inference_mode():
        count = 0
        for count, frame in enumerate(frames, start=1):
            if count > 240:
                raise ValueError("Split the SAM input into clips of at most 240 frames.")
            if not cv2.imwrite(str(Path(directory) / f"{count-1:06d}.jpg"), frame.image):
                raise OSError("Could not write the SAM decoder input.")
        if seed < 0 or indices[-1] >= count:
            raise ValueError("A SAM water prompt is outside the input clip.")
        state = predictor.init_state(directory, offload_video_to_cpu=True,
                                     offload_state_to_cpu=True)
        size = (state["video_width"], state["video_height"])
        for i in indices:
            _, water = static_masks(size, i, bands, rectangles)
            if not water.any():
                raise ValueError("A SAM water prompt is empty.")
            predictor.add_new_mask(inference_state=state, frame_idx=i, obj_id=1, mask=water)
        for reverse in ([False, True] if seed > 0 else [False]):
            for i, _, logits in predictor.propagate_in_video(
                state, start_frame_idx=seed, reverse=reverse
            ):
                if i not in scores_by_frame:
                    scores = logits[0, 0].float().cpu().numpy()
                    if scores.shape != (size[1], size[0]) or not np.isfinite(scores).all():
                        raise ValueError("Invalid SAM logits.")
                    scores_by_frame[i] = scores.astype(np.float16)
    if len(scores_by_frame) != count:
        raise ValueError("SAM did not produce a mask for every frame.")
    seed_area = int((scores_by_frame[seed] > 0).sum())
    previous = None
    result = {}
    for i in range(count):
        scores = scores_by_frame.pop(i)
        positive = scores > 0
        area = int(positive.sum())
        ratio = area / max(seed_area, 1)
        iou = (positive & previous).sum() / max(1, (positive | previous).sum()) if previous is not None else None
        valid = bool(area and 0.25 <= ratio <= 4.0 and (iou is None or iou >= 0.3))
        result[i] = (water_core(scores) if valid else None, "valid" if valid else "unresolved")
        previous = positive
    return result
