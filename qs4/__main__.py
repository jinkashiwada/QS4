"""Command-line entry points for one clip and its candidate registrations."""

import argparse
from collections import deque
from contextlib import ExitStack
import csv
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from .compare import write_comparison
from .estimate import fit_direct, homography_is_sane, safe_footprint
from .masks import RelativeDepthEstimator, inverse_depth_gate, sam_water_masks, sample_mask, static_masks
from .matching import AKAZE, BackendUnavailable, RoMa, features
from .models import fit_model, project
from .quality import fixed_window, residual
from .render import VideoWriter, read_video, render_pixels, source_rate

MODELS = ("M1", "M2", "M3", "M4")
MATRIX_FIELDS = tuple(f"raw_to_canvas_h{i}{j}" for i in range(3) for j in range(3))


def read_config(path):
    if path is None:
        return {}
    config = json.loads(path.read_text())
    allowed = {"bands", "exclude", "fixed_windows", "guide_lines",
               "include_polygons", "exclude_polygons"}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError(f"Config keys must be among {', '.join(sorted(allowed))}.")
    return config


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def fit_akaze_anchor(backend, current_features, current_mask, index, anchor, reference_mask):
    """Compose a fresh AKAZE fit with one directly registered frame."""
    anchor_index, anchor_features, anchor_mask, anchor_to_reference = anchor
    matches = backend.match(current_features, anchor_features, ratio=0.85)
    link = fit_direct(matches, current_mask, anchor_mask, index, anchor_index)
    if not link.valid:
        return None
    matrix = anchor_to_reference @ link.projective
    size = current_mask.shape[::-1]
    if not homography_is_sane(matrix, current_mask.shape):
        return None
    try:
        safe_footprint(matrix, size)
    except ValueError:
        return None

    def reference_pairs(pairs):
        mapped = project(pairs[:, 2:], anchor_to_reference)
        keep = sample_mask(reference_mask, mapped)
        return np.c_[pairs[keep, :2], mapped[keep]]

    train = reference_pairs(link.train)
    if len(train) < 10:
        return None
    return replace(link, projective=matrix, train=train, test=reference_pairs(link.test))


def stabilize(args):
    if not args.video.is_file():
        raise FileNotFoundError(args.video)
    if (args.start_frame < 0 or args.reference_frame < args.start_frame
            or (args.end_frame is not None and args.reference_frame > args.end_frame)):
        raise ValueError("Frame indices are zero-based and the reference must be inside the output clip.")
    if args.relay_window < 0:
        raise ValueError("--relay-window must be zero or a positive number of frames.")
    models = MODELS if args.model == "all" else (args.model,)
    use_relay = args.relay_window > 0 and args.matcher == "akaze" and "M1" in models
    if args.focal_px is not None and (not np.isfinite(args.focal_px) or args.focal_px <= 0):
        raise ValueError("--focal-px must be positive and finite.")
    if args.focal_px is None and any(model in ("M3", "M4") for model in models):
        raise ValueError("M3/M4 require --focal-px in reference-frame pixels.")
    if args.principal_point is not None and not np.all(np.isfinite(args.principal_point)):
        raise ValueError("The principal point must have finite coordinates.")
    config = read_config(args.config)
    bands, rectangles = config.get("bands", {}), config.get("exclude", [])
    windows = config.get("fixed_windows", [])
    guide_lines = config.get("guide_lines", [])
    for values, shape, name in ((windows, (2,), "fixed_windows"), (guide_lines, (2, 2), "guide_lines")):
        if values:
            coordinates = np.asarray(values, dtype=float)
            if coordinates.shape[1:] != shape or not np.isfinite(coordinates).all():
                raise ValueError(f"{name} must contain finite coordinates with shape {shape}.")
    if any(any(int(v) != v for v in xy) for xy in windows):
        raise ValueError("Fixed-window centers must use integer pixel coordinates.")
    if args.max_inverse_depth is not None and not np.isfinite(args.max_inverse_depth):
        raise ValueError("--max-inverse-depth must be finite.")
    if (bool(args.depth_source) != bool(args.depth_checkpoint)
            or bool(args.depth_source) != (args.max_inverse_depth is not None)):
        raise ValueError("Provide --depth-source, --depth-checkpoint and --max-inverse-depth together.")
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(2)
    reference = next((frame for frame in read_video(args.video)
                      if frame.index == args.reference_frame), None)
    if reference is None:
        raise ValueError("Reference frame is outside the video.")
    h, w = reference.image.shape[:2]
    size = (w, h)
    canvas = (w + w % 2, h + h % 2)
    center = args.principal_point if args.principal_point is not None else ((w-1)/2, (h-1)/2)
    rate = source_rate(args.video)
    sam_masks = (sam_water_masks(read_video(args.video), bands, rectangles,
                                args.sam_checkpoint, args.device)
                 if args.sam_checkpoint else {})

    def mask_for(index):
        mask, _ = static_masks(
            size, index, bands, rectangles,
            include_polygons=config.get("include_polygons", ()),
            exclude_polygons=config.get("exclude_polygons", ()),
        )
        exclusion, status = sam_masks.get(index, (None, "disabled"))
        if exclusion is not None:
            mask[exclusion] = 0
        return mask, status

    reference_mask, reference_sam = mask_for(reference.index)
    if args.depth_source:
        if not args.depth_checkpoint.is_file():
            raise FileNotFoundError(args.depth_checkpoint)
        estimator = RelativeDepthEstimator(args.depth_source, args.depth_checkpoint, args.device)
        depth, _ = estimator.infer(reference.image)
        reference_mask[~inverse_depth_gate(depth, args.max_inverse_depth)] = 0
    if not reference_mask.any():
        raise ValueError("The masks leave no eligible pixels in the reference frame.")
    backend = RoMa(args.device) if args.matcher == "roma" else AKAZE()
    if args.matcher == "akaze":
        reference_features = features(backend, reference.image, reference_mask)
    reference_gray = cv2.cvtColor(render_pixels(reference.image, canvas, np.eye(3)), cv2.COLOR_BGR2GRAY)
    args.output.mkdir(parents=True)
    paths = {model: args.output / model if len(models) > 1 else args.output for model in models}
    metrics = {model: [] for model in models}
    timelines = {model: [] for model in models}
    with ExitStack() as stack:
        inlier_writer = None
        if args.save_inliers:
            stream = stack.enter_context((args.output / "inliers.csv").open("x", newline=""))
            inlier_writer = csv.writer(stream)
            inlier_writer.writerow(("source_frame", "source_x", "source_y", "reference_x", "reference_y"))
        writers = {}
        first = None
        anchors = deque(maxlen=3)
        for frame in read_video(args.video):
            index = frame.index
            if index < args.start_frame:
                continue
            if first is None:
                first = frame.timestamp
                for model, path in paths.items():
                    path.mkdir(exist_ok=True)
                    writers[model] = stack.enter_context(
                        VideoWriter(path / "stabilized.mp4", canvas, rate, frame.time_base)
                    )
            elapsed = frame.timestamp - first
            direct = None
            linked = None
            link_anchor_index = None
            sam_status = reference_sam
            if index != reference.index:
                current, sam_status = mask_for(index)
                if args.matcher == "akaze":
                    current_features = features(backend, frame.image, current)
                    matches = backend.match(current_features, reference_features)
                else:
                    matches = backend.match(frame.image, reference.image, current, reference_mask)
                direct = fit_direct(matches, current, reference_mask, index, reference.index)
                if use_relay:
                    if direct.valid and len(direct.train) >= 12:
                        anchors.append((index, current_features, current, direct.projective))
                    elif not direct.valid:
                        for anchor in reversed(anchors):
                            if index - anchor[0] > args.relay_window:
                                break
                            linked = fit_akaze_anchor(backend, current_features, current, index,
                                                      anchor, reference_mask)
                            if linked is not None:
                                link_anchor_index = anchor[0]
                                break
                saved_fit = linked or direct
                if inlier_writer is not None and saved_fit.valid:
                    inlier_writer.writerows((index, *pair) for pair in saved_fit.train)
            for model in models:
                via_anchor = model == "M1" and linked is not None
                fit = linked if via_anchor else direct
                matrix, status = (np.eye(3), "reference") if fit is None else fit_model(
                    fit, model, args.focal_px, center
                )
                if via_anchor:
                    status = "M1_via_anchor"
                reasons = list(fit.reasons) if fit is not None else []
                if matrix is not None:
                    try:
                        safe_footprint(matrix, size)
                    except ValueError as error:
                        matrix, status = None, "no_estimate"
                        reasons.append(str(error))
                image = render_pixels(frame.image, canvas, matrix)
                writers[model].add(image, elapsed, reference=(index == reference.index))
                timeline = dict(source_frame=index, frame_index=index-args.start_frame,
                                source_pts=frame.pts, source_time_base=str(frame.time_base),
                                output_pts=int(elapsed/writers[model].time_base),
                                output_time_base=str(writers[model].time_base), output_seconds=float(elapsed),
                                valid=matrix is not None, status=status)
                timeline.update(zip(MATRIX_FIELDS, matrix.ravel() if matrix is not None else [""]*9))
                timelines[model].append(timeline)
                heldout = None if fit is None else residual(fit.test[:, :2], fit.test[:, 2:], matrix)
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if windows else None
                shifts = [fixed_window(reference_gray, gray, matrix, size, tuple(map(int, xy))) for xy in windows]
                diagnostic = dict(frame_index=timeline["frame_index"], source_frame=index,
                                           status=status, sam=sam_status, reasons=reasons,
                                           candidates=0 if fit is None else fit.candidates,
                                           inliers=0 if fit is None else len(fit.train),
                                           heldout=0 if fit is None else len(fit.test),
                                           heldout_median_px=heldout, fixed_windows=shifts)
                if via_anchor:
                    diagnostic["anchor_frame"] = link_anchor_index
                    diagnostic["direct_reasons"] = direct.reasons
                metrics[model].append(diagnostic)
            if index == args.end_frame:
                break
    for model, path in paths.items():
        rows = timelines[model]
        with (path / "frame_transforms.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(path / "quality.json", {"fixed_window_centers": windows, "frames": metrics[model]})
        write_json(path / "metadata.json", dict(model=model, matcher=args.matcher,
                   raw_size=size, canvas_size=canvas, source_reference_frame=reference.index,
                   reference_frame=reference.index-args.start_frame, source_start_frame=args.start_frame,
                   focal_px=args.focal_px, principal_point=center, guide_lines=guide_lines,
                   video="stabilized.mp4", citation="QS4 2.0.0; see CITATION.cff"))
    write_comparison(list(paths.values()), args.output / "compare.html")
    print(args.output / "compare.html")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("stabilize", help="Register frames to a fixed reference.")
    run.add_argument("video", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--reference-frame", type=int, required=True)
    run.add_argument("--start-frame", type=int, default=0)
    run.add_argument("--end-frame", type=int,
                     help="Last included source frame (default: the last frame in the video).")
    run.add_argument("--matcher", choices=("akaze", "roma"), default="akaze")
    run.add_argument("--model", choices=(*MODELS, "all"), default="M1")
    run.add_argument("--relay-window", type=int, default=0, metavar="N",
                     help="For AKAZE M1, allow one relay through a directly registered frame "
                          "within the previous N frames (default: 0, disabled).")
    run.add_argument("--focal-px", type=float)
    run.add_argument("--principal-point", type=float, nargs=2, metavar=("X", "Y"))
    run.add_argument("--config", type=Path)
    run.add_argument("--save-inliers", action="store_true",
                     help="Write M1 fit inliers in upright source and reference pixels.")
    run.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    run.add_argument("--sam-checkpoint", type=Path)
    run.add_argument("--depth-source", type=Path)
    run.add_argument("--depth-checkpoint", type=Path)
    run.add_argument("--max-inverse-depth", type=float)
    compare = commands.add_parser("compare", help="Build a local synchronized video comparison.")
    compare.add_argument("runs", type=Path, nargs="+")
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "stabilize":
            stabilize(args)
        else:
            write_comparison(args.runs, args.output)
    except (ValueError, OSError, BackendUnavailable) as error:
        parser.exit(1, f"qs4: {error}\n")


if __name__ == "__main__":
    main()
