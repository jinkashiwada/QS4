"""Q3/Q4: create a short shake clip from a caller-supplied synthetic street image."""

import argparse
import csv
from fractions import Fraction
from itertools import pairwise
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from qs4.__main__ import MATRIX_FIELDS, main
from qs4.estimate import fit_direct
from qs4.masks import sample_mask, static_masks
from qs4.matching import AKAZE, features
from qs4.models import project
from qs4.render import VideoWriter, read_video, render_pixels


def check(path, output, matcher):
    if not path.is_file():
        print("SKIP: provide the synthetic street image with --image.")
        return
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("The synthetic street image could not be decoded.")
    width = min(960, image.shape[1]) // 2 * 2
    height = round(image.shape[0] * width/image.shape[1]) // 2 * 2
    size = (width, height)
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    center = ((width-1)/2, (height-1)/2)
    poses = [(-1.1, -6, 4), (.6, 4, -3), (0, 0, 0), (1.35, 7, 2), (-.8, -3, -6)]
    milliseconds = [0, 33, 70, 100, 139]
    output.mkdir(parents=True)
    source = output / "shake.mp4"
    transforms = []
    with VideoWriter(source, size, Fraction(30), Fraction(1, 1000)) as writer:
        for (angle, tx, ty), milliseconds_since_start in zip(poses, milliseconds, strict=True):
            warp = np.vstack((cv2.getRotationMatrix2D(center, angle, 1), [0., 0., 1.]))
            warp[:2, 2] += (tx, ty)
            transforms.append(np.linalg.inv(warp))
            writer.add(render_pixels(image, size, warp), Fraction(milliseconds_since_start, 1000))
    run = output / "run"
    config = output / "config.json"
    config.write_text(json.dumps({
        "fixed_windows": [[width//3, height//3], [2*width//3, height//3]],
        "guide_lines": [[[width//4, height//3], [3*width//4, height//3]]],
    }))
    main(["stabilize", str(source), "--output", str(run), "--reference-frame", "2",
          "--matcher", matcher, "--model", "M2", "--config", str(config)])
    validate(run, source, matcher, transforms, milliseconds, size)


def validate(run, source, matcher, transforms, milliseconds, size):
    width, height = size
    with (run / "frame_transforms.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    quality = json.loads((run / "quality.json").read_text())["frames"]
    assert len(rows) == len(quality) == len(transforms)
    assert [r["status"] for r in rows] == ["M2", "M2", "reference", "M2", "M2"]
    assert all(r["valid"] == "True" for r in rows)
    assert [r["output_seconds"] for r in rows] == [str(t/1000) for t in milliseconds]
    assert (run / "compare.html").is_file()
    src = [f.timestamp for f in read_video(source)]
    dst = [f.timestamp for f in read_video(run / "stabilized.mp4")]
    assert src == dst == [Fraction(t, 1000) for t in milliseconds]
    assert len(set(b-a for a, b in pairwise(dst))) > 1
    x, y = np.meshgrid(np.linspace(.1*width, .9*width, 8), np.linspace(.1*height, .9*height, 6))
    grid = np.c_[x.ravel(), y.ravel()]
    errors = []
    for row, expected, diagnostic in zip(rows, transforms, quality, strict=True):
        result = np.array([float(row[key]) for key in MATRIX_FIELDS]).reshape(3, 3)
        error = float(np.max(np.linalg.norm(project(grid, result)-project(grid, expected), axis=1)))
        errors.append(error)
        print(f"frame {row['frame_index']}: max grid error {error:.9f} px, "
              f"{diagnostic['inliers']} inliers, {diagnostic['heldout']} held out")
    for r in quality:
        print(f"frame {r['frame_index']} fixed-window shifts: "
              f"{[item.get('shift_px', item['result']) for item in r['fixed_windows']]}")
    limit = 1.0 if matcher == "akaze" else 2.0
    assert max(errors) < limit, (max(errors), limit)
    print(f"{matcher}: {len(dst)} output frames with exact source timing, "
          f"maximum {max(errors):.9f} px at {len(grid)} grid points per frame")


def check_polygons(source):
    frames = [frame.image for frame in read_video(source)]
    height, width = frames[2].shape[:2]
    size = (width, height)
    ceiling = height*3//4
    band, _ = static_masks(size, 2, {"0": [[0, ceiling], [width-1, ceiling]]}, [])
    assert np.all(band[:ceiling-4] == 255) and not band[ceiling-4:].any()
    box = [[width//4, height//4], [width//2, height//4],
           [width//2, height//2], [width//4, height//2]]
    moved = (np.asarray(box) + [20, 0]).tolist()
    inclusion = [[[10, 10], [width-11, 10], [width-11, ceiling-1], [10, ceiling-1]]]
    exclusions = {"0": [box], "4": [moved]}

    def mask(index):
        return static_masks(size, index, {}, [], include_polygons=inclusion,
                            exclude_polygons=exclusions)[0]

    backend = AKAZE()
    full = np.full((height, width), 255, np.uint8)
    matches = backend.match(features(backend, frames[1], full), features(backend, frames[2], full))
    current, reference = mask(1), mask(2)
    rejected = ~(sample_mask(current, matches.source) & sample_mask(reference, matches.target))
    removed = np.all((matches.target >= np.asarray(box[0]) + [10, 0])
                     & (matches.target <= np.asarray(box[2]) + [10, 0]), axis=1)
    assert removed.any() and rejected[removed].all()
    assert reference[height//3, width//4+5] and not reference[height//3, width//4+6]
    assert reference[height//8, width//2] and not reference[0, width//2]
    fit = fit_direct(matches, current, reference, 1, 2)
    assert fit.valid, fit.reasons
    used = np.vstack((fit.train, fit.test))
    assert sample_mask(current, used[:, :2]).all() and sample_mask(reference, used[:, 2:]).all()
    print(f"Polygons: excluded {removed.sum()} reference pairs inside the keyed hole. "
          f"Both endpoints of all {len(used)} fitted and held-out pairs are eligible. "
          f"All {band.size} pixels agree with the legacy band geometry.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matcher", default="akaze", choices=("akaze", "roma"))
    parser.add_argument("--check-polygons", action="store_true")
    args = parser.parse_args()
    try:
        check(args.image, args.output, args.matcher)
        if args.check_polygons and args.image.is_file():
            check_polygons(args.output / "shake.mp4")
    except AssertionError as error:
        sys.exit(f"Synthetic street check failed: {error}")
