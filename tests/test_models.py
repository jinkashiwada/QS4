"""Q2: fit each known model with Gaussian noise and gross wrong matches."""

import unittest

import cv2
import numpy as np

from qs4.estimate import fit_direct
from qs4.matching import Correspondences
from qs4.models import fit_model, matrix, project


class SyntheticModels(unittest.TestCase):
    def test_noisy_points(self):
        cv2.setNumThreads(2)
        size = (960, 540)
        center = np.array([(size[0]-1)/2, (size[1]-1)/2])
        focal = 760.
        rng = np.random.default_rng(124)
        source = rng.uniform([60, 60], [900, 480], (420, 2))
        rotation = cv2.Rodrigues(np.array([.017, -.012, .023]))[0]
        similarity = np.vstack((cv2.getRotationMatrix2D(tuple(center), 1.7, 1.024),
                                [0., 0., 1.]))
        similarity[:2, 2] += [8., -6.]
        cases = {
            "M1": np.array([[1.026, .012, -6], [-.007, .992, 10], [3e-5, -6e-5, 1]]),
            "M2": similarity,
            "M3": matrix(rotation, 1., focal, center),
            "M4": matrix(rotation, 1.04, focal, center),
        }
        mask = np.full(size[::-1], 255, np.uint8)
        x, y = np.meshgrid(np.linspace(45, 915, 8), np.linspace(45, 495, 6))
        grid = np.c_[x.ravel(), y.ravel()]
        noise = rng.normal(0., .18, source.shape)
        outliers = rng.choice(len(source), size=84, replace=False)
        for model, expected in cases.items():
            with self.subTest(model=model):
                clean = project(source, expected)
                target = clean + noise
                target[outliers] = rng.uniform([50, 50], [900, 480], (len(outliers), 2))
                direct = fit_direct(Correspondences(source, target), mask, mask, 1, 0)
                self.assertTrue(direct.valid, direct.reasons)
                actual, effective = fit_model(direct, model, focal, center)
                self.assertEqual(effective, model)
                error = np.linalg.norm(project(grid, actual)-project(grid, expected), axis=1)
                print(f"{model}: max grid error {error.max():.9f} px; "
                      f"{len(direct.train)} inliers, {len(direct.test)} held out, "
                      f"{direct.candidates} eligible pairs")
                self.assertGreater(len(direct.train), 240)
                self.assertGreater(len(direct.test), 25)
                self.assertLess(error.max(), .25)


if __name__ == "__main__":
    unittest.main()
