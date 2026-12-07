"""Unit tests for L1 camera geometry and 3-DoF RANSAC + SVD plane fitting."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.kinematics.camera_geometry import (
    project,
    scaled_intrinsic_for_depth,
    triangulate,
    unproject_points,
)
from src.kinematics.plane_fit import (
    fit_plane_ransac_svd,
    measure_cluster_principal_axes,
)
from src.kinematics.transforms import axis_angle_to_matrix


class TestCameraAndPlaneFit(unittest.TestCase):
    def test_project_and_triangulate(self) -> None:
        k = [[400.0, 0.0, 200.0], [0.0, 400.0, 150.0], [0.0, 0.0, 1.0]]
        t_a = np.eye(4)
        t_a[:3, 3] = [-0.2, 0.0, 0.0]
        t_b = np.eye(4)
        t_b[:3, 3] = [0.2, 0.0, 0.0]
        cam_a = {"width": 400, "height": 300, "intrinsic": k, "cam2base": t_a.tolist()}
        cam_b = {"width": 400, "height": 300, "intrinsic": k, "cam2base": t_b.tolist()}

        pt = np.array([0.03, -0.02, 0.85], dtype=float)
        uv_a = project(cam_a, pt)
        uv_b = project(cam_b, pt)
        self.assertIsNotNone(uv_a)
        self.assertIsNotNone(uv_b)
        est, skew = triangulate(cam_a, uv_a, cam_b, uv_b)
        self.assertIsNotNone(est)
        self.assertLess(skew, 1e-6)
        np.testing.assert_allclose(est, pt, atol=1e-5)

    def test_3dof_plane_fit_recovers_height_and_tilt_with_outliers(self) -> None:
        rng = np.random.default_rng(42)
        rot = axis_angle_to_matrix([1.0, -0.5, 0.0], math.radians(6.0))
        true_normal = rot @ np.array([0.0, 0.0, 1.0])
        xs = rng.uniform(-0.15, 0.15, size=400)
        ys = rng.uniform(-0.15, 0.15, size=400)
        local = np.column_stack((xs, ys, rng.normal(0.0, 0.001, size=400)))
        inliers = (rot @ local.T).T + np.array([0.0, 0.0, 0.035])
        outliers = rng.uniform(-0.2, 0.2, size=(60, 3)) + np.array([0.0, 0.0, 0.15])
        cloud = np.vstack((inliers, outliers))

        res = fit_plane_ransac_svd(
            cloud,
            reference_normal=(0.0, 0.0, 1.0),
            inlier_threshold_m=0.006,
            max_tilt_deg=12.0,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertGreaterEqual(res.inlier_count, 380)
        self.assertAlmostEqual(float(res.point_m[2]), 0.035, delta=0.003)
        ang_err = math.degrees(
            math.acos(min(1.0, max(-1.0, float(np.dot(res.normal, true_normal)))))
        )
        self.assertLess(ang_err, 0.5)
        self.assertAlmostEqual(res.tilt_from_reference_deg, 6.0, delta=0.5)

        pca = measure_cluster_principal_axes(inliers)
        self.assertIsNotNone(pca)

    def test_scaled_intrinsic_for_mismatched_depth_resolution(self) -> None:
        # RGB is 1280x720 while depth map is rendered at 512x288 (0.4x scale)
        import base64
        import io
        from PIL import Image

        k_rgb = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
        cam = {
            "width": 1280,
            "height": 720,
            "intrinsic": k_rgb.tolist(),
            "cam2base": np.eye(4).tolist(),
            "depth_scale": 0.001,
        }
        k_scaled = scaled_intrinsic_for_depth(k_rgb, (288, 512), cam)
        self.assertIsNotNone(k_scaled)
        assert k_scaled is not None
        np.testing.assert_allclose(k_scaled[0, 0], 256.0, atol=1e-6)
        np.testing.assert_allclose(k_scaled[0, 2], 256.0, atol=1e-6)
        np.testing.assert_allclose(k_scaled[1, 1], 256.0, atol=1e-6)
        np.testing.assert_allclose(k_scaled[1, 2], 144.0, atol=1e-6)

        # Flat fronto-parallel plane at z = 0.500 m; center pixel (256, 144) must unproject to (0, 0, 0.500)
        depth_mm = np.full((288, 512), 500, dtype=np.uint16)
        buf = io.BytesIO()
        Image.fromarray(depth_mm).save(buf, format="PNG")
        cam["depth_png16"] = base64.b64encode(buf.getvalue()).decode("ascii")
        pts = unproject_points(cam, stride=8, min_depth_m=0.1, max_depth_m=2.0)
        self.assertGreater(pts.shape[0], 500)
        # Mean X and Y of symmetric full-frame depth plane must be ~0 (unscaled K would shift by >100 mm!)
        self.assertAlmostEqual(float(np.mean(pts[:, 0])), 0.0, delta=0.02)
        self.assertAlmostEqual(float(np.mean(pts[:, 1])), 0.0, delta=0.02)
        self.assertAlmostEqual(float(np.mean(pts[:, 2])), 0.500, delta=0.002)


if __name__ == "__main__":
    unittest.main()
