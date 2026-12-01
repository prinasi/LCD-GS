import unittest

import numpy as np

from scene.colmap_loader import Camera
from scene.dataset_readers import centered_pinhole


class CenteredPinholeTest(unittest.TestCase):
    def test_centered_pinhole_is_untouched(self):
        image = np.random.rand(80, 100, 3).astype(np.float32)
        out, width, height = centered_pinhole(image, Camera(1, "PINHOLE", 200, 160, np.array([300.0, 300, 100, 80])))
        self.assertIs(out, image)
        self.assertEqual((width, height), (200, 160))

    def test_image_must_match_camera_or_integer_downsampling(self):
        pinhole = Camera(1, "PINHOLE", 4010, 3007, np.array([8759.0, 8759.0, 2005.0, 1503.5]))
        radial = Camera(1, "SIMPLE_RADIAL", 4032, 3024, np.array([8759.0, 2016.0, 1512.0, 0.06]))
        for cam, (rows, cols) in [(pinhole, (3007, 4010)), (pinhole, (1503, 2005)), (radial, (1512, 2016))]:
            centered_pinhole(np.zeros((rows, cols, 3), np.float32), cam)
        # Distorted captures (full size or dng_to_exr --factor 2) against the undistorted model.
        for rows, cols in [(3024, 4032), (1512, 2016)]:
            with self.assertRaises(ValueError):
                centered_pinhole(np.zeros((rows, cols, 3), np.float32), pinhole)

    def test_pixels_come_from_the_distorted_position(self):
        # The image stores its own source coordinates, at half the camera model's resolution.
        intr = Camera(1, "SIMPLE_RADIAL", 400, 320, np.array([900.0, 210.0, 150.0, 0.15]))
        u, v = np.meshgrid((np.arange(200) + 0.5) * 2, (np.arange(160) + 0.5) * 2)
        out, width, height = centered_pinhole(np.stack([u, v], -1).astype(np.float32), intr)
        rows, cols = out.shape[:2]
        self.assertEqual((width, height), (cols * 2, rows * 2))
        x = ((np.arange(cols) + 0.5) * 2 - width / 2) / 900
        y = ((np.arange(rows) + 0.5) * 2 - height / 2) / 900
        x, y = np.meshgrid(x, y)
        radial = 1 + 0.15 * (x ** 2 + y ** 2)
        inner = (slice(2, -2), slice(2, -2))
        np.testing.assert_allclose(out[..., 0][inner], (900 * x * radial + 210)[inner], atol=2e-2)
        np.testing.assert_allclose(out[..., 1][inner], (900 * y * radial + 150)[inner], atol=2e-2)
        self.assertTrue(0 <= (900 * x * radial + 210).min() and (900 * x * radial + 210).max() <= 400)
        self.assertTrue(0 <= (900 * y * radial + 150).min() and (900 * y * radial + 150).max() <= 320)


if __name__ == "__main__":
    unittest.main()
