import unittest

import numpy as np

from dng_to_exr import D65, XYZ_TO_BT709, camera_to_bt709

M1 = np.array([1.27068, -.57287, -.25985, -.45511, 1.51061, -.02141, -.03658, .15868, .62966]).reshape(3, 3)
M2 = np.array([.93254, -.32503, -.13033, -.42645, 1.30566, .09587, -.09895, .22558, .46253]).reshape(3, 3)


class CameraMatrixTest(unittest.TestCase):
    def test_as_shot_neutral_becomes_equal_rgb(self):
        matrix = camera_to_bt709(M1, M2, [2.3755, 1.0, 1.8333], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(matrix @ np.ones(3), np.ones(3), atol=1e-4)

    def test_ideal_bt709_camera_is_the_identity(self):
        # A camera that already records D65 BT.709 needs no conversion.
        matrix = camera_to_bt709(XYZ_TO_BT709, XYZ_TO_BT709, np.ones(3), XYZ_TO_BT709 @ D65)
        np.testing.assert_allclose(matrix, np.eye(3), atol=2e-4)


if __name__ == "__main__":
    unittest.main()
