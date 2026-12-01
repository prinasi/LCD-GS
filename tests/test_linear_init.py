import unittest

import torch

from scene.gaussian_model import GaussianModel


class InverseActivationTest(unittest.TestCase):
    def test_round_trip_over_hdr_range(self):
        value = torch.tensor([1e-5, 1e-3, 0.05, 1.0, 40.0])
        for name in ("exp", "softplus", "relu"):
            model = GaussianModel(1, representation="3dgs", activation=name)
            back = model.color_activation(model.inverse_color_activation(value))
            torch.testing.assert_close(back, value, rtol=2e-2, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
