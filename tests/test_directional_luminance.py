import tempfile
import unittest
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from arguments import OptimizationParams
from gaussian_renderer import apply_chroma_gains, normalize_chromaticity
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud


class DirectionalLuminanceTests(unittest.TestCase):
    def test_rgb_sum_and_its_gradient(self):
        weights = torch.tensor([[0., 0., 0.], [1e-12, 2e-12, 0.], [1., 2., 3.]],
                               dtype=torch.float64, requires_grad=True)
        chi = normalize_chromaticity(weights)
        torch.testing.assert_close(chi[0], weights.new_full((3,), 1 / 3))
        torch.testing.assert_close(chi[1], weights.new_tensor([1 / 3, 2 / 3, 0]))
        edited = apply_chroma_gains(chi, weights.new_tensor([1.8, 0.7, 0.9]))
        radiance = weights.new_tensor([[2.], [5.], [10.]])
        torch.testing.assert_close((radiance * edited).sum(dim=1, keepdim=True), radiance)
        (radiance * chi).sum().backward()
        torch.testing.assert_close(weights.grad, torch.zeros_like(weights))

    def test_direction_controls_brightness(self):
        model = GaussianModel(0, activation="softplus", luminance_sh_degree=1)
        model._lum = torch.nn.Parameter(torch.tensor([[0.2]]))
        model._lum_rest = torch.nn.Parameter(torch.tensor([[0., 0., 0.4]]))
        direction = torch.tensor([[1., 0., 0.]])
        self.assertLess(model.luminance(direction).item(), model.luminance(-direction).item())
        model.luminance(direction).backward()
        self.assertNotEqual(model._lum_rest.grad[0, 2].item(), 0.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA model I/O")
    def test_ply_and_checkpoint_restore(self):
        parser = ArgumentParser()
        OptimizationParams(parser)
        opt = parser.parse_args([])
        rng = np.random.default_rng(0)
        pcd = BasicPointCloud(rng.random((20, 3)), rng.random((20, 3)), np.zeros((20, 3)))
        for degree in (0, 1, 2):
            with self.subTest(degree=degree), tempfile.TemporaryDirectory() as directory:
                model = GaussianModel(1, activation="softplus", luminance_sh_degree=degree)
                model.create_from_pcd(pcd, 1.)
                model.training_setup(opt)
                directions = torch.nn.functional.normalize(torch.randn_like(model.get_xyz), dim=1)
                model.luminance(directions).sum().backward()
                model.optimizer.step()
                path = Path(directory) / "point_cloud.ply"
                model.save_ply(path)
                expected = model.luminance(directions)
                for from_checkpoint in (False, True):
                    loaded = GaussianModel(3, activation="softplus")
                    if from_checkpoint:
                        loaded.restore(model.capture(), opt)
                        self.assertIn("exp_avg", loaded.optimizer.state[loaded._lum])
                    else:
                        loaded.load_ply(path)
                    self.assertEqual(loaded.luminance_sh_degree, degree)
                    self.assertEqual(loaded.max_sh_degree, 1)
                    torch.testing.assert_close(loaded.get_lum, model.get_lum)
                    torch.testing.assert_close(loaded.luminance(directions), expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA optimizer")
    def test_separate_angular_learning_rate(self):
        parser = ArgumentParser()
        OptimizationParams(parser)
        rng = np.random.default_rng(0)
        pcd = BasicPointCloud(rng.random((20, 3)), rng.random((20, 3)), np.zeros((20, 3)))
        for flags, expected in (([], 0.05), (["--luminance_sh_lr", "0.002"], 0.002)):
            opt = parser.parse_args(flags)
            model = GaussianModel(1, activation="softplus", luminance_sh_degree=1)
            model.create_from_pcd(pcd, 1.)
            model.training_setup(opt)
            before = model.get_lum.detach().clone()
            model.get_lum.sum().backward()
            model.optimizer.step()
            step = (before - model.get_lum).abs()
            # Adam's first step equals the learning rate.
            torch.testing.assert_close(step[:, :1], torch.full_like(step[:, :1], 0.05))
            torch.testing.assert_close(step[:, 1:], torch.full_like(step[:, 1:], expected))
            # Densify and prune keep both tensors and their Adam state aligned.
            model.densification_postfix(model._xyz[:3], model._features_dc[:3], model._features_rest[:3], model._opacity[:3],
                                        model._scaling[:3], model._rotation[:3], model.get_lum[:3])
            mask = torch.zeros(23, dtype=torch.bool, device="cuda")
            mask[5] = True
            model.prune_points(mask)
            self.assertEqual(model.get_lum.shape, (22, 4))
            self.assertEqual(model.optimizer.state[model._lum_rest]["exp_avg"].shape, (22, 3))
