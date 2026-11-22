"""Spatial F+C mechanisms and native ownership; no scene-quality claims."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from joint_consistency_aux import JointConsistencyConfig
from joint_consistency_training import AuxTrainingBatch, InterfaceAuxRegistry, InterfaceAuxTrainer
from joint_spatial_guidance import (SharedSpatialFilter, budget_image_gradient,
                                    consistency_teacher, spatial_filter, spatial_student_loss)


class SpatialFCContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = JointConsistencyConfig()
        torch.manual_seed(19)

    def test_coverage_checks_each_owners_camera_without_requiring_shared_images(self):
        from joint_interface_coverage import plan_interface_coverage
        from joint_training import AxisAlignedBox, DirectedInterface

        region = AxisAlignedBox((-1., -1., 1.), (1., 1., 3.))
        directions = [DirectedInterface(a, b, f"{a}__{b}", region, 0, .1)
                      for a, b in (("A", "B"), ("B", "A"))]
        cameras = {
            owner: SimpleNamespace(image_name=f"{owner}.jpg", image_path=f"{owner}.jpg",
                                   R=np.eye(3), T=np.array([0., 0., shift]),
                                   FovX=1., FovY=1., primx=.5, primy=.5)
            for owner, shift in (("A", 0.), ("B", -4.))
        }
        def load_cameras(path, *_):
            return [cameras[Path(path).name]], [], []

        with mock.patch("joint_interface_coverage.readColmapSceneCameras", side_effect=load_cameras), \
                mock.patch("joint_interface_coverage.checkpoint_centers",
                           return_value=np.array([[0., 0., 2.], [.2, 0., 2.]])), \
                mock.patch.object(Path, "is_file", return_value=True):
            report = plan_interface_coverage(directions, {"A": "a", "B": "b"}, Path("chunks"), Path("images"),
                                             min_views=1, min_centers=2, device="cpu")
        self.assertEqual(report["A__B"]["camera_names"], ["A.jpg"])
        self.assertTrue(report["A__B"]["eligible"])
        self.assertFalse(report["B__A"]["eligible"])

    def test_normalized_positive_center_retaining_and_dc_with_invalid_padding(self):
        features = torch.rand(2, 20, 11, 9)
        output = SharedSpatialFilter(self.cfg)(features)
        self.assertTrue(bool((output.kernels >= 0).all()))
        self.assertTrue(bool((output.kernels[:, 4] >= .5).all()))
        torch.testing.assert_close(output.kernels.sum(1), torch.ones(2, 11, 9))
        valid = torch.ones(2, 1, 11, 9)
        valid[:, :, :2] = 0.
        image = torch.full((2, 3, 11, 9), .7) * valid
        actual = spatial_filter(image, output.kernels, valid)
        torch.testing.assert_close(actual[..., 2:, :], torch.full_like(actual[..., 2:, :], .7))
        empty = spatial_filter(image, output.kernels, torch.zeros_like(valid))
        self.assertEqual(float(empty.abs().sum()), 0.)

    def test_teacher_patch_gate_caps_and_allows_coupled_channel_correction(self):
        image = torch.full((1, 3, 4, 4), .4, requires_grad=True)
        target, mask = torch.full_like(image, .6), torch.ones(1, 1, 4, 4)
        proposal = image.detach().clone()
        proposal[:, :2] += .1
        proposal[:, 2] -= .01
        teacher = consistency_teacher(image, proposal, target, mask, self.cfg)
        self.assertLess(float(teacher[0, 2, 0, 0]), .4)
        self.assertLessEqual(float((teacher - image).abs().max()), .050001)
        self.assertFalse(teacher.requires_grad)
        for candidate, truth, weight in ((image.detach() - .1, target, mask),
                                          (proposal, image.detach(), mask),
                                          (proposal, target, mask * 0)):
            teacher = consistency_teacher(image, candidate, truth, weight, self.cfg)
            torch.testing.assert_close(teacher, image.detach(), rtol=0, atol=0)

    def test_spatial_gradient_couples_neighbors_and_budget_bounds_total_added_norm(self):
        image = torch.zeros(1, 3, 7, 7, requires_grad=True)
        target = torch.zeros_like(image)
        target[:, :, 3, 3] = 1.
        kernels = torch.full((1, 9, 7, 7), .5 / 9)
        kernels[:, 4] += .5
        mask = torch.ones(1, 1, 7, 7)
        projected = spatial_filter(image, kernels, mask)
        truth = spatial_filter(target, kernels, mask)
        aux = .5 * (projected - truth).square().mean()
        gradient = torch.autograd.grad(aux, image, retain_graph=True)[0]
        self.assertGreater(float(gradient[:, :, 3, 2].abs().sum()), 0.)
        base = (image - target).abs().mean()
        scaled = budget_image_gradient(base, aux, image, mask, .25)
        b = torch.autograd.grad(base, image, retain_graph=True)[0]
        a = torch.autograd.grad(scaled, image, retain_graph=True)[0]
        self.assertLessEqual(float(a.norm()), float(.25 * b.norm()) + 1e-8)
        no_budget = budget_image_gradient(base, aux, image, mask * 0, .25)
        self.assertEqual(float(no_budget.detach()), 0.)

    def test_off_seam_outlier_does_not_shrink_an_effective_teacher(self):
        image = torch.full((1, 3, 5, 5), .4)
        target = torch.full_like(image, .6)
        mask = torch.zeros(1, 1, 5, 5)
        mask[..., 2, 2] = 1.
        candidate = image + .04
        candidate[..., 0, 0] = 100.
        teacher = consistency_teacher(image, candidate, target, mask, self.cfg)
        torch.testing.assert_close(teacher[..., 2, 2], candidate[..., 2, 2])
        torch.testing.assert_close(teacher[..., 0, 0], image[..., 0, 0], rtol=0, atol=0)

    def test_fit_updates_interface_networks_without_gaussian_gradients(self):
        registry = InterfaceAuxRegistry(["B"], self.cfg)
        modules = registry.resolve("B")
        source = torch.rand(1, 3, 8, 8, requires_grad=True)
        features = torch.rand(1, 20, 8, 8, requires_grad=True)
        valid = torch.ones(1, 1, 8, 8)
        batch = AuxTrainingBatch("B", features, source, torch.full_like(source, .6), valid, valid)
        before = {key: value.detach().clone() for key, value in modules.named_parameters()}
        InterfaceAuxTrainer(registry).fit_edge(batch, steps=2)
        self.assertIsNone(source.grad)
        self.assertIsNone(features.grad)
        for prefix in ("shared_filter.", "compensator."):
            self.assertTrue(any(not torch.equal(before[key], value) for key, value in modules.named_parameters()
                                if key.startswith(prefix)))
        with torch.no_grad():
            filtered = modules.shared_filter(features)
            correction = modules.compensator(features, filtered.context)
        loss = spatial_student_loss(source, batch.target, valid, valid, filtered, correction, self.cfg)
        loss.backward()
        self.assertIsNotNone(source.grad)
        self.assertTrue(all(parameter.grad is None for parameter in registry.parameters()))
