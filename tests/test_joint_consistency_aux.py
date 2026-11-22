import unittest

import torch

from joint_consistency_aux import AuxSchedule, build_aux_features


class JointAuxTests(unittest.TestCase):
    def test_feature_pack_detaches_render_and_handles_invalid_depth(self):
        composite = torch.rand(1, 3, 8, 8, requires_grad=True)
        color = torch.rand_like(composite)
        owner_depth = torch.ones(1, 1, 8, 8)
        ghost_depth = torch.ones_like(owner_depth)
        owner_depth[..., 0, 0] = float("nan")
        ghost_depth[..., 0, 0] = float("inf")
        features = build_aux_features(composite, color, color, owner_depth,
                                      ghost_depth, torch.ones_like(owner_depth), color, color[:, :2],
                                      owner="A", neighbor="B")
        self.assertEqual(features.shape[1], 20)
        self.assertFalse(features.requires_grad)
        self.assertTrue(torch.isfinite(features).all().item())
        self.assertEqual(features[0, 11, 0, 0].item(), 0.)
        self.assertEqual(features[0, 12, 0, 0].item(), 0.)
        self.assertTrue(torch.all(features[:, 17] == -1).item())

    def test_guidance_withdraws_before_export(self):
        schedule = AuxSchedule()
        warmup, freeze, withdraw = schedule.boundaries(101)
        self.assertFalse(schedule.at(0, 101).needs_guidance)
        self.assertTrue(schedule.at(warmup, 101).train_aux)
        self.assertEqual(schedule.at(freeze, 101).alpha, 1)
        self.assertFalse(schedule.at(freeze, 101).train_aux)
        self.assertGreater(schedule.at(withdraw - 1, 101).alpha, 0)
        self.assertFalse(schedule.at(withdraw, 101).needs_guidance)
        self.assertFalse(schedule.at(100, 101).needs_guidance)
