import sys
import unittest
import json
from unittest import mock
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from joint_training import (  # noqa: E402
    AxisAlignedBox,
    DirectedInterface,
    FrozenGaussianSnapshot,
    build_snapshot_manifests,
    discover_interfaces,
    ensure_ply_checkpoint,
    interface_mask,
    load_manifest,
    merger_taper_weights,
    routed_composite_photo_loss,
    refinement_is_valid,
    validate_manifest_contract,
    write_refinement_completion,
    query_snapshot_from_ply,
    query_snapshot_from_checkpoint,
)

def write_test_ply(path, text=True):
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4"),
              ("nx", "f4"), ("ny", "f4"), ("nz", "f4")]
    fields += [(f"f_dc_{i}", "f4") for i in range(3)]
    fields += [(f"f_rest_{i}", "f4") for i in range(15)]
    fields += [("opacity", "f4")]
    fields += [(f"scale_{i}", "f4") for i in range(3)]
    fields += [(f"rot_{i}", "f4") for i in range(4)]
    values = np.zeros(3, dtype=fields)
    values["x"] = [-2.0, 0.0, 2.0]
    values["y"] = [0.0, 0.0, 0.0]
    values["z"] = [0.0, 0.0, 0.0]
    values["f_dc_0"] = 1.0
    values["opacity"] = 0.0
    values["rot_0"] = 1.0
    values["scale_0"] = values["scale_1"] = values["scale_2"] = -2.0
    PlyData([PlyElement.describe(values, "vertex")], text=text).write(path)


class JointTrainingTests(unittest.TestCase):
    def setUp(self):
        fixture = TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.fixture_root = Path(fixture.name)

    def test_directed_interfaces_and_pair_filter(self):
        root = self.fixture_root
        for name, center in (("a", (0, 0, 0)), ("b", (10, 0, 0)), ("c", (30, 0, 0))):
            chunk = root / name
            chunk.mkdir()
            (chunk / "center.txt").write_text(" ".join(map(str, center)))
            (chunk / "extent.txt").write_text("10 10 10")
        interfaces = discover_interfaces(root, width_fraction=0.1)
        self.assertEqual({item.interface_id for item in interfaces}, {"a__b", "b__a"})
        selected = discover_interfaces(root, width_fraction=0.1, selected_pairs=[["a", "c"]])
        self.assertEqual(selected, [])

    def test_query_is_repeatable_and_snapshot_is_frozen(self):
        ply_path = self.fixture_root / "neighbor.ply"
        write_test_ply(ply_path)
        region = AxisAlignedBox((-0.5, -1, -1), (0.5, 1, 1))
        first, first_stats = query_snapshot_from_ply(ply_path, region)
        second, second_stats = query_snapshot_from_ply(ply_path, region)
        np.testing.assert_array_equal(first["source_indices"], second["source_indices"])
        self.assertEqual(first_stats["queried_gaussian_count"], 1)
        self.assertEqual(first_stats["source_gaussian_count"], 3)
        self.assertEqual(second_stats["queried_gaussian_count"], 1)

        payload = {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                   for key, value in first.items()}
        snapshot = FrozenGaussianSnapshot(payload, device="cpu")
        before = snapshot._xyz.clone()
        self.assertFalse(snapshot._xyz.requires_grad)
        owner = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([owner], lr=0.1)
        (owner * 2).backward()
        optimizer.step()
        torch.testing.assert_close(snapshot._xyz, before)

    def test_snapshot_activations_are_cached_and_invalidate_on_mutation(self):
        payload = {
            "xyz": torch.zeros((2, 3)),
            "features_dc": torch.ones((2, 1, 3)),
            "features_rest": torch.zeros((2, 15, 3)),
            "opacity": torch.zeros((2, 1)),
            "scaling": torch.zeros((2, 3)),
            "rotation": torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]]),
        }
        snapshot = FrozenGaussianSnapshot(payload, device="cpu")

        features = snapshot.get_features
        self.assertIs(snapshot.get_features, features)
        opacity = snapshot.get_opacity
        self.assertIs(snapshot.get_opacity, opacity)
        scaling = snapshot.get_scaling
        self.assertIs(snapshot.get_scaling, scaling)
        rotation = snapshot.get_rotation
        self.assertIs(snapshot.get_rotation, rotation)

        with torch.no_grad():
            snapshot._opacity.add_(1.0)
            snapshot._features_dc[0, 0, 0] = 2.0
        self.assertIsNot(snapshot.get_opacity, opacity)
        self.assertIsNot(snapshot.get_features, features)
        self.assertAlmostEqual(float(snapshot.get_opacity[0]), 0.7310586, places=5)
        self.assertEqual(float(snapshot.get_features[0, 0, 0]), 2.0)

    def test_covariance_support_query_keeps_rotated_boundary_crossing(self):
        path = self.fixture_root / "rotated.ply"
        write_test_ply(path)
        vertices = PlyData.read(str(path)).elements[0].data
        vertices[0]["x"] = 0.9
        vertices[0]["scale_0"] = np.log(0.1)
        vertices[0]["scale_1"] = 0.0
        vertices[0]["scale_2"] = np.log(0.1)
        vertices[0]["rot_0"] = np.sqrt(0.5)
        vertices[0]["rot_1"] = 0.0
        vertices[0]["rot_2"] = 0.0
        vertices[0]["rot_3"] = np.sqrt(0.5)
        PlyData([PlyElement.describe(vertices, "vertex")], text=True).write(path)
        region = AxisAlignedBox((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2))
        center, _ = query_snapshot_from_ply(path, region, "center")
        covariance, stats = query_snapshot_from_ply(path, region, "covariance_aabb", 2.0)
        self.assertNotIn(0, center["source_indices"])
        self.assertIn(0, covariance["source_indices"])
        self.assertEqual(stats["support_mode"], "covariance_aabb")

    def test_snapshot_query_excludes_shared_scaffold_prefix(self):
        path = self.fixture_root / "scaffold_prefix.ply"
        write_test_ply(path)
        region = AxisAlignedBox((-0.5, -1, -1), (0.5, 1, 1))
        snapshot, stats = query_snapshot_from_checkpoint(
            path, region, "center", exclude_prefix_count=2
        )
        self.assertEqual(stats["queried_gaussian_count"], 0)
        self.assertEqual(stats["excluded_scaffold_count"], 1)
        self.assertEqual(snapshot["source_indices"].size, 0)

    def test_merger_taper_matches_piecewise_distance_rule(self):
        positions = torch.tensor([[0.0, 0, 0], [5.0, 0, 0], [5.5, 0, 0]])
        weights = merger_taper_weights(positions, 0, [[0, 0, 0], [10, 0, 0]])[:, 0]
        torch.testing.assert_close(weights, torch.tensor([1.0, 0.5, 0.0]))

    def test_composite_supervision_routes_only_declared_pixels(self):
        owner = torch.zeros((3, 8, 8))
        composite = torch.ones_like(owner)
        target = torch.zeros_like(owner)
        seam = torch.zeros((8, 8), dtype=torch.bool)
        seam[3, 3] = True
        valid = torch.ones((1, 8, 8))
        loss = routed_composite_photo_loss(
            owner, composite, target, seam, valid, lambda_dssim=0.0, strength=1.0
        )
        self.assertAlmostEqual(float(loss), 1.0 / 64.0, places=6)
        exact_owner = routed_composite_photo_loss(
            owner, composite, target, torch.ones_like(seam), valid,
            lambda_dssim=0.0, strength=0.0,
        )
        self.assertEqual(float(exact_owner), 0.0)

    def test_ghost_only_depth_excludes_owner_only_pixels(self):
        camera = SimpleNamespace(image_height=4, image_width=4)
        depth = torch.zeros((1, 4, 4))
        depth[0, 2, 2] = 1
        depth[0, 3, 3] = 2
        depth[0, 1, 1] = torch.inf
        mask = interface_mask(camera, depth, (1, 1, 3, 3))
        self.assertEqual(int(mask.sum()), 1)
        self.assertTrue(mask[2, 2])
        self.assertFalse(interface_mask(camera, depth, None).any())

    def test_composite_loss_preserves_baseline_with_partial_alpha_and_empty_seam(self):
        from utils.loss_utils import l1_loss, ssim

        target = torch.rand((3, 12, 12))
        owner = torch.rand_like(target)
        composite = torch.rand_like(target)
        valid = torch.zeros((1, 12, 12))
        valid[:, :, :6] = 1
        empty_seam = torch.zeros((12, 12), dtype=torch.bool)
        for strength in (0.0, 1.0):
            for lambda_dssim in (0.0, 1.0, 0.35):
                actual = routed_composite_photo_loss(
                    owner, composite, target, empty_seam, valid,
                    lambda_dssim=lambda_dssim, strength=strength,
                )
                expected = (
                    (1.0 - lambda_dssim) * l1_loss(owner, target)
                    + lambda_dssim * (1.0 - ssim(owner, target))
                )
                torch.testing.assert_close(actual, expected)

    def test_snapshot_activation_cache_can_be_disabled_and_reports_memory(self):
        payload = {
            "xyz": torch.zeros((2, 3)),
            "features_dc": torch.ones((2, 1, 3)),
            "features_rest": torch.zeros((2, 15, 3)),
            "opacity": torch.zeros((2, 1)),
            "scaling": torch.zeros((2, 3)),
            "rotation": torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]]),
        }
        snapshot = FrozenGaussianSnapshot(payload, device="cpu", cache_activations=False)
        first = snapshot.get_features
        second = snapshot.get_features
        self.assertIsNot(first, second)
        self.assertEqual(snapshot.activation_memory_bytes(), 0)
        self.assertGreater(snapshot.source_memory_bytes(), 0)

    def test_binary_ply_and_tensor_checkpoint_queries(self):
        region = AxisAlignedBox((-0.5, -1, -1), (0.5, 1, 1))
        binary_path = self.fixture_root / "neighbor_binary.ply"
        write_test_ply(binary_path, text=False)
        _, binary_stats = query_snapshot_from_ply(binary_path, region)
        self.assertEqual(binary_stats["query_backend"], "binary_ply_memmap")
        self.assertEqual(binary_stats["queried_gaussian_count"], 1)

        tensor_path = self.fixture_root / "iteration_100"
        tensor_path.mkdir()
        values = {
            "done_xyz.pt": torch.tensor([[-2., 0., 0.], [0., 0., 0.], [2., 0., 0.]]),
            "done_dc.pt": torch.zeros((3, 1, 3)),
            "done_rest.pt": torch.zeros((3, 15, 3)),
            "done_opacity.pt": torch.zeros((3, 1)),
            "done_scaling.pt": torch.full((3, 3), -2.),
            "done_rotation.pt": torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1),
        }
        for filename, value in values.items():
            torch.save(value, tensor_path / filename)
        _, tensor_stats = query_snapshot_from_checkpoint(tensor_path, region)
        self.assertEqual(tensor_stats["query_backend"], "tensor_checkpoint_indexed")
        self.assertEqual(tensor_stats["queried_gaussian_count"], 1)
        materialized = ensure_ply_checkpoint(tensor_path)
        _, materialized_stats = query_snapshot_from_checkpoint(materialized, region)
        self.assertEqual(materialized_stats["query_backend"], "binary_ply_memmap")
        self.assertEqual(materialized_stats["queried_gaussian_count"], 1)

    def test_manifest_provenance_rejects_changed_source(self):
        source = self.fixture_root / "source.ply"
        write_test_ply(source)
        interface = DirectedInterface(
            primary="owner", neighbor="neighbor", interface_id="owner__neighbor",
            region=AxisAlignedBox((-0.5, -1, -1), (0.5, 1, 1)), axis=0, width=0.1,
        )
        manifests = build_snapshot_manifests(
            [interface], {"owner": source, "neighbor": source}, self.fixture_root / "joint",
            width_fraction=0.1,
        )
        manifest_path = manifests["owner"]
        _, loaded = load_manifest(manifest_path, device="cpu")
        self.assertEqual(len(loaded), 1)
        with source.open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            load_manifest(manifest_path, device="cpu")

    def test_refinement_receipt_binds_run_and_checkpoint(self):
        source = self.fixture_root / "source.ply"
        write_test_ply(source)
        interface = DirectedInterface(
            primary="owner", neighbor="neighbor", interface_id="owner__neighbor",
            region=AxisAlignedBox((-0.5, -1, -1), (0.5, 1, 1)), axis=0, width=0.1,
        )
        config = {
            "lambda_bc": 0.1, "huber_delta": 0.1, "camera_stride": 1,
            "exposure_mode": "freeze", "mask_policy": "visibility_baseline",
        }
        manifest_path = build_snapshot_manifests(
            [interface], {"owner": source, "neighbor": source}, self.fixture_root / "joint_receipt",
            width_fraction=0.1, run_id="run_receipt", training_config=config,
        )["owner"]
        build_snapshot_manifests(
            [interface], {"owner": source, "neighbor": source}, self.fixture_root / "joint_receipt",
            width_fraction=0.1, run_id="run_receipt", training_config=config,
        )
        validate_manifest_contract(
            manifest_path, expected_owner="owner", expected_run_id="run_receipt",
            expected_training_config=config,
        )
        checkpoint = self.fixture_root / "refined" / "point_cloud"
        checkpoint.mkdir(parents=True)
        (checkpoint / "point_cloud.ply").write_bytes(b"refined")
        write_refinement_completion(
            self.fixture_root / "refined", manifest_path, checkpoint,
            "owner", "run_receipt", config,
            refinement_stats={
                "input_gaussians": 3,
                "output_gaussians": 3,
                "gaussian_delta": 0,
                "topology_frozen": True,
            },
        )
        write_refinement_completion(
            self.fixture_root / "refined", manifest_path, checkpoint,
            "owner", "run_receipt", config,
        )
        receipt = json.loads(
            (self.fixture_root / "refined" / "joint_refinement.json").read_text()
        )
        self.assertEqual(receipt["refinement_stats"]["gaussian_delta"], 0)
        self.assertTrue(refinement_is_valid(
            self.fixture_root / "refined", manifest_path, checkpoint,
            "owner", "run_receipt", config,
        ))
        (checkpoint / "point_cloud.ply").write_bytes(b"changed")
        self.assertFalse(refinement_is_valid(
            self.fixture_root / "refined", manifest_path, checkpoint,
            "owner", "run_receipt", config,
        ))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA rasterizer")
    def test_renderer_path_keeps_every_snapshot_attribute_frozen(self):
        try:
            from gaussian_renderer import render
        except (ImportError, OSError) as error:
            self.skipTest(f"CUDA rasterizer unavailable: {error}")

        from scene.gaussian_model import GaussianModel
        exposure = torch.eye(3, 4).tolist()
        exposure[0][3] = 0.17
        exposure_path = self.fixture_root / "exposure.json"
        exposure_path.write_text(json.dumps({"synthetic.png": exposure}))
        exposure_model = GaussianModel(0)
        self.assertTrue(exposure_model.load_exposure(
            exposure_path, ["synthetic.png"], freeze=True
        ))
        torch.testing.assert_close(
            exposure_model.get_exposure_from_name("synthetic.png"),
            torch.tensor(exposure, device="cuda"),
        )
        self.assertTrue(exposure_model.exposure_frozen)

        payload = {
            "xyz": torch.tensor([[0.0, 0.0, 0.5]]),
            "features_dc": torch.tensor([[[0.0, 0.0, 0.0]]]),
            "features_rest": torch.zeros((1, 0, 3)),
            "opacity": torch.tensor([[2.0]]),
            "scaling": torch.full((1, 3), -2.0),
            "rotation": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            "active_sh_degree": 0,
        }

        class TrainableSnapshot(FrozenGaussianSnapshot):
            def __init__(self, value):
                super().__init__(value, device="cuda")
                for name in ("_xyz", "_features_dc", "_features_rest", "_opacity",
                             "_scaling", "_rotation"):
                    setattr(self, name, torch.nn.Parameter(getattr(self, name).clone()))

        owner = TrainableSnapshot(payload)
        snapshot = FrozenGaussianSnapshot(payload, device="cuda")
        snapshot._features_dc = snapshot._features_dc + 1.0
        before = {
            name: getattr(snapshot, name).clone()
            for name in ("_xyz", "_features_dc", "_features_rest", "_opacity",
                         "_scaling", "_rotation")
        }
        camera = SimpleNamespace(
            image_height=16, image_width=16, FoVx=1.0, FoVy=1.0,
            world_view_transform=torch.eye(4, device="cuda"),
            projection_matrix=torch.eye(4, device="cuda"),
            full_proj_transform=torch.eye(4, device="cuda"),
            camera_center=torch.zeros(3, device="cuda"),
            image_name="synthetic.png",
        )
        pipe = SimpleNamespace(
            convert_SHs_python=False, compute_cov3D_python=False, debug=False,
        )
        background = torch.zeros(3, device="cuda")
        owner.get_exposure_from_name = lambda _: torch.tensor(exposure, device="cuda")
        gathered = []

        class RecordingRasterizer:
            def __init__(self, raster_settings):
                self.settings = raster_settings

            def __call__(self, **attributes):
                gathered.append(attributes)
                rows = attributes["means3D"].shape[0]
                return (
                    torch.zeros((3, 16, 16), device="cuda"),
                    torch.ones((rows,), device="cuda"),
                    torch.zeros((1, 16, 16), device="cuda"),
                    None, None, None,
                )

        for convert_sh, compute_covariance in ((True, False), (False, True), (True, True)):
            with self.subTest(convert_sh=convert_sh, compute_covariance=compute_covariance):
                indexed_pipe = SimpleNamespace(
                    convert_SHs_python=convert_sh,
                    compute_cov3D_python=compute_covariance,
                    debug=False,
                )
                with mock.patch("gaussian_renderer.GaussianRasterizer", RecordingRasterizer):
                    indexed = render(
                        camera, owner, indexed_pipe, background,
                        indices=torch.tensor([0], device="cuda"),
                    )
                self.assertEqual(indexed["render"].shape, (3, 16, 16))
                self.assertTrue(torch.isfinite(indexed["render"]).all())
                attributes = gathered[-1]
                self.assertEqual(attributes["means3D"].shape[0], 1)
                self.assertEqual(attributes["opacities"].shape[0], 1)
                self.assertEqual(attributes["colors_precomp"] is not None, convert_sh)
                self.assertEqual(attributes["shs"] is not None, not convert_sh)
                self.assertEqual(attributes["cov3D_precomp"] is not None, compute_covariance)
                self.assertEqual(attributes["scales"] is not None, not compute_covariance)
                self.assertEqual(attributes["rotations"] is not None, not compute_covariance)
        with torch.no_grad():
            target = render(camera, snapshot, pipe, background)["render"]
        composite = render(camera, owner, pipe, background, use_trained_exp=True,
                           composite_contexts=[(snapshot, torch.ones_like(snapshot.get_opacity))])["render"]
        loss = (composite - target).abs().mean()
        # Keep the update observable even if the fixture point is culled.
        loss = loss + 1e-3 * (owner._features_dc - 0.5).square().mean()
        loss.backward()
        optimizer = torch.optim.SGD([
            owner._xyz, owner._features_dc, owner._features_rest, owner._opacity,
            owner._scaling, owner._rotation,
        ], lr=0.01)
        optimizer.step()
        for name, value in before.items():
            torch.testing.assert_close(getattr(snapshot, name), value)
            self.assertIsNone(getattr(snapshot, name).grad)
        initial_owner = {
            "_xyz": payload["xyz"], "_features_dc": payload["features_dc"],
            "_opacity": payload["opacity"], "_scaling": payload["scaling"],
            "_rotation": payload["rotation"],
        }
        self.assertTrue(any(
            not torch.equal(getattr(owner, name).detach(), value.cuda())
            for name, value in initial_owner.items()
        ))

        self.assertEqual(owner.get_xyz.shape[0], 1)

        checkpoint_path = self.fixture_root / "owner_only.pth"
        torch.save({"owner_xyz": owner._xyz.detach().cpu()}, checkpoint_path)
        saved = torch.load(checkpoint_path, map_location="cpu")
        self.assertEqual(set(saved), {"owner_xyz"})
        self.assertEqual(saved["owner_xyz"].shape[0], owner.get_xyz.shape[0])


if __name__ == "__main__":
    unittest.main()
