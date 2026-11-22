import types
import unittest
from unittest import mock

import torch

import gaussian_renderer
from utils.graphics_utils import getProjectionMatrix


class _Model:
    def __init__(self, device):
        self._xyz = torch.tensor([[0., 0., 2.], [1., 0., 2.],
                                  [0., 1., 2.], [0., 0., 4.]], device=device)
        self._features_dc = torch.arange(12., device=device).reshape(4, 1, 3) / 20
        self._features_rest = torch.arange(180., device=device).reshape(4, 15, 3) / 100
        self._opacity = torch.tensor([[0.2], [0.3], [0.4], [0.5]], device=device)
        self._scaling = torch.log(torch.tensor([[1., 2., 3.], [2., 3., 4.],
                                               [3., 4., 5.], [4., 5., 6.]], device=device))
        self._rotation = torch.tensor([[1., 0., 0., 0.]] * 4, device=device)
        self.skybox_points = 1
        self.max_sh_degree = 3
        self.active_sh_degree = 3
        self.scaling_activation = torch.exp
        self.rotation_activation = lambda value: value / value.norm(dim=1, keepdim=True)
        self.opacity_activation = torch.abs

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA renderer fixture")
class CompactRenderPreparationTests(unittest.TestCase):
    def _capture(self, compact, interp):
        device = "cuda"
        model = _Model(device)
        camera = types.SimpleNamespace(
            FoVx=1.0, FoVy=1.0, image_height=8, image_width=8,
            world_view_transform=torch.eye(4, device=device),
            full_proj_transform=torch.eye(4, device=device),
            camera_center=torch.zeros(3, device=device), image_name="sample",
        )
        pipe = types.SimpleNamespace(compute_cov3D_python=False,
                                     convert_SHs_python=False, debug=False)
        captured = {}

        class Rasterizer:
            def __init__(self, raster_settings):
                self.settings = raster_settings

            def __call__(self, **values):
                captured.update({key: value.detach().clone() if torch.is_tensor(value) else value
                                 for key, value in values.items()})
                radii = torch.ones(values["means3D"].shape[0], device=device)
                return torch.zeros((3, 8, 8), device=device), radii, None

        indices = torch.tensor([0, 2], dtype=torch.int32, device=device)
        parents = torch.tensor([1, 1], dtype=torch.int32, device=device)
        weights = torch.tensor([0.75, 0.25], device=device)
        siblings = torch.ones(2, dtype=torch.int32, device=device)
        with mock.patch.object(gaussian_renderer, "GaussianRasterizationSettings",
                               side_effect=lambda **values: values), \
             mock.patch.object(gaussian_renderer, "GaussianRasterizer", Rasterizer):
            gaussian_renderer.render_post(
                camera, model, pipe, torch.zeros(3, device=device),
                render_indices=indices, parent_indices=parents,
                interpolation_weights=weights, num_node_kids=siblings,
                interp_python=interp, append_skybox=True,
                compact_attributes=compact,
            )
        return captured

    def test_compact_interpolation_matches_full_resident_preparation(self):
        compact = self._capture(True, True)
        resident = self._capture(False, True)
        for field in ("means3D", "means2D", "shs", "opacities", "scales", "rotations"):
            torch.testing.assert_close(compact[field], resident[field])

    def test_compact_direct_gather_matches_full_resident_preparation(self):
        compact = self._capture(True, False)
        resident = self._capture(False, False)
        for field in ("means3D", "means2D", "shs", "opacities", "scales", "rotations"):
            torch.testing.assert_close(compact[field], resident[field])

    def test_compact_interpolation_matches_actual_rasterized_rgb(self):
        model = _Model("cuda")
        camera = types.SimpleNamespace(
            FoVx=1.0, FoVy=1.0, image_height=32, image_width=32,
            world_view_transform=torch.eye(4, device="cuda"),
            full_proj_transform=getProjectionMatrix(
                0.01, 100.0, 1.0, 1.0, 0.5, 0.5
            ).transpose(0, 1).cuda(),
            camera_center=torch.zeros(3, device="cuda"), image_name="sample",
        )
        pipe = types.SimpleNamespace(compute_cov3D_python=False,
                                     convert_SHs_python=False, debug=False)
        indices = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
        parents = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
        weights = torch.tensor([0.75, 0.25], device="cuda")
        siblings = torch.ones(2, dtype=torch.int32, device="cuda")

        def render(compact):
            return gaussian_renderer.render_post(
                camera, model, pipe, torch.zeros(3, device="cuda"),
                render_indices=indices, parent_indices=parents,
                interpolation_weights=weights, num_node_kids=siblings,
                interp_python=True, append_skybox=True,
                compact_attributes=compact,
            )["render"]

        with torch.no_grad():
            compact = render(True)
            resident = render(False)
        torch.testing.assert_close(compact, resident, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
