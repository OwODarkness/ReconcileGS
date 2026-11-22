"""Refine one chunk with frozen neighbor snapshots."""

from copy import copy
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from joint_consistency_aux import build_aux_features
from joint_consistency_training import AuxTrainingBatch


PARAMETERS = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation")


class _CameraPrefetch:
    def __init__(self, cameras, start, workers):
        self.cameras, self.cursor = cameras, start
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="jt10-camera")
        self.pending = deque()
        for _ in range(workers):
            self._submit()

    def _submit(self):
        self.pending.append(self.executor.submit(self.cameras.__getitem__, self.cursor % len(self.cameras)))
        self.cursor += 1

    def next(self):
        camera = self.pending.popleft().result()
        self._submit()
        return camera

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()


@dataclass
class InterfaceView:
    neighbor: str
    mask: torch.Tensor
    ghost_rgb: torch.Tensor | None
    ghost_depth: torch.Tensor | None
    rect: tuple


@dataclass
class CompositeJointBatch:
    owner: torch.Tensor
    composite: torch.Tensor
    target: torch.Tensor
    valid: torch.Tensor
    owner_depth: torch.Tensor
    interfaces: list
    photo_loss: torch.Tensor
    depth_loss: torch.Tensor
    viewspace_points: torch.Tensor
    visibility_filter: torch.Tensor
    radii: torch.Tensor


def _project_rect(camera, corners):
    """Project the visible slab corners using the training crop convention."""
    clip = corners @ camera.full_proj_transform
    height, width = camera.image_height, camera.image_width
    if (clip[:, 3] <= 1e-6).all():
        return None
    clip = clip[clip[:, 3] > 1e-6]
    ndc = clip[:, :2] / clip[:, 3:4]
    low, high = ndc.amin(0), ndc.amax(0)
    if low[0] > 1 or low[1] > 1 or high[0] < -1 or high[1] < -1:
        return None
    lo = torch.floor((low + 1.) * .5 * torch.tensor([width, height])).long()
    hi = torch.ceil((high + 1.) * .5 * torch.tensor([width, height])).long()
    return (int(lo[0].clamp(0, width - 1)), int(lo[1].clamp(0, height - 1)),
            int(hi[0].clamp(0, width - 1)) + 1, int(hi[1].clamp(0, height - 1)) + 1)


def _crop(value, x, y, size):
    height, width = value.shape[-2:]
    result = value[..., max(0, y):min(height, y + size), max(0, x):min(width, x + size)]
    return F.pad(result, (max(0, -x), max(0, x + size - width),
                          max(0, -y), max(0, y + size - height)))


def interface_crop(batch, view, camera, owner, *, crop_size, halo, token):
    x0, y0, x1, y1 = view.rect
    # Deterministic coverage changes without consuming the Gaussian camera RNG.
    digest = hashlib.sha256(f"{owner}:{view.neighbor}:{token}".encode()).digest()
    x = x0 + int.from_bytes(digest[:4], "little") % max(1, x1 - x0 - crop_size + 1)
    y = y0 + int.from_bytes(digest[4:8], "little") % max(1, y1 - y0 - crop_size + 1)
    size = crop_size + 2 * halo
    x, y = x - halo, y - halo
    values = [_crop(value, x, y, size).unsqueeze(0) for value in
              (batch.composite, batch.owner, view.ghost_rgb, batch.owner_depth,
               view.ghost_depth, view.mask[None].float())]
    grid_y, grid_x = torch.meshgrid(
        torch.arange(y, y + size, device=batch.owner.device, dtype=torch.float32),
        torch.arange(x, x + size, device=batch.owner.device, dtype=torch.float32), indexing="ij")
    ndc = torch.stack(((grid_x + .5) * 2 / camera.image_width - 1,
                       (grid_y + .5) * 2 / camera.image_height - 1,
                       torch.ones_like(grid_x), torch.ones_like(grid_x)), dim=-1)
    if not hasattr(camera, "inverse_projection"):
        camera.inverse_projection, _ = torch.linalg.inv_ex(camera.full_proj_transform)
    world = ndc @ camera.inverse_projection
    xyz = world[..., :3] / world[..., 3:4]
    rays = F.normalize(xyz - camera.camera_center, dim=-1).permute(2, 0, 1)[None]
    uv = torch.stack(((grid_x - x) * 2 / max(size - 1, 1) - 1,
                      (grid_y - y) * 2 / max(size - 1, 1) - 1))[None]
    features = build_aux_features(*values, rays, uv, owner=owner, neighbor=view.neighbor)
    mask = values[-1] * _crop(batch.valid, x, y, size)[None]
    if halo:
        core = torch.zeros_like(mask)
        core[..., halo:-halo, halo:-halo] = 1
        mask = mask * core
    return AuxTrainingBatch(view.neighbor, features, values[0].detach(),
                            _crop(batch.target, x, y, size)[None].detach(), mask.detach(),
                            _crop(batch.valid, x, y, size)[None].detach()), x, y


class JointOwnerSession:
    def __init__(self, owner, dataset, opt, pipe, manifest_path, base_model, output_dir, settings):
        from scene import Scene, GaussianModel
        from joint_training import load_manifest, merger_taper_weights
        from utils.general_utils import get_expon_lr_func

        self.owner, self.opt, self.pipe, self.settings = owner, opt, pipe, settings
        self.manifest_path = str(manifest_path)
        self.base_model = str(base_model)
        self.output_dir = str(output_dir)
        dataset = copy(dataset)
        dataset.model_path = self.base_model
        self.model = GaussianModel(dataset.sh_degree)
        provenance = json.loads(Path(manifest_path).read_text())
        source = Path(provenance["owner_base_checkpoint"]["path"])
        iteration_dir = source.parent if source.is_file() else source
        source_iteration = int(iteration_dir.name.removeprefix("iteration_"))
        python_rng = random.getstate()
        try:
            random.seed(settings["seed"])
            self.scene = Scene(dataset, self.model, load_iteration=source_iteration)
        finally:
            random.setstate(python_rng)
        self.scene.model_path = self.output_dir
        info_path = Path(base_model) / "point_cloud" / f"iteration_{self.scene.loaded_iter}" / "pc_info.txt"
        info = info_path.read_text().splitlines()
        if len(info) < 2 or not 0 <= int(info[0]) <= int(info[1]) <= len(self.model.get_xyz):
            raise RuntimeError(f"{owner}: valid scaffold/skybox provenance is required")
        self.model.skybox_points, self.model.scaffold_points = map(int, info[:2])
        self.model.skybox_locked = True
        if not hasattr(self.model, "_exposure"):
            raise RuntimeError(f"{owner}: base exposure.json is required")
        self.model.exposure_frozen = True
        self.model._exposure.requires_grad_(False)
        self.model.training_setup(opt)
        self.model.max_radii2D = torch.zeros(len(self.model.get_xyz), device="cuda")
        self.white_background = bool(dataset.white_background)
        manifest, snapshots = load_manifest(
            manifest_path, device="cuda", expected_owner=owner, expected_base_model=base_model,
            expected_source_chunk=dataset.source_path,
            expected_training_config=settings["training_config"])
        if not manifest.get("owner_exposure"):
            raise RuntimeError(f"{owner}: fingerprinted exposure is required")
        self.interface_corners = {}
        for record, snapshot in snapshots:
            if record.get("source_scaffold_prefix_count") is None or record.get("snapshot_round") != 0:
                raise RuntimeError("Joint training requires snapshots that exclude the scaffold")
            if not len(snapshot.get_xyz):
                continue
            bounds = list(zip(record["region_min"], record["region_max"]))
            if any(hi - lo > 1e6 for lo, hi in bounds):
                xyz = snapshot.get_xyz
                low, high = torch.stack((xyz.amin(0), xyz.amax(0))).tolist()
                bounds = [(low[i], high[i]) if hi - lo > 1e6 else (lo, hi)
                          for i, (lo, hi) in enumerate(bounds)]
            self.interface_corners[record["interface_id"]] = torch.tensor(
                [(*corner, 1.) for corner in itertools.product(*bounds)], dtype=torch.float32,
            )
        centers = manifest["chunk_centers"]
        self.center_names = sorted(centers)
        self.centers = torch.tensor(
            [[float(v) for v in centers[name]] for name in self.center_names], device="cuda",
        )
        self.snapshots = [
            (record, snapshot, merger_taper_weights(
                snapshot.get_xyz, self.center_names.index(record["neighbor"]), self.centers))
            for record, snapshot in snapshots if len(snapshot.get_xyz)
        ]
        self.rect_cache = {}
        self.owner_step = 0
        self.skip_scale_big_gauss = bool(getattr(dataset, "skip_scale_big_gauss", False))
        self.camera_cursor = 0
        self.cameras = self.scene.getTrainCameras()
        self.camera_prefetch = None
        if not len(self.cameras):
            raise RuntimeError(f"{owner}: no training cameras")
        coverage = settings["training_config"].get("interface_coverage")
        self.aux_camera_indices = range(len(self.cameras))
        if coverage is not None:
            names = {name for row in coverage["directions"].values()
                     if row["owner"] == owner and row["eligible"] for name in row["camera_names"]}
            self.aux_camera_indices = [index for index, info in enumerate(self.cameras.list_cam_infos)
                                       if info.image_name in names]
            if not self.aux_camera_indices:
                raise RuntimeError(f"{owner}: covered training cameras no longer match the coverage plan")
        seed = settings["seed"] + int.from_bytes(hashlib.sha256(owner.encode()).digest()[:4], "little")
        self.aux_rng = random.Random(seed)
        self.depth_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final,
                                              max_steps=opt.iterations)

    def next_camera(self, auxiliary=False):
        if auxiliary:
            camera = self.cameras[self.aux_rng.choice(self.aux_camera_indices)]
        else:
            workers = self.settings.get("data_workers", 0)
            if workers:
                if self.camera_prefetch is None:
                    self.camera_prefetch = _CameraPrefetch(self.cameras, self.camera_cursor, workers)
                camera = self.camera_prefetch.next()
            else:
                camera = self.cameras[self.camera_cursor % len(self.cameras)]
            self.camera_cursor += 1
        if camera.image_name not in self.rect_cache:
            self.rect_cache[camera.image_name] = {
                interface: _project_rect(camera, corners)
                for interface, corners in self.interface_corners.items()
            }
        for name in ("world_view_transform", "projection_matrix", "full_proj_transform", "camera_center"):
            setattr(camera, name, getattr(camera, name).to(self.model.get_xyz.device))
        return camera

    def build_batch(self, camera, *, need_features=False, auxiliary=False):
        from gaussian_renderer import render
        from joint_training import interface_mask, merger_taper_weights, routed_composite_photo_loss
        from utils.loss_utils import l1_loss, ssim

        background = torch.zeros(3, device="cuda") if auxiliary else torch.rand(3, device="cuda")
        owner_pkg = render(camera, self.model, self.pipe, background, use_trained_exp=True)
        owner = owner_pkg["render"]
        target = camera.original_image.to(owner.device)
        valid = torch.ones_like(target[:1]) if camera.alpha_mask is None else camera.alpha_mask.to(owner.device)
        owner = owner * valid
        for _, snapshot, _ in self.snapshots:
            snapshot.active_sh_degree = self.model.active_sh_degree
        if self.snapshots:
            weights = merger_taper_weights(self.model.get_xyz, self.center_names.index(self.owner), self.centers)
            composite_pkg = render(camera, self.model, self.pipe, background, use_trained_exp=True,
                                   composite_contexts=[(s, w) for _, s, w in self.snapshots],
                                   gaussian_opacity_weight=weights)
            composite = composite_pkg["render"] * valid
        else:
            composite = owner
        seam = torch.zeros_like(owner[0], dtype=torch.bool)
        interfaces = []
        with torch.no_grad():
            for record, snapshot, weight in self.snapshots:
                rect = self.rect_cache[camera.image_name][record["interface_id"]]
                if rect is None:
                    continue
                ghost = render(camera, snapshot, self.pipe, background, gaussian_opacity_weight=weight)
                mask = interface_mask(camera, ghost["depth"], rect)
                seam |= mask
                rgb = None
                if need_features:
                    rgb = ghost["render"]
                    exposure = self.model.get_exposure_from_name(camera.image_name)
                    rgb = (rgb.permute(1, 2, 0) @ exposure[:3, :3]).permute(2, 0, 1)
                    rgb = rgb + exposure[:3, 3, None, None]
                    rgb = rgb.clamp(0., 1.) * valid
                interfaces.append(InterfaceView(record["neighbor"], mask, rgb,
                                                ghost["depth"] if need_features else None, rect))
        photo = routed_composite_photo_loss(owner, composite, target, seam, valid, self.opt.lambda_dssim,
                                             1.0) if self.snapshots else (
            (1 - self.opt.lambda_dssim) * l1_loss(owner, target) + self.opt.lambda_dssim * (1 - ssim(owner, target)))
        depth = owner.new_zeros(())
        if self.depth_weight(self.owner_step + 1) > 0 and camera.depth_reliable:
            depth = self.depth_weight(self.owner_step + 1) * torch.abs(
                (owner_pkg["depth"] - camera.invdepthmap.to(owner.device)) * camera.depth_mask.to(owner.device)).mean()
        batch = CompositeJointBatch(owner, composite, target, valid, owner_pkg["depth"], interfaces,
                                   photo, depth,
                                   owner_pkg["viewspace_points"],
                                   owner_pkg["visibility_filter"], owner_pkg["radii"])
        return batch

    def step(self, phase, registry, *, crop_size, halo):
        from joint_spatial_guidance import spatial_guidance_from_batch

        iteration = self.owner_step + 1
        self.model.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            self.model.oneupSHdegree()
        camera = self.next_camera()
        batch = self.build_batch(camera, need_features=phase.needs_guidance)
        loss = batch.photo_loss + batch.depth_loss
        if phase.needs_guidance:
            loss = loss + spatial_guidance_from_batch(
                batch, camera, self.owner, registry, phase, crop_size=crop_size, halo=halo, token=iteration,
            )
        loss.backward()
        self.owner_step = iteration
        # Export the same pre-final-update state as leaf training.
        if iteration == self.opt.iterations:
            self.model.optimizer.zero_grad(set_to_none=True)
            return loss.detach()

        with torch.no_grad():
            self._mutate_topology(batch, iteration)
            for name in PARAMETERS:
                grad = getattr(self.model, name).grad
                if grad is not None:
                    grad[:self.model.skybox_points] = 0
            if self.model._opacity.grad is not None:
                relevant = self.model._opacity.grad.flatten().nonzero().flatten()
                self.model.optimizer.step(relevant)
                self.model.optimizer.zero_grad(set_to_none=True)
            if not self.skip_scale_big_gauss:
                scales = self.model.get_scaling
                large = scales.amax(dim=1) > self.scene.cameras_extent * 0.02
                if self.model.scaffold_points is not None:
                    large[:self.model.scaffold_points] = False
                self.model._scaling[large] = self.model.scaling_inverse_activation(scales[large] * 0.8)
        return loss.detach()

    def _mutate_topology(self, batch, iteration):
        if iteration >= self.opt.densify_until_iter:
            return
        visible = batch.visibility_filter
        self.model.max_radii2D[visible] = torch.maximum(self.model.max_radii2D[visible], batch.radii)
        self.model.add_densification_stats(batch.viewspace_points, visible)
        if iteration > self.opt.densify_from_iter and iteration % self.opt.densification_interval == 0:
            self.model.densify_and_prune(self.opt.densify_grad_threshold, 0.005, self.scene.cameras_extent)
        if iteration % self.opt.opacity_reset_interval == 0 or (
                self.white_background and iteration == self.opt.densify_from_iter):
            self.model.reset_opacity()

    def export_leaf(self):
        if self.owner_step != self.opt.iterations:
            raise RuntimeError("cannot export an incomplete owner")
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        self.scene.save(self.owner_step, force_ply=True)
        return str(Path(self.output_dir) / "point_cloud" / f"iteration_{self.owner_step}")

    def close(self):
        if self.camera_prefetch is not None:
            self.camera_prefetch.close()
            self.camera_prefetch = None
