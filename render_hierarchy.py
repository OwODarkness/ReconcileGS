#
# Copyright (C) 2023 - 2024, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams
from gaussian_hierarchy._C import SizeSelectionWorkspace, get_interpolation_weights
from gaussian_renderer import render_post
from hierarchy_geometry import size_limit_for_tau
from scene import GaussianModel, Scene
from utils.hierarchy_exposure import load_exposure_table
from utils.image_utils import psnr
from utils.loss_utils import ssim


@torch.no_grad()
def render_scene(scene, pipe, output, taus, *, evaluate, use_exposure, save_images, lpips):
    gaussians = scene.gaussians
    cameras = scene.getTestCameras() if evaluate else scene.getTrainCameras()
    if not len(cameras):
        raise ValueError("No cameras in the selected split. Evaluation requires sparse/0/test.txt.")
    background = torch.zeros(3, device="cuda")
    viewdir = torch.zeros(3)
    workspace = SizeSelectionWorkspace(gaussians.nodes.shape[0])
    capacity = gaussians.get_xyz.shape[0]
    indices, parents, nodes, siblings = [
        torch.empty(capacity, device="cuda", dtype=torch.int32) for _ in range(4)
    ]
    interpolation = torch.empty(capacity, device="cuda")

    for tau in taus:
        directory = output / f"render_{tau}"
        directory.mkdir(parents=True, exist_ok=True)
        scores = []
        for index in tqdm(range(len(cameras)), desc=f"Rendering tau={tau}"):
            camera = cameras[index]
            cpu_center = camera.camera_center.cpu()
            camera.world_view_transform = camera.world_view_transform.cuda()
            camera.projection_matrix = camera.projection_matrix.cuda()
            camera.full_proj_transform = camera.full_proj_transform.cuda()
            camera.camera_center = camera.camera_center.cuda()
            threshold = size_limit_for_tau(camera, tau)
            count = workspace.expand_to_size(
                gaussians.nodes, gaussians.boxes, threshold, camera.camera_center, viewdir, indices, parents, nodes,
            )
            if not 0 <= count <= capacity:
                raise RuntimeError(f"Hierarchy selection returned {count} rows for capacity {capacity}")
            if count:
                get_interpolation_weights(
                    nodes[:count], threshold, gaussians.nodes, gaussians.boxes,
                    cpu_center, viewdir, interpolation, siblings,
                )
            image = render_post(
                camera, gaussians, pipe, background, render_indices=indices[:count], parent_indices=parents,
                interpolation_weights=interpolation, num_node_kids=siblings, use_trained_exp=use_exposure,
            )["render"].clamp(0, 1)
            if camera.alpha_mask is not None:
                image = image * camera.alpha_mask.cuda()
            if save_images:
                save_image(image, directory / f"{index:05d}.png")
            if evaluate:
                target = camera.original_image.cuda()
                if use_exposure:
                    image, target = image[..., image.shape[-1] // 2:], target[..., target.shape[-1] // 2:]
                values = [psnr(image[None], target[None]).mean(), ssim(image, target)]
                if lpips is not None:
                    values.append(lpips(image[None], target[None]).mean())
                scores.append(torch.stack(values))
        if scores:
            metrics = dict(zip(("psnr", "ssim", "lpips"), torch.stack(scores).mean(0).tolist()))
            metrics.update(tau=tau, camera_count=len(cameras))
            (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            print(f"tau={tau} " + " ".join(f"{key.upper()}={value:.5f}"
                                          for key, value in metrics.items() if key in ("psnr", "ssim", "lpips")))


def main():
    parser = ArgumentParser(description="Render a ReconcileGS hierarchy")
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--taus", nargs="+", type=float, default=[0., 3., 6., 15.])
    parser.add_argument("--skip_image_write", action="store_true")
    parser.add_argument("--skip_lpips", action="store_true")
    args = parser.parse_args()
    if not args.hierarchy or any(tau < 0 for tau in args.taus):
        parser.error("Provide --hierarchy and nonnegative --taus")

    dataset, pipe = model.extract(args), pipeline.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    gaussians.active_sh_degree = dataset.sh_degree
    exposure_path = Path(dataset.hierarchy).parent / "exposure.json"
    exposures = load_exposure_table(exposure_path) if args.train_test_exp else None
    if not args.model_path:
        dataset.model_path = str(Path(args.hierarchy).resolve().parent)
    scene = Scene(dataset, gaussians, create_from_hier=True, shuffle=False,
                  hierarchy_exposures=exposures, hierarchy_exposure_source=exposure_path)
    lpips = None
    if args.eval and not args.skip_lpips:
        from lpipsPyTorch.modules.lpips import LPIPS
        lpips = LPIPS(net_type="vgg", version="0.1").cuda().eval()
    render_scene(scene, pipe, args.out_dir, args.taus, evaluate=args.eval, use_exposure=args.train_test_exp,
                 save_images=not args.skip_image_write, lpips=lpips)


if __name__ == "__main__":
    main()
