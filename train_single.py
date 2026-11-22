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

import os
import sys
import uuid
from argparse import ArgumentParser, Namespace

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import network_gui, render
from scene import GaussianModel, Scene
from utils.general_utils import get_expon_lr_func, safe_state
from utils.loss_utils import l1_loss, ssim


def direct_collate(batch):
    return batch[0]


def training(dataset, opt, pipe, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    if gaussians.max_radii2D.numel() != len(gaussians.get_xyz):
        gaussians.max_radii2D = torch.zeros(len(gaussians.get_xyz), device=gaussians.get_xyz.device)
    if not hasattr(gaussians, "_exposure"):
        gaussians.exposure_mapping = {camera.image_name: index for index, camera in enumerate(scene.getTrainCameras())}
        gaussians._exposure = torch.nn.Parameter(
            torch.eye(3, 4, device="cuda")[None].repeat(len(gaussians.exposure_mapping), 1, 1)
        )
    gaussians.training_setup(opt)
    first_iter = 0
    if checkpoint:
        parameters, first_iter = torch.load(checkpoint)
        gaussians.restore(parameters, opt)

    depth_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)
    loader_options = {"num_workers": args.data_workers, "collate_fn": direct_collate}
    if args.data_workers:
        loader_options.update(prefetch_factor=1, persistent_workers=True)
    loader = DataLoader(scene.getTrainCameras(), **loader_options)
    if not len(loader):
        raise ValueError("Leaf training requires at least one training camera")
    cameras = iter(loader)
    ema_loss = 0.0
    with tqdm(range(first_iter + 1, opt.iterations + 1), desc="Leaf training") as progress:
        for iteration in progress:
            camera = next(cameras, None)
            if camera is None:
                cameras = iter(loader)
                camera = next(cameras)
            background = torch.rand(3, device="cuda")
            camera.world_view_transform = camera.world_view_transform.cuda()
            camera.projection_matrix = camera.projection_matrix.cuda()
            camera.full_proj_transform = camera.full_proj_transform.cuda()
            camera.camera_center = camera.camera_center.cuda()
            if not args.disable_viewer:
                update_viewer(dataset, gaussians, pipe, background, iteration, opt.iterations)

            gaussians.update_learning_rate(iteration)
            if iteration % 1000 == 0:
                gaussians.oneupSHdegree()
            if iteration - 1 == debug_from:
                pipe.debug = True
            package = render(camera, gaussians, pipe, background, use_trained_exp=True)
            image = package["render"]
            if camera.alpha_mask is not None:
                image = image * camera.alpha_mask.cuda()
            target = camera.original_image.cuda()
            photo = (1 - opt.lambda_dssim) * l1_loss(image, target) + opt.lambda_dssim * (1 - ssim(image, target))
            loss = photo
            weight = depth_weight(iteration)
            if weight > 0 and camera.depth_reliable:
                error = (package["depth"] - camera.invdepthmap.cuda()) * camera.depth_mask.cuda()
                loss = photo + weight * error.abs().mean()
            loss.backward()

            with torch.no_grad():
                if iteration % 10 == 0 or iteration == opt.iterations:
                    ema_loss = 0.4 * photo.item() + 0.6 * ema_loss
                    progress.set_postfix(loss=f"{ema_loss:.7f}", gaussians=len(gaussians.get_xyz))
                if iteration in saving_iterations:
                    scene.save(iteration)
                if iteration < opt.densify_until_iter:
                    visible = package["visibility_filter"]
                    gaussians.max_radii2D[visible] = torch.maximum(gaussians.max_radii2D[visible], package["radii"])
                    gaussians.add_densification_stats(package["viewspace_points"], visible)
                    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                        gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent)
                    if iteration % opt.opacity_reset_interval == 0 or (
                            dataset.white_background and iteration == opt.densify_from_iter):
                        gaussians.reset_opacity()

                if iteration < opt.iterations and gaussians.exposure_optimizer is not None:
                    gaussians.exposure_optimizer.step()
                    gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                if gaussians.skybox_locked:
                    for group in gaussians.optimizer.param_groups:
                        grad = group["params"][0].grad
                        if grad is not None:
                            grad[:gaussians.skybox_points] = 0
                if gaussians._opacity.grad is not None:
                    relevant = gaussians._opacity.grad.flatten().nonzero().flatten()
                    gaussians.optimizer.step(relevant)
                    gaussians.optimizer.zero_grad(set_to_none=True)
                if not dataset.skip_scale_big_gauss:
                    scales = gaussians.get_scaling
                    large = scales.amax(dim=1) > scene.cameras_extent * 0.02
                    if gaussians.scaffold_points is not None:
                        large[:gaussians.scaffold_points] = False
                    gaussians._scaling[large] = gaussians.scaling_inverse_activation(scales[large] * 0.8)
                if iteration in checkpoint_iterations:
                    torch.save((gaussians.capture(), iteration), os.path.join(scene.model_path, f"chkpnt{iteration}.pth"))


def update_viewer(dataset, gaussians, pipe, background, iteration, total):
    if network_gui.conn is None:
        network_gui.try_connect()
    while network_gui.conn is not None:
        try:
            camera, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scale = network_gui.receive()
            image_bytes = None
            if camera is not None:
                package = render(camera, gaussians, pipe, background, scale)
                image = package["render"] if keep_alive else package["depth"].repeat(3, 1, 1)
                image_bytes = memoryview((image.clamp(0, 1) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
            network_gui.send(image_bytes, dataset.source_path)
            if do_training and (iteration < total or not keep_alive):
                break
        except (OSError, ValueError, RuntimeError):
            network_gui.conn = None


def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--data_workers", type=int, default=8)
    args = parser.parse_args(sys.argv[1:])
    if args.data_workers < 0 or args.iterations < 1:
        parser.error("Use positive --iterations and nonnegative --data_workers")
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    if args.eval and args.exposure_lr_init > 0 and not args.train_test_exp: 
        print("Reconstructing for evaluation (--eval) with exposure optimization on the train set but not for the test set.")
        print("This will lead to high error when computing metrics. To optimize exposure on the left half of the test images, use --train_test_exp")

    safe_state(args.quiet)

    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    print("\nTraining complete.")
