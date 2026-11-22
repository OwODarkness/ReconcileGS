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

import json
import os
import shutil
from argparse import ArgumentParser, Namespace
from pathlib import Path
from uuid import uuid4

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_hierarchy._C import expand_to_size, get_interpolation_weights, write_hierarchy
from gaussian_renderer import render_post
from hierarchy_geometry import FixedHierarchy, size_limit_for_tau
from merge_compatible import (
    EffectiveHierarchyCache,
    FrozenNativeHierarchyContext,
    NativeCutWorkspace,
    VirtualMerge,
    build_virtual_merge,
    compact_virtual_view_for_cut,
)
from scene import GaussianModel, Scene
from utils.general_utils import safe_state
from utils.hierarchy_exposure import load_exposure_table, write_exposure_table
from utils.loss_utils import l1_loss, ssim

try:
    from gaussian_hierarchy._C import SizeSelectionWorkspace
except ImportError:
    SizeSelectionWorkspace = None


def direct_collate(x):
    return x


def _load_merge_contexts(chunks_dir, chunk_id, chunk_order, hierarchy_map):

    chunk_paths = Path(chunks_dir)
    order = list(chunk_order)
    if len(order) < 2 or len(set(order)) != len(order) or chunk_id not in order:
        raise ValueError("merge chunk order must uniquely include at least two chunk IDs")
    centers = []
    for name in order:
        center_path = chunk_paths / name / "center.txt"
        values = [float(value) for value in center_path.read_text().split()]
        if len(values) != 3:
            raise ValueError(f"invalid chunk center file: {center_path}")
        centers.append(values)
    centers = torch.tensor(centers, dtype=torch.float32, device="cuda")
    mapping = {}
    for item in hierarchy_map:
        name, separator, path = item.partition("=")
        if not separator or not name or not path:
            raise ValueError("--merge_context_hierarchy must be CHUNK_ID=PATH")
        if name in mapping:
            raise ValueError(f"duplicate context hierarchy for {name}")
        mapping[name] = Path(path)
    name_to_index = {name: index for index, name in enumerate(order)}
    contexts = []
    for neighbor in order:
        if neighbor == chunk_id:
            continue
        if neighbor not in mapping:
            raise ValueError(
                f"missing frozen context hierarchy for neighbor {neighbor}"
            )
        contexts.append(FrozenNativeHierarchyContext(
            mapping[neighbor], name_to_index[neighbor],
            centers,
        ))
    return centers, name_to_index[chunk_id], contexts


def _build_owner_view(gaussians, hierarchy, centers, chunk_index, cache):
    from joint_training import merger_taper_weights

    boxes = hierarchy.refit_boxes(gaussians.boxes, gaussians)
    source_ids = hierarchy.source_ids
    positions = gaussians._xyz.index_select(0, source_ids)
    positions = torch.where((source_ids == 0)[:, None], centers[chunk_index], positions)
    taper, hard_taper = merger_taper_weights(
        positions, chunk_index, centers, straight_through=True, return_hard=True,
    )
    merged = build_virtual_merge(
        hierarchy.nodes, boxes, positions.detach(), centers, chunk_index,
        cache=cache, precomputed_owner_weights=hard_taper,
    )
    return VirtualMerge(
        merged.nodes, merged.boxes, source_ids[merged.source_ids],
        taper.reshape(-1)[merged.source_ids], source_ids[merged.root_source_ids], merged.cut_order,
    )


@torch.no_grad()
def _save_hierarchy(gaussians, destination, boxes):
    count = gaussians._xyz.shape[0] - gaussians.skybox_points
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        write_hierarchy(
            str(temporary), gaussians._xyz[:count],
            torch.cat((gaussians._features_dc[:count], gaussians._features_rest[:count]), dim=1),
            gaussians.opacity_activation(gaussians._opacity[:count]),
            gaussians._scaling[:count], gaussians._rotation[:count], gaussians.nodes, boxes,
        )
        if not temporary.is_file() or not temporary.stat().st_size:
            raise RuntimeError(f"Hierarchy writer produced no output: {destination}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _photo_loss(image, target, camera, opt):
    if camera.alpha_mask is not None:
        image = image * camera.alpha_mask.cuda()
    l1 = l1_loss(image, target)
    return (1.0 - opt.lambda_dssim) * l1 + opt.lambda_dssim * (1.0 - ssim(image, target))


def _single_render(camera, gaussians, pipe, background, limit, expand, buffers, viewdir):
    render_ids, parent_ids, node_ids, interpolation, siblings = buffers
    count = int(expand(
        gaussians.nodes, gaussians.boxes, limit, camera.camera_center, viewdir,
        render_ids, parent_ids, node_ids,
    ))
    if not 0 <= count <= render_ids.numel():
        raise RuntimeError(f"Hierarchy cut returned {count} rows for capacity {render_ids.numel()}")
    if count:
        get_interpolation_weights(
            node_ids[:count], limit, gaussians.nodes, gaussians.boxes,
            camera.cpu_center, viewdir, interpolation, siblings,
        )
    package = render_post(
        camera, gaussians, pipe, background, render_indices=render_ids[:count],
        parent_indices=parent_ids, interpolation_weights=interpolation,
        num_node_kids=siblings, use_trained_exp=True,
    )
    return package["render"]


def training(dataset, opt, pipe, args):
    merge = args.merge_compatible_training
    if merge:
        from diff_gaussian_rasterization import _C
        if not hasattr(_C, "rasterize_gaussians_backward_prefix"):
            raise RuntimeError("Install the bundled hierarchy-rasterizer to train with frozen context")

    prepare_output_and_logger(dataset)
    output = Path(dataset.model_path)
    exposure_source = Path(args.exposure_file) if args.exposure_file else Path(dataset.hierarchy).parent / "exposure.json"
    exposures = load_exposure_table(exposure_source)
    gaussians = GaussianModel(dataset.sh_degree)
    gaussians.active_sh_degree = dataset.sh_degree
    scene = Scene(
        dataset, gaussians, create_from_hier=True, hierarchy_exposures=exposures,
        hierarchy_exposure_source=exposure_source,
    )
    cameras = scene.getTrainCameras()
    if len(cameras) == 0:
        raise ValueError("Post-train requires at least one training camera")
    gaussians.training_setup(opt, our_adam=False)
    if merge:
        gaussians.optimizer.defaults.update(fused=True, foreach=False)
        for group in gaussians.optimizer.param_groups:
            group.update(fused=True, foreach=False)
        centers, owner, contexts = _load_merge_contexts(
            args.merger_chunks_dir, args.merger_chunk_id, args.merger_chunk_order,
            args.merge_context_hierarchy,
        )
        cutoff = max(1, round(opt.iterations * 0.15))
        merge_cache = EffectiveHierarchyCache()
        merge_workspace = NativeCutWorkspace(len(centers), [context.virtual.boxes[0] for context in contexts])

    hierarchy = FixedHierarchy(
        gaussians.nodes, gaussians.boxes, gaussians._xyz.shape[0] - gaussians.skybox_points,
    )
    anchor_source = Path(dataset.hierarchy).resolve().parent / "anchors.bin"
    anchor_output = output.resolve() / "anchors.bin"
    if anchor_source != anchor_output and anchor_source.is_file():
        shutil.copyfile(anchor_source, anchor_output)
    exposure_output = output.resolve() / "exposure.json"
    if exposure_source.resolve() != exposure_output:
        write_exposure_table(exposure_output, exposures)
    provenance = {
        "exposure_source": str(exposure_source.resolve()),
        "iterations": opt.iterations,
    }
    if merge:
        provenance["merge_compatible"] = {
            "chunk_id": args.merger_chunk_id,
            "chunk_order": args.merger_chunk_order,
            "frozen_contexts": args.merge_context_hierarchy,
            "adapt_iterations": cutoff,
        }

    loader_options = {"num_workers": args.data_workers, "collate_fn": direct_collate}
    if args.data_workers > 0:
        loader_options.update(prefetch_factor=1, persistent_workers=True)
    loader = DataLoader(cameras, **loader_options)
    camera_iterator = iter(loader)
    capacity = gaussians._xyz.shape[0]
    ids = torch.empty(capacity, dtype=torch.int32, device="cuda")
    buffers = (ids, torch.empty_like(ids), torch.empty_like(ids),
               torch.empty(capacity, device="cuda"), torch.empty_like(ids))
    workspace = SizeSelectionWorkspace(gaussians.nodes.shape[0]) if SizeSelectionWorkspace else None
    expand = workspace.expand_to_size if workspace is not None else expand_to_size
    viewdir = torch.zeros(3)
    background = torch.full((3,), float(dataset.white_background), device="cuda")
    taus = (0.0, 3.0, 6.0, 15.0)
    destination = output / "hierarchy.hier_opt"
    progress = tqdm(range(1, opt.iterations + 1), desc="Post-train")
    with progress:
        for iteration in progress:
            batch = next(camera_iterator, None)
            if batch is None:
                camera_iterator = iter(loader)
                batch = next(camera_iterator)
            camera = batch[0]
            camera.world_view_transform = camera.world_view_transform.cuda()
            camera.projection_matrix = camera.projection_matrix.cuda()
            camera.full_proj_transform = camera.full_proj_transform.cuda()
            camera.cpu_center = camera.camera_center
            camera.camera_center = camera.camera_center.cuda()
            target = camera.original_image.cuda()
            gaussians.update_learning_rate(iteration)
            if iteration - 1 == args.debug_from:
                pipe.debug = True
            tau = taus[(iteration - 1) % len(taus)]
            merge_forward = merge and iteration > cutoff

            if merge_forward:
                virtual = _build_owner_view(gaussians, hierarchy, centers, owner, merge_cache)
                cut = merge_workspace.select_virtual(virtual, camera, tau, virtual.source_ids.numel() + gaussians.skybox_points)
                view, cut = compact_virtual_view_for_cut(gaussians, virtual, centers, owner, cut)
                frozen = [(context.cut(camera, tau, merge_workspace.cut_boxes[0]), 1.0) for context in contexts]
                package = render_post(
                    camera, view, pipe, background, render_indices=cut[0], parent_indices=cut[1],
                    interpolation_weights=cut[3], num_node_kids=cut[4], use_trained_exp=True,
                    composite_contexts=frozen, gaussian_opacity_weight=view.payload_owner_weights,
                    hierarchy_cut=True,
                )
                image = package["render"]
            else:
                limit = size_limit_for_tau(camera, tau)
                image = _single_render(camera, gaussians, pipe, background, limit, expand, buffers, viewdir)
            loss = _photo_loss(image, target, camera, opt)
            loss.backward()
            if merge_forward:
                del virtual, view, cut, frozen, package
            del image

            with torch.no_grad():
                for group in gaussians.optimizer.param_groups:
                    parameter = group["params"][0]
                    if parameter.grad is None:
                        continue
                    if gaussians.skybox_points and gaussians.skybox_locked:
                        parameter.grad[-gaussians.skybox_points:] = 0
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                if iteration % 10 == 0 or iteration == opt.iterations:
                    progress.set_postfix(loss=f"{loss.item():.6f}")
    boxes = hierarchy.refit_boxes(gaussians.boxes, gaussians, source_order=True)
    _save_hierarchy(gaussians, destination, boxes)

    (output / "posttrain_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def prepare_output_and_logger(args):
    if not args.model_path:
        args.model_path = os.path.join("output", os.getenv("OAR_JOB_ID") or uuid4().hex[:10])
    output = Path(args.model_path)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {output}")
    (output / "cfg_args").write_text(str(Namespace(**vars(args))), encoding="utf-8")


def main():
    parser = ArgumentParser(description="Optimize a chunk hierarchy")
    model = ModelParams(parser)
    optimization = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--exposure_file", help="Leaf exposure.json; defaults to the hierarchy directory")
    parser.add_argument("--data_workers", type=int, default=8)
    parser.add_argument("--merge_compatible_training", action="store_true")
    parser.add_argument("--merger_chunk_id", default="")
    parser.add_argument("--merger_chunk_order", nargs="+", default=[])
    parser.add_argument("--merger_chunks_dir", default="")
    parser.add_argument("--merge_context_hierarchy", action="append", default=[], metavar="CHUNK_ID=PATH")
    args = parser.parse_args()
    if not args.hierarchy or args.iterations < 1 or args.data_workers < 0:
        parser.error("--hierarchy, positive --iterations and non-negative --data_workers are required")
    if args.merge_compatible_training and not (args.merger_chunk_id and args.merger_chunks_dir and args.merger_chunk_order):
        parser.error("Merge training requires the target chunk ID, chunk order and chunks directory")
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    pipe = pipeline.extract(args)
    training(model.extract(args), optimization.extract(args), pipe, args)


if __name__ == "__main__":
    main()
