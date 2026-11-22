"""Check native and virtual merger parity on a synthetic CUDA hierarchy."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from contextlib import contextmanager
import uuid
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hierarchy_geometry import size_limit_for_tau
from merge_compatible import (
    FrozenNativeHierarchyContext, NativeCutWorkspace, build_virtual_merge, virtual_gaussian_view,
)


def _require_extension():
    try:
        from gaussian_hierarchy import _C
    except ImportError as error:
        raise RuntimeError(
            "gaussian_hierarchy._C is not importable in the active Python environment"
        ) from error
    required = ("build_subtree_owners", "expand_to_size", "write_hierarchy")
    missing = [name for name in required if not hasattr(_C, name)]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for merge-compatible contract checks")
    if missing:
        raise RuntimeError(
            "Loaded gaussian_hierarchy._C lacks required APIs: " + ", ".join(missing)
        )
    return _C


@contextmanager
def _contract_directory(output_root):
    # Retained artifacts make failed native writer/reload checks inspectable.
    path = output_root / ("merge_contract_" + uuid.uuid4().hex[:12])
    path.mkdir()
    print(f"Contract artifacts: {path}")
    yield path


def run():
    extension = _require_extension()
    device = "cuda"
    # Root merged proxy, zero-owner internal proxy, and two positive-owner
    # terminal descendants. Payload starts are intentionally nonmonotonic.
    nodes = torch.tensor([
        [2, -1, 0, 0, 1, 1, 1],
        [1, 0, 1, 0, 1, 2, 2],
        [0, 1, 3, 1, 0, -1, 0],
        [0, 1, 2, 1, 0, -1, 0],
    ], dtype=torch.int32, device=device)
    boxes = torch.zeros((4, 2, 4), dtype=torch.float32, device=device)
    boxes[:, 0, :3] = -100.0
    boxes[:, 1, :3] = 100.0
    positions = torch.tensor([
        [100., 0., 0.], [9.5, 0., 0.], [-.5, 0., 0.], [.5, 0., 0.],
    ], dtype=torch.float32, device=device)
    centers = torch.tensor([[0., 0., 0.], [10., 0., 0.]], device=device)
    virtual = build_virtual_merge(nodes, boxes, positions, centers, 0)
    if virtual.source_ids.tolist() != [0, 3, 2]:
        raise AssertionError(f"virtual source mapping is wrong: {virtual.source_ids.tolist()}")
    if virtual.nodes.shape[0] != 3 or virtual.nodes[0, 6].item() != 2:
        raise AssertionError("zero-owner internal node did not promote both children")
    if virtual.nodes[:, 0].tolist() != [2, 0, 0]:
        raise AssertionError("virtual promotion changed the surviving native node depths")
    if not torch.equal(virtual.nodes[1:, 1], torch.zeros(2, dtype=torch.int32, device=device)):
        raise AssertionError("promoted descendants do not point to retained root")
    if not torch.equal(virtual.owner_weights, torch.ones_like(virtual.owner_weights)):
        raise AssertionError("surviving payload weights differ from baseline ownership")
    trainable = SimpleNamespace(
        _xyz=torch.nn.Parameter(torch.cat((positions, torch.tensor([[0., 0., 0.]], device=device)))),
        _features_dc=torch.nn.Parameter(torch.zeros((5, 1, 3), device=device)),
        _features_rest=torch.nn.Parameter(torch.zeros((5, 15, 3), device=device)),
        _opacity=torch.nn.Parameter(torch.zeros((5, 1), device=device)),
        _scaling=torch.nn.Parameter(torch.zeros((5, 3), device=device)),
        _rotation=torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * 5, device=device)),
        opacity_activation=torch.sigmoid, scaling_activation=torch.exp,
        rotation_activation=lambda value: torch.nn.functional.normalize(value, dim=-1),
        covariance_activation=lambda scale, modifier, rotation: scale,
        skybox_points=1, active_sh_degree=3, max_sh_degree=3,
        pretrained_exposures=None,
    )
    view = virtual_gaussian_view(trainable, virtual, centers, 0)
    (view.get_xyz.sum() + view.get_opacity.sum()).backward()
    if trainable._xyz.grad is None or trainable._opacity.grad is None:
        raise AssertionError("virtual payload gather did not preserve source gradients")
    if torch.any(trainable._xyz.grad[1] != 0):
        raise AssertionError("zero-owner pruned proxy unexpectedly received a gradient")
    if view.skybox_points != 1 or view._xyz.shape[0] != virtual.source_ids.numel() + 1:
        raise AssertionError("virtual current chunk did not append exactly one skybox")

    # Exercise the real unchanged C++ merger and its native writer/reloader.
    project_root = Path(__file__).resolve().parents[1]
    build = project_root / "submodules" / "gaussianhierarchy" / "build"
    if os.name == "nt":
        build = build / "Release"
    executable = "GaussianHierarchyMerger.exe" if os.name == "nt" else "GaussianHierarchyMerger"
    merger = Path(os.environ.get(
        "GAUSSIAN_HIERARCHY_MERGER",
        str(build / executable),
    ))
    if not merger.is_file():
        raise RuntimeError(f"baseline merger executable is unavailable: {merger}")
    output_root = Path(os.environ.get("MERGE_CONTRACT_OUTPUT_ROOT", str(project_root / "output")))
    output_root.mkdir(parents=True, exist_ok=True)
    with _contract_directory(output_root) as temp:
        root_dir = Path(temp) / "models"
        chunks_dir = Path(temp) / "chunks"
        root_dir.mkdir()
        chunks_dir.mkdir()
        sh = torch.arange(4 * 16 * 3, device=device, dtype=torch.float32).reshape(4, 16, 3)
        alpha = torch.full((4, 1), 0.5, device=device)
        scaling = torch.zeros((4, 3), device=device)
        rotation = torch.tensor([[1., 0., 0., 0.]] * 4, device=device)
        for name, center in (("0_0", (0, 0, 0)), ("1_0", (10, 0, 0))):
            model_dir = root_dir / name
            model_dir.mkdir()
            extension.write_hierarchy(
                str(model_dir / "hierarchy.hier_opt"), positions, sh, alpha,
                scaling, rotation, nodes, boxes,
            )
            chunk_dir = chunks_dir / name
            chunk_dir.mkdir()
            (chunk_dir / "center.txt").write_text(
                f"{center[0]} {center[1]} {center[2]}\n", encoding="utf-8",
            )
        merged_path = Path(temp) / "merged.hier"
        result = subprocess.run(
            [str(merger), str(root_dir), "0", str(chunks_dir), str(merged_path), "0_0", "1_0"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "unchanged baseline merger failed on the synthetic hierarchy:\n"
                + result.stdout + result.stderr
            )
        (merged_pos, merged_sh, merged_alpha, merged_scale, merged_rotation,
         merged_nodes, merged_boxes) = extension.load_hierarchy(str(merged_path))
        if merged_nodes.shape[0] != 6 or merged_pos.shape[0] != 7:
            raise AssertionError(
                f"baseline merged topology/payload unexpected: {merged_nodes.shape}, {merged_pos.shape}"
            )
        # In the first chunk subtree the internal 9.5 proxy is removed and two
        # leaf payloads survive under the root; the second subtree keeps 9.5.
        first_chunk_root = int(merged_nodes[0, 5].item())
        first_child = merged_nodes[first_chunk_root, 5].item()
        first_count = merged_nodes[first_chunk_root, 6].item()
        first_ids = torch.arange(first_child, first_child + first_count, device=merged_nodes.device)
        first_leaf_nodes = merged_nodes[first_ids]
        if first_count != 2 or not torch.all(first_leaf_nodes[:, 0] == 0):
            raise AssertionError("baseline merger did not promote the first chunk's valid leaves")
        if merged_nodes[first_chunk_root, 0].item() != 2:
            raise AssertionError("baseline merger fixture no longer preserves the promoted parent depth")
        first_payloads = torch.cat([
            torch.arange(int(node[2]), int(node[2] + node[3] + node[4]))
            for node in first_leaf_nodes
        ])
        first_positions = merged_pos[first_payloads]
        if not torch.equal(first_positions, positions[virtual.source_ids[1:]].cpu()):
            raise AssertionError("promoted sibling order differs from the unchanged native merger")
        if not torch.allclose(torch.sort(first_positions[:, 0]).values,
                              torch.tensor([-0.5, 0.5], dtype=merged_pos.dtype)):
            raise AssertionError("writer/reload changed promoted source payload positions")
        if not torch.any(torch.isclose(merged_pos[:, 0], torch.tensor(9.5))):
            raise AssertionError("positive-owner neighbor proxy was incorrectly removed")
        actual_subtree_nodes = merged_nodes[torch.tensor(
            [first_chunk_root, int(first_child), int(first_child + 1)],
        )].clone()
        actual_subtree_boxes = merged_boxes[torch.tensor(
            [first_chunk_root, int(first_child), int(first_child + 1)],
        )].clone()
        actual_subtree_nodes[:, 1] = torch.tensor([-1, 0, 0], dtype=torch.int32)
        actual_subtree_nodes[:, 2] = torch.tensor([0, 1, 2], dtype=torch.int32)
        actual_subtree_nodes[:, 5] = torch.tensor([1, -1, -1], dtype=torch.int32)
        actual_subtree_nodes[:, 6] = torch.tensor([2, 0, 0], dtype=torch.int32)
        _assert_native_cut_parity(
            extension, virtual, actual_subtree_nodes.to(device),
            actual_subtree_boxes.to(device), device,
        )
        _assert_global_root_parity(extension, virtual, merged_nodes.to(device),
                                   merged_boxes.to(device), first_chunk_root, device)
        if merged_sh.shape != (7, 16, 3) or merged_alpha.shape != (7, 1):
            raise AssertionError("writer/reload corrupted Gaussian attribute alignment")
        context = FrozenNativeHierarchyContext(
            root_dir / "1_0" / "hierarchy.hier_opt", 1, centers,
            roi_box=((8., -2., -2.), (12., 2., 2.)),
        )
        if context.source_payload_ids.tolist() != [0, 1, 3, 2]:
            raise AssertionError("frozen neighbor payloads were addressed by prefix instead of node.start")
        if hasattr(context, "features") or hasattr(context, "positions"):
            raise AssertionError("frozen context retained its redundant GPU source payload")
        from scene.gaussian_model import GaussianModel
        loaded = GaussianModel(3)
        loaded.create_from_hier(str(merged_path), 1., "")
        for parameter in (loaded._features_dc, loaded._features_rest):
            if parameter.untyped_storage().nbytes() != parameter.numel() * parameter.element_size():
                raise AssertionError("hierarchy SH parameter holds unused coefficient storage")
        del loaded
        roi_boxes = boxes.clone()
        roi_boxes[2, 0, :3] = torch.tensor([.4, -.2, -.2], device=device)
        roi_boxes[2, 1, :3] = torch.tensor([.6, .2, .2], device=device)
        roi_boxes[3, 0, :3] = torch.tensor([-.6, -.2, -.2], device=device)
        roi_boxes[3, 1, :3] = torch.tensor([-.4, .2, .2], device=device)
        roi_path = Path(temp) / "roi.hier"
        extension.write_hierarchy(str(roi_path), positions, sh, alpha, scaling, rotation, nodes, roi_boxes)
        roi_context = FrozenNativeHierarchyContext(
            roi_path, 0, centers, roi_box=((.45, -.1, -.1), (.55, .1, .1)),
        )
        if roi_context.source_payload_ids.tolist() != [0, 1, 3]:
            raise AssertionError("ROI selection changed the native node-to-payload association")
        if roi_context.render_xyz[:, 0].tolist() != [0., .5]:
            raise AssertionError("frozen ROI emitted a payload from the wrong descendant")
        camera = SimpleNamespace(
            FoVx=1.0, image_width=16,
            camera_center=torch.tensor([10., 0., 0.], device=device),
        )
        frozen_cut = context.cut(camera, 15.0)
        repeated_cut = context.cut(camera, 15.0)
        for name in ("get_xyz", "get_features", "get_opacity", "get_scaling", "get_rotation"):
            if not torch.equal(getattr(frozen_cut, name), getattr(repeated_cut, name)):
                raise AssertionError("reused frozen cut workspace changed interpolated attributes")
        if frozen_cut.get_xyz.requires_grad or frozen_cut.get_opacity.requires_grad:
            raise AssertionError("neighbor cut context is not frozen")
        if frozen_cut.skybox_points != 0:
            raise AssertionError("neighbor context duplicated the shared skybox")
        if frozen_cut.get_features.shape[-2:] != (16, 3):
            raise AssertionError("native neighbor context lost SH features")
        _check_renderer_contract(device)
        return str(temp)


def _assert_global_root_parity(extension, virtual, nodes, boxes, chunk_root, device):
    workspace = NativeCutWorkspace(chunk_count=2)
    camera = SimpleNamespace(FoVx=1.0, image_width=16,
                             camera_center=torch.tensor([1000., 0., 0.], device=device))
    for tau in (0., 3., 6., 15.):
        render = torch.empty(16, dtype=torch.int32, device=device)
        parents, selected = torch.empty_like(render), torch.empty_like(render)
        count = extension.expand_to_size(nodes, boxes, size_limit_for_tau(camera, tau),
                                         camera.camera_center, torch.zeros(3), render, parents, selected)
        owner_rows = selected[:count] == chunk_root
        if owner_rows.sum().item() != 1:
            raise AssertionError("real merger coarse fixture did not select the current chunk root")
        cut = workspace.select(virtual.nodes, virtual.boxes, camera, tau, 8)
        if cut[0].tolist() != [0] or cut[3][0].item() != 1.0 or cut[4][0].item() != 2:
            raise AssertionError("virtual cut omitted the coarse root or changed root interpolation/siblings")
        native_interp = torch.empty(16, device=device)
        siblings = torch.empty(16, dtype=torch.int32, device=device)
        extension.get_interpolation_weights(selected[:count], size_limit_for_tau(camera, tau),
                                             nodes, boxes, camera.camera_center.cpu(), torch.zeros(3),
                                             native_interp, siblings)
        if not torch.equal(cut[3][:1], native_interp[:count][owner_rows]):
            raise AssertionError("global-root interpolation disagrees with the real merger")


def _check_renderer_contract(device):
    from gaussian_renderer import render_post

    from types import SimpleNamespace
    from merge_compatible import FrozenCutContext, VirtualMerge, virtual_gaussian_view
    from merge_compatible import compact_virtual_view_for_cut

    source = SimpleNamespace(
        _xyz=torch.nn.Parameter(torch.tensor([[0., 0., 2.], [.2, 0., 2.],
                                              [0., 0., 0.]], device=device)),
        _features_dc=torch.nn.Parameter(torch.zeros((3, 1, 3), device=device)),
        _features_rest=torch.nn.Parameter(torch.zeros((3, 15, 3), device=device)),
        _opacity=torch.nn.Parameter(torch.zeros((3, 1), device=device)),
        _scaling=torch.nn.Parameter(torch.full((3, 3), -2.3, device=device)),
        _rotation=torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * 3, device=device)),
        opacity_activation=torch.sigmoid, scaling_activation=torch.exp,
        rotation_activation=lambda value: torch.nn.functional.normalize(value, dim=-1),
        covariance_activation=lambda scaling, modifier, rotation: scaling,
        skybox_points=1, active_sh_degree=3, max_sh_degree=3,
        pretrained_exposures={"contract": torch.tensor([
            [.5, 0., 0., .1], [0., .5, 0., .1], [0., 0., .5, .1],
        ], device=device)},
    )
    hierarchy = VirtualMerge(
        torch.tensor([[0, -1, 0, 2, 0, -1, 0]], dtype=torch.int32, device=device),
        torch.zeros((1, 2, 4), device=device), torch.tensor([0, 1], device=device),
        torch.tensor([.5, 1.0], device=device), torch.tensor([0], device=device),
    )
    centers = torch.tensor([[0., 0., 0.], [1., 0., 0.]], device=device)
    view = virtual_gaussian_view(source, hierarchy, centers, 0, override_root=False)
    context = FrozenCutContext(
        torch.tensor([[.5, 0., 2.]], device=device), torch.zeros((1, 16, 3), device=device),
        torch.tensor([[.3]], device=device), torch.full((1, 3), .1, device=device),
        torch.tensor([[1., 0., 0., 0.]], device=device),
    )
    blend = torch.tensor([[.8, .2, 0., 0.]], device=device)
    blended_context = FrozenCutContext(context.get_xyz, context.get_features,
                                       context.get_opacity, context.get_scaling, blend)
    if not torch.equal(blended_context.get_rotation, blend):
        raise AssertionError("frozen context renormalized the native post-interpolation quaternion")
    camera = SimpleNamespace(
        FoVx=1., FoVy=1., image_height=8, image_width=8,
        world_view_transform=torch.eye(4, device=device),
        full_proj_transform=torch.eye(4, device=device),
        camera_center=torch.zeros(3, device=device), image_name="contract",
    )
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    selected = torch.tensor([0, 1], dtype=torch.int32, device=device)
    parent = torch.zeros_like(selected)
    interp = torch.ones(2, device=device)
    siblings = torch.ones(2, dtype=torch.int32, device=device)
    kwargs = dict(
        render_indices=selected, parent_indices=parent,
        interpolation_weights=interp, num_node_kids=siblings,
        interp_python=False, append_skybox=True,
        composite_contexts=[(context, 1.0)],
        gaussian_opacity_weight=view.payload_owner_weights,
    )
    unexposed = render_post(
        camera, view, pipe, torch.ones(3, device=device),
        use_trained_exp=False, **kwargs,
    )
    reference_source = SimpleNamespace(**vars(source))
    reference_source._xyz = torch.nn.Parameter(source._xyz.detach().clone())
    reference_source._features_dc = torch.nn.Parameter(source._features_dc.detach().clone())
    reference_source._features_rest = torch.nn.Parameter(source._features_rest.detach().clone())
    reference_source._opacity = torch.nn.Parameter(source._opacity.detach().clone())
    reference_source._opacity.data[0] = torch.logit(torch.tensor(.25, device=device))
    reference_source._scaling = torch.nn.Parameter(source._scaling.detach().clone())
    reference_source._rotation = torch.nn.Parameter(source._rotation.detach().clone())
    unweighted_view = virtual_gaussian_view(
        reference_source,
        VirtualMerge(hierarchy.nodes, hierarchy.boxes, hierarchy.source_ids,
                     torch.ones_like(hierarchy.owner_weights), hierarchy.root_source_ids),
        centers, 0, override_root=False,
    )
    reference = render_post(
        camera, unweighted_view, pipe, torch.ones(3, device=device),
        use_trained_exp=False,
        **{**kwargs, "gaussian_opacity_weight": unweighted_view.payload_owner_weights},
    )
    if not torch.allclose(unexposed["render"], reference["render"], atol=1e-6, rtol=0):
        raise AssertionError("merger opacity ownership was not applied exactly once before render")
    exposed = render_post(
        camera, view, pipe, torch.ones(3, device=device),
        use_trained_exp=True, **kwargs,
    )
    expected = (unexposed["render"].permute(1, 2, 0) * .5 + .1).permute(2, 0, 1).clamp(0, 1)
    if not torch.allclose(exposed["render"], expected, atol=1e-6, rtol=0):
        raise AssertionError("exposure was not applied once to the complete composite")
    if exposed["viewspace_points"].shape[0] != 3:
        raise AssertionError("the owner render did not append exactly one shared skybox")
    if context.get_xyz.requires_grad or context.get_opacity.requires_grad:
        raise AssertionError("frozen context unexpectedly acquired gradients")
    exposed["render"].sum().backward()
    if source._xyz.grad is None or source._opacity.grad is None:
        raise AssertionError("current chunk did not receive renderer gradients")
    _check_compact_render_gradients(source, hierarchy, centers, camera, pipe, device,
                                   render_post, compact_virtual_view_for_cut)


def _check_compact_render_gradients(source, hierarchy, centers, camera, pipe, device,
                                   render_post, compact_view):
    parameters = (source._xyz, source._features_dc, source._features_rest,
                  source._opacity, source._scaling, source._rotation)
    cut = (torch.tensor([1, 0], dtype=torch.int32, device=device),
           torch.tensor([0, 0], dtype=torch.int32, device=device),
           torch.zeros(2, dtype=torch.int32, device=device),
           torch.tensor([.35, 1., 0.], device=device),
           torch.ones(3, dtype=torch.int32, device=device), 1.)
    image_reference, gradient_reference = None, None
    for compact in (False, True):
        for parameter in parameters:
            parameter.grad = None
        if compact:
            view, current_cut = compact_view(source, hierarchy, centers, 0, cut, override_root=False)
        else:
            view = virtual_gaussian_view(source, hierarchy, centers, 0, override_root=False)
            current_cut = cut
        result = render_post(
            camera, view, pipe, torch.ones(3, device=device),
            render_indices=current_cut[0], parent_indices=current_cut[1],
            interpolation_weights=current_cut[3], num_node_kids=current_cut[4],
            gaussian_opacity_weight=view.payload_owner_weights, hierarchy_cut=True,
        )
        result["render"].square().sum().backward()
        gradients = [parameter.grad.clone() for parameter in parameters]
        if not compact:
            image_reference = result["render"].detach().clone()
            gradient_reference = gradients
        elif (not torch.allclose(result["render"], image_reference, atol=1e-6, rtol=0)
              or any(not torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
                     for actual, expected in zip(gradients, gradient_reference))):
            raise AssertionError("cut-only attribute gathering changed pixels or source gradients")

    skyless = SimpleNamespace(**{**vars(source), "skybox_points": 0})
    view = virtual_gaussian_view(skyless, hierarchy, centers, 0, override_root=False)
    empty = torch.empty(0, dtype=torch.int32, device=device)
    result = render_post(camera, view, pipe, torch.ones(3, device=device),
                         render_indices=empty, parent_indices=empty,
                         hierarchy_cut=True)
    if not torch.equal(result["render"], torch.ones_like(result["render"])):
        raise AssertionError("empty native cut fell back to rendering the entire payload")


def _assert_native_cut_parity(extension, virtual, actual_nodes, actual_boxes, device):
    center = torch.zeros(3, dtype=torch.float32, device=device)
    zero_viewdir = torch.zeros(3, dtype=torch.float32)
    for size in (0.1, 4.0):
        buffers = []
        for nodes, boxes in ((virtual.nodes, virtual.boxes), (actual_nodes, actual_boxes)):
            render_ids = torch.empty(8, dtype=torch.int32, device=device)
            parent_ids = torch.empty_like(render_ids)
            node_ids = torch.empty_like(render_ids)
            count = extension.expand_to_size(
                nodes, boxes, size, center, zero_viewdir,
                render_ids, parent_ids, node_ids,
            )
            interpolation = torch.empty(8, dtype=torch.float32, device=device)
            siblings = torch.empty(8, dtype=torch.int32, device=device)
            extension.get_interpolation_weights(
                node_ids[:count], size, nodes, boxes, center.cpu(), zero_viewdir,
                interpolation, siblings,
            )
            buffers.append((
                count, render_ids[:count], parent_ids[:count], node_ids[:count],
                interpolation[:count], siblings[:count],
            ))
        for virtual_value, native_value in zip(*buffers):
            same = (
                virtual_value == native_value
                if isinstance(virtual_value, int)
                else torch.equal(virtual_value, native_value)
            )
            if not same:
                raise AssertionError(
                    "virtual merger changed native cut/interpolation after child promotion"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json_output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.json_output is not None:
        args.json_output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
