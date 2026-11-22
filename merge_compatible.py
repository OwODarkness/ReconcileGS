"""Virtual merger topology with trainable owner rows and frozen context rows."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from hierarchy_geometry import reorder_hierarchy, size_limit_for_tau


@dataclass(frozen=True)
class VirtualMerge:
    nodes: torch.Tensor
    boxes: torch.Tensor
    source_ids: torch.Tensor
    owner_weights: torch.Tensor
    root_source_ids: torch.Tensor
    cut_order: torch.Tensor | None = None


class VirtualGaussianView:
    """Renderer view that gathers virtual payload rows from trainable source rows."""

    def __init__(self, source, virtual: VirtualMerge, chunk_centers, chunk_id: int,
                 *, override_root: bool = True, opacity_weights: torch.Tensor | None = None,
                 selected_virtual_ids: torch.Tensor | None = None):
        self._source = source
        ids = virtual.source_ids.to(device=source._xyz.device, dtype=torch.long)
        if selected_virtual_ids is not None:
            ids = ids.index_select(0, selected_virtual_ids)
        center = torch.as_tensor(
            chunk_centers, device=ids.device, dtype=source._xyz.dtype,
        )[int(chunk_id)]
        root_ids = virtual.root_source_ids.to(device=ids.device, dtype=torch.long)
        root_rows = torch.isin(ids, root_ids) if root_ids.numel() else torch.zeros_like(ids, dtype=torch.bool)
        self._xyz = source._xyz.index_select(0, ids)
        if override_root:
            self._xyz = torch.where(root_rows[:, None], center[None, :], self._xyz)
        self._features_dc = source._features_dc.index_select(0, ids)
        self._features_rest = source._features_rest.index_select(0, ids)
        self._opacity = source._opacity.index_select(0, ids)
        self._scaling = source._scaling.index_select(0, ids)
        self._rotation = source._rotation.index_select(0, ids)
        self.nodes = virtual.nodes
        self.boxes = virtual.boxes
        self.payload_owner_weights = (
            virtual.owner_weights if opacity_weights is None else opacity_weights
        ).reshape(-1, 1)
        if selected_virtual_ids is not None:
            self.payload_owner_weights = self.payload_owner_weights.index_select(0, selected_virtual_ids)
        self.skybox_points = int(getattr(source, "skybox_points", 0))
        if self.skybox_points:
            start = source._xyz.shape[0] - self.skybox_points
            sky_ids = torch.arange(start, source._xyz.shape[0], device=ids.device)
            self._xyz = torch.cat((self._xyz, source._xyz.index_select(0, sky_ids)), dim=0)
            self._features_dc = torch.cat((self._features_dc, source._features_dc.index_select(0, sky_ids)), dim=0)
            self._features_rest = torch.cat((self._features_rest, source._features_rest.index_select(0, sky_ids)), dim=0)
            self._opacity = torch.cat((self._opacity, source._opacity.index_select(0, sky_ids)), dim=0)
            self._scaling = torch.cat((self._scaling, source._scaling.index_select(0, sky_ids)), dim=0)
            self._rotation = torch.cat((self._rotation, source._rotation.index_select(0, sky_ids)), dim=0)
            self.payload_owner_weights = torch.cat((
                self.payload_owner_weights,
                torch.ones((self.skybox_points, 1), device=ids.device,
                           dtype=self.payload_owner_weights.dtype),
            ), dim=0)

    def __getattr__(self, name):
        return getattr(self._source, name)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    def get_covariance(self, scaling_modifier=1.0):
        return self.covariance_activation(
            self.get_scaling, scaling_modifier, self._rotation,
        )


def virtual_gaussian_view(source, virtual: VirtualMerge, chunk_centers,
                          chunk_id: int, *, override_root: bool = True,
                          opacity_weights: torch.Tensor | None = None,
                          selected_virtual_ids: torch.Tensor | None = None) -> VirtualGaussianView:
    return VirtualGaussianView(
        source, virtual, chunk_centers, chunk_id, override_root=override_root,
        opacity_weights=opacity_weights,
        selected_virtual_ids=selected_virtual_ids,
    )


def compact_virtual_view_for_cut(source, virtual, chunk_centers, chunk_id, cut,
                                 *, override_root=True, deduplicate=True):
    """Gather only this cut and its interpolation parents, retaining source gradients."""
    render_ids, parent_ids, node_ids, interp, siblings, size = cut
    count = render_ids.numel()
    selected = torch.cat((render_ids.long(), parent_ids[:count].long()))
    if deduplicate:
        selected, inverse = torch.unique(selected, sorted=True, return_inverse=True)
        local_render, local_parent = inverse[:count].int(), inverse[count:].int()
    else:
        local_render = torch.arange(count, dtype=torch.int32, device=render_ids.device)
        local_parent = local_render + count
    view = virtual_gaussian_view(
        source, virtual, chunk_centers, chunk_id, override_root=override_root,
        selected_virtual_ids=selected,
    )
    return view, (local_render, local_parent, node_ids, interp, siblings, size)


class VirtualMergeCache:
    """Reuse discrete merger maps only while the exact live payload mask agrees."""

    def __init__(self):
        self.key = None
        self.layout = None
        self.alive_payload = None
        self.result = None
        self.source_node_ids = None
        self.weight_ids = None
        self.rebuilds = 0


class EffectiveHierarchyCache:
    """Stable slots for size/interpolation queries, never for serialization.

    Child ranges are omitted; select_virtual uses effective parents and sibling counts.
    """

    def __init__(self):
        self.key = None
        self.rebuilds = 0
        self.topology_updates = 0
        self.payload_updates = 0
        self.hits = 0

    @torch.no_grad()
    def build(self, nodes, boxes, positions, centers, chunk_id, falloff=.05, payload_keep_mask=None,
              precomputed_owner_weights=None):
        from joint_training import merger_taper_weights
        from gaussian_hierarchy._C import build_subtree_owners

        key = (nodes.data_ptr(), nodes._version, tuple(nodes.shape))
        if key != self.key:
            source = nodes.long()
            counts = source[:, 3] + source[:, 4]
            total = int(counts.sum().item())
            owner = torch.repeat_interleave(torch.arange(nodes.shape[0], device=nodes.device),
                                            counts, output_size=total)
            prefix = counts.cumsum(0) - counts
            local = torch.arange(total, device=nodes.device) - prefix[owner]
            deployed = torch.where(source[owner, 0] == 0, source[owner, 3], source[owner, 4])
            selected = local < deployed
            self.source_ids = (source[owner, 2] + local)[selected]
            self.owner = owner[selected]
            self.parents = source[:, 1]
            self.roots = torch.where(self.parents < 0)[0]
            if self.roots.numel() != 1:
                raise ValueError("effective hierarchy requires one root")
            if self.roots[0].item() != 0:
                raise ValueError("effective hierarchy requires the native root at node zero")
            invalid_children = ((source[:, 6] > 0) & ((source[:, 5] < 0)
                                | (source[:, 5] + source[:, 6] > nodes.shape[0])))
            if bool(invalid_children.any().item()):
                raise ValueError("effective input must have valid native child ranges")
            self.level_ids = tuple(torch.where(source[:, 0] == depth)[0]
                                   for depth in range(int(source[:, 0].max().item()), -1, -1))
            sizes = torch.ones(nodes.shape[0], device=nodes.device, dtype=torch.long)
            for ids in reversed(self.level_ids):
                valid = self.parents[ids] >= 0
                sizes.index_add_(0, self.parents[ids][valid], sizes[ids][valid])
            size_prefix = sizes.cumsum(0) - sizes
            self.dfs_rank = torch.zeros_like(sizes)
            for ids in self.level_ids:
                children = ids[self.parents[ids] >= 0]
                parent = self.parents[children]
                starts = source[parent, 5]
                self.dfs_rank[children] = (self.dfs_rank[parent] + 1 + size_prefix[children]
                                           - size_prefix[starts])
            self.nodes = nodes.clone()
            self.nodes[:, 5] = -1
            self.alive_payload = None
            self.alive_nodes = None
            self.key = key
            self.rebuilds += 1
        xyz = positions.index_select(0, self.source_ids)
        xyz = torch.where((self.source_ids == 0)[:, None], centers[chunk_id][None, :], xyz)
        weights = (merger_taper_weights(xyz, chunk_id, centers, falloff=falloff).flatten()
                   if precomputed_owner_weights is None else
                   precomputed_owner_weights.reshape(-1).index_select(0, self.source_ids))
        if payload_keep_mask is not None:
            keep = payload_keep_mask.to(device=nodes.device, dtype=weights.dtype).reshape(-1)
            if keep.numel() != positions.shape[0]:
                raise ValueError("payload_keep_mask must have one row per source Gaussian")
            weights = weights * keep[self.source_ids]
        alive_payload = weights > 0
        payload_changed = self.alive_payload is None or not torch.equal(alive_payload, self.alive_payload)
        if payload_changed:
            counts = torch.zeros(nodes.shape[0], dtype=torch.long, device=nodes.device)
            counts.index_add_(0, self.owner, alive_payload.long())
            alive = counts > 0
            if not bool(alive[self.roots[0]].item()):
                raise ValueError("baseline merger requires a surviving root payload")
            if self.alive_nodes is None or not torch.equal(alive, self.alive_nodes):
                owners = build_subtree_owners(nodes.contiguous(), torch.where(alive)[0].int().contiguous())
                parent = torch.where(self.parents >= 0, owners[self.parents.clamp_min(0)], -1)
                self.nodes[:, 1] = parent.int()
                child_ids = torch.where(alive & (parent >= 0))[0]
                self.nodes[:, 6] = torch.bincount(parent[child_ids], minlength=nodes.shape[0]).int()
                levels = torch.zeros(nodes.shape[0], dtype=torch.long, device=nodes.device)
                for ids in self.level_ids:
                    ancestor = torch.where(self.parents[ids] >= 0,
                                           levels[self.parents[ids].clamp_min(0)], 0)
                    levels[ids] = ancestor + alive[ids].long()
                self.cut_order = levels * nodes.shape[0] + self.dfs_rank
                self.alive_nodes = alive
                self.topology_updates += 1
            self.nodes[:, 2] = (counts.cumsum(0) - counts).int()
            self.nodes[:, 3] = torch.where(nodes[:, 0] == 0, counts, 0).int()
            self.nodes[:, 4] = torch.where(nodes[:, 0] > 0, counts, 0).int()
            self.emitted_ids = self.source_ids[alive_payload]
            self.alive_payload = alive_payload
            self.payload_updates += 1
        else:
            self.hits += 1
        return VirtualMerge(self.nodes, boxes, self.emitted_ids, weights[alive_payload],
                            self.source_ids[self.source_ids == 0], self.cut_order)


@torch.no_grad()
def build_virtual_merge(nodes: torch.Tensor, boxes: torch.Tensor,
                        positions: torch.Tensor, chunk_centers: torch.Tensor,
                        chunk_id: int, *, falloff: float = 0.05,
                        payload_keep_mask: torch.Tensor | None = None,
                        cache: VirtualMergeCache | None = None,
                        precomputed_owner_weights: torch.Tensor | None = None) -> VirtualMerge:
    """Map retained merger payloads to their source Gaussian rows."""
    if nodes.device.type != "cuda":
        raise ValueError("virtual merger topology must be built on CUDA")
    if nodes.ndim != 2 or nodes.shape[1] != 7:
        raise ValueError("nodes must have native shape [N, 7]")
    if boxes.shape != (nodes.shape[0], 2, 4):
        raise ValueError("boxes must have native shape [N, 2, 4]")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape [G, 3]")
    if not 0.0 < falloff < 1.0:
        raise ValueError("falloff must be inside (0, 1)")
    if precomputed_owner_weights is not None:
        if precomputed_owner_weights.numel() != positions.shape[0] or precomputed_owner_weights.device != positions.device:
            raise ValueError("precomputed ownership must match the current payload on its device")

    if isinstance(cache, EffectiveHierarchyCache):
        return cache.build(nodes, boxes, positions, chunk_centers, chunk_id, falloff,
                           payload_keep_mask, precomputed_owner_weights)

    from joint_training import merger_taper_weights

    device = nodes.device
    key = (nodes.data_ptr(), nodes._version, tuple(nodes.shape))
    if cache is None or cache.key != key:
        source_nodes = nodes.to(torch.long)
        counts = source_nodes[:, 3] + source_nodes[:, 4]
        payload_total = int(counts.sum().item())
        owner = torch.repeat_interleave(
            torch.arange(nodes.shape[0], device=device), counts, output_size=payload_total,
        )
        prefix = counts.cumsum(0) - counts
        local = torch.arange(payload_total, device=device) - prefix[owner]
        # The unchanged explicit loader reads start+n for either native payload kind.
        deploy_count = torch.where(source_nodes[owner, 0] == 0,
                                   source_nodes[owner, 3], source_nodes[owner, 4])
        selected = local < deploy_count
        source_ids = (source_nodes[owner, 2] + local)[selected]
        owner = owner[selected]
        root_source_ids = source_ids[source_ids == 0]
        max_depth = int(source_nodes[:, 0].max().item())
        if cache is not None:
            cache.key = key
            cache.layout = (source_nodes, owner, source_ids, root_source_ids, max_depth)
            cache.result = None
    else:
        source_nodes, owner, source_ids, root_source_ids, max_depth = cache.layout

    weighted_positions = positions.index_select(0, source_ids)
    weighted_positions = torch.where(
        (source_ids == 0)[:, None], chunk_centers[chunk_id][None, :], weighted_positions,
    )
    weights = (merger_taper_weights(
        weighted_positions, chunk_id, chunk_centers, falloff=falloff, straight_through=False,
    ).reshape(-1) if precomputed_owner_weights is None else
        precomputed_owner_weights.reshape(-1).index_select(0, source_ids))
    if payload_keep_mask is not None:
        keep_mask = payload_keep_mask.to(device=device, dtype=torch.bool).reshape(-1)
        if keep_mask.numel() != positions.shape[0]:
            raise ValueError("payload_keep_mask must have one row per source Gaussian")
        weights = weights * keep_mask.index_select(0, source_ids).to(weights.dtype)
    alive_payload = weights > 0
    if (cache is not None and cache.result is not None
            and torch.equal(alive_payload, cache.alive_payload)):
        previous = cache.result
        return VirtualMerge(
            previous.nodes, boxes.index_select(0, cache.source_node_ids),
            previous.source_ids, weights.index_select(0, cache.weight_ids), root_source_ids,
        )

    own_count = torch.zeros(nodes.shape[0], dtype=torch.long, device=device)
    own_count.index_add_(0, owner, alive_payload.to(torch.long))
    alive = own_count > 0
    # Promote surviving descendants to the nearest retained ancestor.
    roots = torch.where(source_nodes[:, 1] < 0)[0]
    if roots.numel() != 1:
        raise ValueError(f"native hierarchy must have one root, got {roots.numel()}")
    if not bool(alive[roots[0]].item()):
        raise ValueError(
            "the baseline merger requires a surviving root payload for this chunk"
        )

    kept = torch.where(alive)[0]
    old_to_new = torch.full((nodes.shape[0],), -1, dtype=torch.long, device=device)
    old_to_new[kept] = torch.arange(kept.numel(), device=device)
    remapped_parent = torch.full((kept.numel(),), -1, dtype=torch.long, device=device)
    old_parent = source_nodes[kept, 1]
    current_parent = old_parent.clone()
    for _ in range(max_depth + 1):
        has_parent = current_parent >= 0
        parent_alive = torch.zeros_like(has_parent)
        parent_alive[has_parent] = alive[current_parent[has_parent]]
        skip = has_parent & ~parent_alive
        current_parent[skip] = source_nodes[current_parent[skip], 1]
    has_parent = current_parent >= 0
    remapped_parent[has_parent] = old_to_new[current_parent[has_parent]]

    packed_nodes = source_nodes[kept].clone()
    packed_nodes[:, 1] = remapped_parent
    kept_owner = old_to_new[owner[alive_payload]]
    kept_sources = source_ids[alive_payload]
    kept_weights = weights[alive_payload]
    packed_count = torch.bincount(kept_owner, minlength=kept.numel())

    # Preserve serialized depth when promoting children so native LOD cuts agree.
    native_depths = packed_nodes[:, 0].clone()
    packed_nodes[:, 3] = torch.where(native_depths == 0, packed_count, 0)
    packed_nodes[:, 4] = torch.where(native_depths > 0, packed_count, 0)
    payload_counts = packed_nodes[:, 3] + packed_nodes[:, 4]
    packed_nodes[:, 2] = payload_counts.cumsum(0) - payload_counts

    row_order = torch.argsort(kept_owner, stable=True)
    kept_sources = kept_sources[row_order]
    kept_weights = kept_weights[row_order]
    packed_nodes, packed_boxes, reordered_sources, forward_order, node_order = reorder_hierarchy(
        packed_nodes, boxes[kept], kept_sources,
    )
    reordered_weights = kept_weights[forward_order]
    result = VirtualMerge(
        packed_nodes.to(torch.int32), packed_boxes, reordered_sources.to(torch.long),
        reordered_weights, root_source_ids,
    )
    if cache is not None:
        cache.result = result
        cache.alive_payload = alive_payload.clone()
        cache.source_node_ids = kept[node_order]
        cache.weight_ids = torch.where(alive_payload)[0][row_order][forward_order]
        cache.rebuilds += 1
    return result


class NativeCutWorkspace:
    """Reusable native cut buffers, optionally under the merger's global root."""

    def __init__(self, chunk_count=0, other_root_boxes=()):
        from gaussian_hierarchy import _C

        self.extension = _C
        self.selector = _C.SizeSelectionWorkspace(0) if hasattr(_C, "SizeSelectionWorkspace") else None
        self.chunk_count = int(chunk_count)
        self.other_root_boxes = tuple(other_root_boxes)
        self.key = None
        self.capacity = 0
        self.zero_viewdir = torch.zeros(3, dtype=torch.float32)

    @torch.no_grad()
    def select_virtual(self, virtual, camera, tau, capacity, global_root_box=None):
        cut = self.select(virtual.nodes, virtual.boxes, camera, tau, capacity, global_root_box)
        if virtual.cut_order is None or cut[0].numel() == 0:
            return cut
        ids, parents, node_ids, interpolation, siblings, size = cut
        source_nodes = node_ids.long() - (1 if self.chunk_count else 0)
        order = torch.argsort(virtual.cut_order[source_nodes], stable=True)
        count = ids.numel()
        return (ids[order], parents[order], node_ids[order],
                interpolation[:count][order], siblings[:count][order], size)

    @torch.no_grad()
    def select(self, nodes, boxes, camera, tau, capacity, global_root_box=None):

        key = (nodes.data_ptr(), nodes._version, tuple(nodes.shape))
        if self.chunk_count and key != self.key:
            layout_changed = self.key is None or key[0] != self.key[0] or key[2] != self.key[2]
            if layout_changed:
                self.cut_nodes = nodes.new_zeros((nodes.shape[0] + 1, 7))
                self.cut_boxes = boxes.new_empty((boxes.shape[0] + 1, 2, 4))
            self.cut_nodes[1:].copy_(nodes)
            self.cut_nodes[1:, 1] = nodes[:, 1] + 1
            self.cut_nodes[1:, 5] = torch.where(nodes[:, 5] >= 0, nodes[:, 5] + 1, -1)
            self.cut_nodes[0] = nodes.new_tensor([
                int(nodes[:, 0].max().item()) + 1, -1, 0, 0, 0, 1, 1,
            ])
            self.key = key
        if self.chunk_count:
            self.cut_boxes[1:] = boxes
            if global_root_box is not None:
                self.cut_boxes[0] = global_root_box
            else:
                roots = torch.stack((boxes[0], *self.other_root_boxes))
                self.cut_boxes[0, 0, :3] = roots[:, 0, :3].amin(dim=0)
                self.cut_boxes[0, 1, :3] = roots[:, 1, :3].amax(dim=0)
                self.cut_boxes[0, :, 3] = 1e9
            nodes, boxes = self.cut_nodes, self.cut_boxes
        if capacity > self.capacity:
            self.capacity = max(1, capacity)
            self.render_ids = torch.empty(self.capacity, dtype=torch.int32, device=nodes.device)
            self.parent_ids = torch.empty_like(self.render_ids)
            self.node_ids = torch.empty_like(self.render_ids)
            self.interp = torch.empty(self.capacity, dtype=torch.float32, device=nodes.device)
            self.siblings = torch.empty_like(self.render_ids)
        size = size_limit_for_tau(camera, tau)
        center = camera.camera_center.to(device=nodes.device).contiguous()
        expand = self.selector.expand_to_size if self.selector is not None else self.extension.expand_to_size
        count = int(expand(nodes, boxes, size, center, self.zero_viewdir,
                           self.render_ids, self.parent_ids, self.node_ids))
        if count < 0 or count > capacity:
            raise RuntimeError(f"native cut count {count} exceeds capacity {capacity}")
        if count:
            cpu_center = getattr(camera, "cpu_center", None)
            if cpu_center is None:
                cpu_center = center.detach().cpu()
            self.extension.get_interpolation_weights(
                self.node_ids[:count], size, nodes, boxes, cpu_center,
                self.zero_viewdir, self.interp, self.siblings,
            )
            if self.chunk_count:
                self.siblings[:count] = torch.where(
                    self.cut_nodes[self.node_ids[:count].long(), 1] == 0,
                    self.chunk_count, self.siblings[:count],
                )
        return (self.render_ids[:count], self.parent_ids[:count], self.node_ids[:count],
                self.interp, self.siblings, size)


class FrozenCutContext:
    """Activated, detached cut used as a renderer composite context."""

    def __init__(self, xyz, features, opacity, scaling, rotation):
        self._xyz = xyz.detach()
        self._features = features.detach()
        self._opacity = opacity.detach()
        self._scaling = scaling.detach()
        # render_post preserves the length of the hemisphere-aligned quaternion blend.
        self._rotation = rotation.detach()
        self.active_sh_degree = 3
        self.max_sh_degree = 3
        self.skybox_points = 0
        self.pretrained_exposures = None

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        return self._features

    @property
    def get_opacity(self):
        return self._opacity

    @property
    def get_scaling(self):
        return self._scaling

    @property
    def get_rotation(self):
        return self._rotation

    def get_covariance(self, scaling_modifier=1.0):
        from utils.general_utils import build_scaling_rotation, strip_symmetric

        transform = build_scaling_rotation(
            scaling_modifier * self._scaling, self._rotation,
        )
        return strip_symmetric(transform @ transform.transpose(1, 2))


class FrozenNativeHierarchyContext:
    """A baseline-owned, optionally ROI-limited neighbor hierarchy on CUDA."""

    def __init__(self, hierarchy_path, chunk_id, chunk_centers, roi_box=None,
                 retain_source_payload=False):
        from gaussian_hierarchy import _C

        self.hierarchy_path = str(hierarchy_path)
        self.chunk_index = int(chunk_id)
        self.roi_box = roi_box
        (positions_cpu, features_cpu, alpha_cpu, log_scales_cpu, rotations_cpu,
         nodes_cpu, boxes_cpu) = _C.load_hierarchy(str(hierarchy_path))
        device = torch.device("cuda")
        self.nodes = nodes_cpu.to(device).contiguous()
        self.boxes = boxes_cpu.to(device).contiguous()
        self.chunk_id = int(chunk_id)
        self.chunk_centers = torch.as_tensor(
            chunk_centers, dtype=torch.float32, device=device,
        )
        source_counts = self.nodes[:, 3].long() + self.nodes[:, 4].long()
        source_payload_count = int(source_counts.sum().item())
        payload_keep = torch.ones(source_payload_count, dtype=torch.bool, device=device)
        if roi_box is not None:
            roi_min = torch.as_tensor(roi_box[0], device=device, dtype=self.boxes.dtype)
            roi_max = torch.as_tensor(roi_box[1], device=device, dtype=self.boxes.dtype)
            intersects = torch.all(self.boxes[:, 0, :3] <= roi_max, dim=1) & torch.all(
                self.boxes[:, 1, :3] >= roi_min, dim=1,
            )
            owner = torch.repeat_interleave(
                torch.arange(self.nodes.shape[0], device=device), source_counts,
                output_size=source_payload_count,
            )
            payload_keep = intersects.index_select(0, owner)
            if payload_keep.numel():
                payload_keep[0] = True
        source_owner = torch.repeat_interleave(
            torch.arange(self.nodes.shape[0], device=device), source_counts,
            output_size=source_payload_count,
        )
        source_prefix = source_counts.cumsum(0) - source_counts
        source_local = torch.arange(source_payload_count, device=device) - source_prefix[source_owner]
        deploy_count = torch.where(
            self.nodes[source_owner, 0] == 0,
            self.nodes[source_owner, 3], self.nodes[source_owner, 4],
        )
        payload_keep = payload_keep & (source_local < deploy_count)
        source_slots = torch.where(payload_keep)[0]
        if source_slots.numel():
            selected_order = torch.argsort(
                source_owner[source_slots] * (source_payload_count + 1) + source_local[source_slots],
                stable=True,
            )
            source_slots = source_slots.index_select(0, selected_order)
        compact_owner = source_owner.index_select(0, source_slots)
        source_ids = (self.nodes[compact_owner, 2].long()
                      + source_local.index_select(0, source_slots))
        compact_counts = torch.bincount(compact_owner, minlength=self.nodes.shape[0])
        compact_starts = compact_counts.cumsum(0) - compact_counts
        compact_nodes = self.nodes.clone()
        compact_nodes[:, 2] = compact_starts.to(torch.int32)
        compact_nodes[:, 3] = torch.where(
            compact_nodes[:, 0] == 0, compact_counts, torch.zeros_like(compact_counts),
        ).to(torch.int32)
        compact_nodes[:, 4] = torch.where(
            compact_nodes[:, 0] > 0, compact_counts, torch.zeros_like(compact_counts),
        ).to(torch.int32)
        self.nodes = compact_nodes.contiguous()
        self.source_payload_ids = source_ids.detach()
        source_ids_cpu = source_ids.cpu()
        self.positions = positions_cpu.index_select(0, source_ids_cpu).to(device).detach()
        self.features = features_cpu.index_select(0, source_ids_cpu).to(device).detach()
        self.alpha = alpha_cpu.index_select(0, source_ids_cpu).to(device).detach()
        self.log_scales = log_scales_cpu.index_select(0, source_ids_cpu).to(device).detach()
        self.rotations = rotations_cpu.index_select(0, source_ids_cpu).to(device).detach()
        self.source_gaussian_count = int(self.positions.shape[0])
        if retain_source_payload:
            self.source_payload_cpu = {
                name: value.index_select(0, source_ids_cpu)
                for name, value in (
                    ("positions", positions_cpu), ("features", features_cpu),
                    ("alpha", alpha_cpu), ("log_scales", log_scales_cpu),
                    ("rotations", rotations_cpu),
                )
            }
        self.virtual = build_virtual_merge(
            self.nodes, self.boxes, self.positions, self.chunk_centers,
            self.chunk_id,
        )
        self.cut_workspace = NativeCutWorkspace(chunk_count=len(self.chunk_centers))
        self._prepare_payload()
        for tensor in (self.positions, self.features, self.alpha,
                       self.log_scales, self.rotations):
            tensor.requires_grad_(False)
        # Frozen rendering needs only the prepared deployment payload.
        del self.positions, self.features, self.alpha, self.log_scales, self.rotations
        del self.nodes, self.boxes

    @torch.no_grad()
    def _prepare_payload(self):
        source_ids = self.virtual.source_ids
        xyz = self.positions.index_select(0, source_ids)
        root_ids = self.virtual.root_source_ids
        if root_ids.numel():
            rows = torch.isin(source_ids, root_ids)
            center = self.chunk_centers[self.chunk_id]
            xyz = torch.where(rows[:, None], center[None, :], xyz)
        self.render_xyz = xyz
        self.render_features = self.features.index_select(0, source_ids)
        self.render_alpha = self.alpha.index_select(0, source_ids) * self.virtual.owner_weights[:, None]
        self.render_scales = self.log_scales.index_select(0, source_ids).exp()
        self.render_rotations = torch.nn.functional.normalize(
            self.rotations.index_select(0, source_ids), dim=-1,
        )

    @torch.no_grad()
    def cut(self, camera, tau: float, global_root_box=None):
        render_ids, parent_ids, _, interp, _, _ = self.cut_workspace.select(
            self.virtual.nodes, self.virtual.boxes, camera, tau,
            max(1, self.virtual.source_ids.numel()),
            global_root_box=global_root_box,
        )
        count = render_ids.numel()
        render_ids, parent_ids = render_ids.long(), parent_ids.long()
        t = interp[:count, None]
        inverse = 1.0 - t
        xyz, alpha, scales, rotations = (
            self.render_xyz, self.render_alpha, self.render_scales, self.render_rotations,
        )
        q = rotations.index_select(0, render_ids)
        p = rotations.index_select(0, parent_ids)
        p = torch.where((q * p).sum(dim=-1, keepdim=True) < 0, -p, p)
        rotations = t * q + inverse * p
        return FrozenCutContext(
            t * xyz.index_select(0, render_ids) + inverse * xyz.index_select(0, parent_ids),
            t.unsqueeze(-1) * self.render_features.index_select(0, render_ids)
            + inverse.unsqueeze(-1) * self.render_features.index_select(0, parent_ids),
            t * alpha.index_select(0, render_ids) + inverse * alpha.index_select(0, parent_ids),
            t * scales.index_select(0, render_ids) + inverse * scales.index_select(0, parent_ids),
            rotations,
        )
