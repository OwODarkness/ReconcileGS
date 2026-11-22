"""CUDA geometry and layout helpers for hierarchy post-training."""

import math

import torch
import torch.nn.functional as F

from utils.general_utils import build_rotation


def size_limit_for_tau(camera, tau: float) -> float:
    """Match render_hierarchy.py's native size-cut tau conversion."""
    tanfovx = math.tan(camera.FoVx * 0.5)
    return (2.0 * (float(tau) + 0.5) * tanfovx /
            (0.5 * float(camera.image_width)))

def reorder_hierarchy(nodes, boxes, source_ids):
    """Group children by parent and return the matching payload permutation."""
    device = nodes.device
    node_count = nodes.shape[0]
    parents = nodes[:, 1].to(torch.long)
    roots = torch.where(parents < 0)[0]
    if roots.numel() != 1:
        raise ValueError(f"hierarchy must have one root, found {roots.numel()}")

    child_rows = torch.where(parents >= 0)[0]
    child_rows = child_rows[torch.argsort(parents[child_rows], stable=True)]
    child_counts = torch.bincount(parents[child_rows], minlength=node_count)
    child_starts = child_counts.cumsum(0) - child_counts

    order_parts = [roots]
    frontier = roots
    for _ in range(node_count):
        frontier_counts = child_counts[frontier]
        frontier_total = int(frontier_counts.sum().item())
        if frontier_total == 0:
            break
        segment_starts = frontier_counts.cumsum(0) - frontier_counts
        repeated_parents = torch.repeat_interleave(frontier, frontier_counts, output_size=frontier_total)
        offsets = torch.arange(frontier_total, device=device) - torch.repeat_interleave(
            segment_starts, frontier_counts, output_size=frontier_total,
        )
        frontier = child_rows[child_starts[repeated_parents] + offsets]
        order_parts.append(frontier)

    order = torch.cat(order_parts)
    if order.numel() != node_count or torch.unique(order).numel() != node_count:
        raise ValueError(
            f"hierarchy parent graph is not a tree: visited {order.numel()} "
            f"of {node_count} nodes"
        )

    new_index = torch.empty(node_count, dtype=torch.long, device=device)
    new_index[order] = torch.arange(node_count, device=device)
    reordered_nodes = nodes[order].clone()
    reordered_parents = reordered_nodes[:, 1].to(torch.long)
    has_parent = reordered_parents >= 0
    reordered_nodes[has_parent, 1] = new_index[reordered_parents[has_parent]]
    reordered_child_ids = new_index[child_rows]
    reordered_parent_ids = new_index[parents[child_rows]]
    reordered_child_counts = torch.bincount(
        reordered_parent_ids, minlength=node_count,
    )
    reordered_child_starts = torch.full(
        (node_count,), node_count, dtype=torch.long, device=device,
    )
    if reordered_child_ids.numel():
        reordered_child_starts.scatter_reduce_(
            0, reordered_parent_ids, reordered_child_ids,
            reduce="amin", include_self=True,
        )
    has_children = reordered_child_counts > 0
    reordered_nodes[:, 5] = torch.where(has_children, reordered_child_starts, -1)
    reordered_nodes[:, 6] = reordered_child_counts

    counts = nodes[order, 3] + nodes[order, 4]
    starts = counts.cumsum(0) - counts
    reordered_nodes[:, 2] = starts
    total = source_ids.numel()
    old_starts = torch.repeat_interleave(nodes[order, 2], counts, output_size=total)
    new_starts = torch.repeat_interleave(starts, counts, output_size=total)
    payload_order = old_starts + torch.arange(total, device=device) - new_starts
    return reordered_nodes.to(torch.int32), boxes[order], source_ids[payload_order], payload_order, order


class FixedHierarchy:
    def __init__(self, nodes, boxes, payload_count):
        rows = torch.arange(payload_count, device=nodes.device)
        self.nodes, _, self.source_ids, _, self.node_order = reorder_hierarchy(nodes.long(), boxes, rows)
        counts = self.nodes[:, 3].long() + self.nodes[:, 4]
        self.payload_owner = torch.repeat_interleave(
            torch.arange(nodes.shape[0], device=nodes.device), counts, output_size=payload_count,
        )
        self.level_edges = []
        for depth in range(int(self.nodes[:, 0].max().item()) + 1):
            children = torch.where((self.nodes[:, 0] == depth) & (self.nodes[:, 1] >= 0))[0]
            self.level_edges.append((children, self.nodes[children, 1].long()))

    @torch.no_grad()
    def refit_boxes(self, source_boxes, gaussians, *, source_order=False):
        ids = self.source_ids
        xyz = gaussians._xyz[ids]
        scales = gaussians._scaling[ids].exp()
        rotations = build_rotation(F.normalize(gaussians._rotation[ids], dim=-1))
        extent = 3.0 * torch.sqrt((rotations.square() * scales.square().unsqueeze(1)).sum(-1))
        boxes = source_boxes[self.node_order]
        lower = torch.full_like(boxes[:, 0, :3], float("inf"))
        upper = torch.full_like(lower, -float("inf"))
        owner = self.payload_owner[:, None].expand(-1, 3)
        lower.scatter_reduce_(0, owner, xyz - extent, reduce="amin", include_self=True)
        upper.scatter_reduce_(0, owner, xyz + extent, reduce="amax", include_self=True)
        for children, parents in self.level_edges:
            edges = parents[:, None].expand(-1, 3)
            lower.scatter_reduce_(0, edges, lower[children], reduce="amin", include_self=True)
            upper.scatter_reduce_(0, edges, upper[children], reduce="amax", include_self=True)
        valid = torch.isfinite(lower).all(dim=1) & torch.isfinite(upper).all(dim=1)
        lower = torch.where(valid[:, None], lower, boxes[:, 0, :3])
        upper = torch.where(valid[:, None], upper, boxes[:, 1, :3])
        boxes[:, 0, :3], boxes[:, 1, :3] = lower, upper
        boxes[:, :, 3] = (upper - lower).amax(dim=1)[:, None]
        if source_order:
            source_boxes = torch.empty_like(boxes)
            source_boxes[self.node_order] = boxes
            return source_boxes
        return boxes
