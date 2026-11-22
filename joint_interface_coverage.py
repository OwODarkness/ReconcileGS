"""Geometric coverage of frozen neighbor support in each owner's training views."""

from collections import defaultdict
import math
from pathlib import Path

import numpy as np
import torch

from joint_training import checkpoint_centers
from scene.dataset_readers import readColmapSceneCameras


MAX_PROJECTED_CENTERS = 4096
CAMERA_BATCH_SIZE = 128
MIN_RASTER_DEPTH = 0.2  # Match the detailed rasterizer's in_frustum test.


def _camera_tensors(infos, device):
    rotations = torch.as_tensor(np.stack([info.R for info in infos]), dtype=torch.float32, device=device)
    translations = torch.as_tensor(np.stack([info.T for info in infos]), dtype=torch.float32, device=device)
    intrinsics = torch.tensor([(info.FovX, info.FovY, info.primx, info.primy) for info in infos],
                              dtype=torch.float32, device=device)
    return rotations, translations, torch.tan(intrinsics[:, :2] / 2), 2 * intrinsics[:, 2:] - 1


def _visible_center_counts(points, cameras):
    rotations, translations, half_fov, principal_offset = cameras
    counts = []
    for begin in range(0, len(rotations), CAMERA_BATCH_SIZE):
        batch = slice(begin, begin + CAMERA_BATCH_SIZE)
        view = points @ rotations[batch] + translations[batch, None, :]
        z = view[..., 2:3]
        xy = view[..., :2] / (z.clamp_min(MIN_RASTER_DEPTH) * half_fov[batch, None]) + principal_offset[batch, None]
        counts.append(((z[..., 0] > MIN_RASTER_DEPTH) & (xy.abs() <= 1).all(dim=-1)).sum(dim=1))
    return torch.cat(counts)


@torch.no_grad()
def plan_interface_coverage(interfaces, leaves, chunks_dir, images_dir, *, min_views, min_centers, device="cuda"):
    by_neighbor = defaultdict(list)
    for item in interfaces:
        by_neighbor[item.neighbor].append(item)
    cameras = {}
    for owner in sorted({item.primary for item in interfaces}):
        train, _, _ = readColmapSceneCameras(str(chunks_dir / owner), str(images_dir), "", "", True, False)
        available = [info for info in train if Path(info.image_path).is_file()]
        if available:
            cameras[owner] = ([info.image_name for info in available], _camera_tensors(available, device))

    rows = {}
    for neighbor, directions in sorted(by_neighbor.items()):
        xyz = torch.as_tensor(checkpoint_centers(leaves[neighbor]), device=device, dtype=torch.float32)
        for item in directions:
            bounds = torch.as_tensor([item.region.minimum, item.region.maximum], device=device, dtype=xyz.dtype)
            points = xyz[((xyz >= bounds[0]) & (xyz <= bounds[1])).all(1)]
            snapshot_count = len(points)
            points = points[::max(1, math.ceil(snapshot_count / MAX_PROJECTED_CENTERS))]
            names, owner_cameras = cameras.get(item.primary, ([], None))
            covered = []
            if len(points) >= min_centers and names:
                flags = (_visible_center_counts(points, owner_cameras) >= min_centers).tolist()
                covered = [name for name, visible in zip(names, flags) if visible]
            rows[item.interface_id] = {
                "owner": item.primary, "neighbor": neighbor, "eligible": len(covered) >= min_views,
                "snapshot_centers": snapshot_count, "sampled_centers": len(points),
                "training_views": len(names), "covered_views": len(covered),
                "camera_names": covered,
            }
    return rows
