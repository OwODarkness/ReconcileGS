"""Utilities for opt-in snapshot-coupled boundary refinement.

The neighbor is intentionally not represented by :class:`GaussianModel`.
Snapshots are queried and serialized on the CPU, then copied to CUDA as plain
read-only tensors for a second render.  Consequently they cannot enter the
owner optimizer, densification, pruning, or checkpoint state.
"""

from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData

from utils.general_utils import build_scaling_rotation, strip_symmetric


MANIFEST_FORMAT = "snapshot_coupled_joint_training_v2"
REFINEMENT_COMPLETION_FORMAT = "snapshot_coupled_joint_refinement_v1"


_PLY_SCALAR_DTYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


@dataclass(frozen=True)
class AxisAlignedBox:
    minimum: tuple
    maximum: tuple


@dataclass(frozen=True)
class DirectedInterface:
    primary: str
    neighbor: str
    interface_id: str
    region: AxisAlignedBox
    axis: int
    width: float
    policy: str = "bounds_slab_v1"


def _box_from_files(chunk_dir):
    chunk_dir = Path(chunk_dir)
    center = np.fromstring((chunk_dir / "center.txt").read_text(), sep=" ", dtype=np.float64)
    extent = np.fromstring((chunk_dir / "extent.txt").read_text(), sep=" ", dtype=np.float64)
    if center.size != 3 or extent.size != 3 or np.any(extent <= 0):
        raise ValueError(f"Invalid center/extent in {chunk_dir}")
    return center - extent / 2.0, center + extent / 2.0


def merger_taper_weights(positions, chunk_id, chunk_centers, falloff=0.05,
                         straight_through=False, return_hard=False):
    """Match hierarchy_explicit_loader.cpp::getWeight for activated opacity."""
    positions = torch.as_tensor(positions)
    if not straight_through:
        positions = positions.detach()
    centers = torch.as_tensor(chunk_centers, device=positions.device, dtype=positions.dtype)
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [N, 3]")
    if centers.ndim != 2 or centers.shape[-1] != 3 or centers.shape[0] < 2:
        weights = positions.new_ones((positions.shape[0], 1))
        return (weights, weights.detach()) if return_hard else weights
    if chunk_id < 0 or chunk_id >= centers.shape[0]:
        raise ValueError("chunk_id is outside chunk_centers")
    current = torch.linalg.vector_norm(positions - centers[chunk_id], dim=1)
    other = torch.linalg.vector_norm(
        positions[:, None, :] - centers[None, :, :], dim=2
    )
    owner_mask = torch.arange(centers.shape[0], device=centers.device) == chunk_id
    other = other.masked_fill(owner_mask[None, :], torch.inf)
    nearest_other = other.min(dim=1).values
    inner = (1.0 - falloff) * nearest_other
    outer = (1.0 + falloff) * nearest_other
    weights = torch.where(
        current <= inner,
        torch.ones_like(current),
        torch.where(
            current > outer,
            torch.zeros_like(current),
            (outer - current) / (2.0 * falloff * nearest_other).clamp_min(1e-12),
        ),
    )
    weights = weights[:, None]
    hard_weights = weights.detach()
    if straight_through:
        # Preserve the exact merger weight in the forward pass while giving
        # zero-owned proxies a smooth location gradient during Post-train.
        transition = (falloff * nearest_other).clamp_min(1e-6)
        surrogate = torch.sigmoid((outer - current) / transition)
        weights = weights + surrogate[:, None] - surrogate[:, None].detach()
        return (weights, hard_weights) if return_hard else weights
    return (hard_weights, hard_weights) if return_hard else hard_weights


def _covariance_aabb_radii(scaling, rotation, support_scale):
    """Finite world-axis bounds k*sqrt(diag(R diag(s^2) R^T))."""
    scaling = np.exp(np.clip(np.asarray(scaling, dtype=np.float64), -20.0, 20.0))
    rotation = np.asarray(rotation, dtype=np.float64)
    norms = np.linalg.norm(rotation, axis=1, keepdims=True)
    if (not np.isfinite(scaling).all() or not np.isfinite(rotation).all() or
            np.any(scaling <= 0) or np.any(norms <= 1e-12)):
        raise ValueError("covariance support query received malformed scale/rotation")
    q = rotation / norms
    w, x, y, z = (q[:, i] for i in range(4))
    r00 = 1.0 - 2.0 * (y*y + z*z)
    r01 = 2.0 * (x*y - w*z)
    r02 = 2.0 * (x*z + w*y)
    r10 = 2.0 * (x*y + w*z)
    r11 = 1.0 - 2.0 * (x*x + z*z)
    r12 = 2.0 * (y*z - w*x)
    r20 = 2.0 * (x*z - w*y)
    r21 = 2.0 * (y*z + w*x)
    r22 = 1.0 - 2.0 * (x*x + y*y)
    matrix = np.stack((r00, r01, r02, r10, r11, r12, r20, r21, r22), axis=1).reshape(-1, 3, 3)
    variance = np.sum(matrix * matrix * (scaling * scaling)[:, None, :], axis=2)
    return float(support_scale) * np.sqrt(np.maximum(variance, 0.0))


def _interface_region(a_min, a_max, b_min, b_max, axis, width):
    region_min = np.maximum(a_min, b_min).astype(np.float64)
    region_max = np.minimum(a_max, b_max).astype(np.float64)
    if a_max[axis] <= b_min[axis]:
        boundary = a_max[axis]
    elif b_max[axis] <= a_min[axis]:
        boundary = a_min[axis]
    else:
        boundary = 0.5 * (max(a_min[axis], b_min[axis]) + min(a_max[axis], b_max[axis]))
    region_min[axis] = boundary - width
    region_max[axis] = boundary + width
    return AxisAlignedBox(tuple(region_min.tolist()), tuple(region_max.tolist()))


def discover_interfaces(chunks_dir, width_fraction=0.10, adjacency_tolerance=1e-3,
                        selected_pairs=None):
    """Discover directed interfaces from existing world-space chunk boxes.

    ``selected_pairs`` contains undirected pairs such as ``{"0_0:0_1"}``.
    A selected pair produces both owner directions.  By default every pair
    touching on exactly one axis and overlapping on the other two is returned.
    """
    chunk_paths = {
        path.name: path for path in sorted(Path(chunks_dir).iterdir())
        if path.is_dir() and (path / "center.txt").exists() and (path / "extent.txt").exists()
    }
    boxes = {name: _box_from_files(path) for name, path in chunk_paths.items()}
    selected = None
    if selected_pairs:
        selected = {frozenset(pair) for pair in selected_pairs}

    interfaces = []
    names = sorted(boxes)
    for index, name_a in enumerate(names):
        a_min, a_max = boxes[name_a]
        for name_b in names[index + 1:]:
            if selected is not None and frozenset((name_a, name_b)) not in selected:
                continue
            b_min, b_max = boxes[name_b]
            overlap_axes = [axis for axis in range(3)
                            if min(a_max[axis], b_max[axis]) - max(a_min[axis], b_min[axis])
                            > adjacency_tolerance]
            touching_axes = [axis for axis in range(3)
                             if max(b_min[axis] - a_max[axis], a_min[axis] - b_max[axis], 0.0)
                             <= adjacency_tolerance]
            candidate_axes = [axis for axis in touching_axes if axis not in overlap_axes]
            if len(candidate_axes) != 1 or len(overlap_axes) != 2:
                continue
            axis = candidate_axes[0]
            slab_width = max(
                1e-6,
                min(a_max[axis] - a_min[axis], b_max[axis] - b_min[axis]) * float(width_fraction),
            )
            region = _interface_region(a_min, a_max, b_min, b_max, axis, slab_width)
            for primary, neighbor in ((name_a, name_b), (name_b, name_a)):
                interfaces.append(DirectedInterface(
                    primary=primary,
                    neighbor=neighbor,
                    interface_id=f"{primary}__{neighbor}",
                    region=region,
                    axis=axis,
                    width=slab_width,
                ))
    return interfaces


def _read_ply_arrays(path):
    vertex = PlyData.read(str(path)).elements[0]
    names = {prop.name for prop in vertex.properties}
    xyz = np.stack([np.asarray(vertex[name], dtype=np.float32) for name in ("x", "y", "z")], axis=1)
    opacity = np.asarray(vertex["opacity"], dtype=np.float32)[:, None]

    features_dc = np.stack([
        np.asarray(vertex[f"f_dc_{i}"], dtype=np.float32) for i in range(3)
    ], axis=1)[:, None, :]
    rest_names = sorted(
        (name for name in names if name.startswith("f_rest_")),
        key=lambda value: int(value.rsplit("_", 1)[1]),
    )
    if len(rest_names) % 3 != 0:
        raise ValueError(f"Expected f_rest properties in groups of three in {path}")
    features_rest = np.stack([
        np.asarray(vertex[name], dtype=np.float32) for name in rest_names
    ], axis=1).reshape(xyz.shape[0], 3, -1).transpose(0, 2, 1)

    scale_names = sorted(
        (name for name in names if name.startswith("scale_")),
        key=lambda value: int(value.rsplit("_", 1)[1]),
    )
    rotation_names = sorted(
        (name for name in names if name.startswith("rot_")),
        key=lambda value: int(value.rsplit("_", 1)[1]),
    )
    scaling = np.stack([np.asarray(vertex[name], dtype=np.float32) for name in scale_names], axis=1)
    rotation = np.stack([np.asarray(vertex[name], dtype=np.float32) for name in rotation_names], axis=1)
    return {
        "xyz": xyz,
        "features_dc": features_dc,
        "features_rest": features_rest,
        "opacity": opacity,
        "scaling": scaling,
        "rotation": rotation,
        "active_sh_degree": int(round(np.sqrt(len(rest_names) // 3 + 1))) - 1,
    }


def _binary_ply_layout(path):
    """Return a memmap layout for the project's binary vertex-only PLYs."""
    with open(path, "rb") as handle:
        header = bytearray()
        while b"end_header" not in header:
            line = handle.readline()
            if not line:
                return None
            header.extend(line)
    lines = header.decode("ascii").splitlines()
    if not lines or lines[0].strip() != "ply":
        return None
    format_line = next((line for line in lines if line.startswith("format ")), "")
    if not format_line.startswith("format binary_little_endian"):
        return None
    vertex_index = next((i for i, line in enumerate(lines)
                         if line.startswith("element vertex ")), None)
    if vertex_index is None:
        return None
    vertex_count = int(lines[vertex_index].split()[2])
    properties = []
    for line in lines[vertex_index + 1:]:
        if line.startswith("element ") or line.startswith("end_header"):
            break
        if not line.startswith("property "):
            continue
        parts = line.split()
        if len(parts) != 3 or parts[1] == "list" or parts[1] not in _PLY_SCALAR_DTYPES:
            return None
        properties.append((parts[2], "<" + _PLY_SCALAR_DTYPES[parts[1]]))
    if not properties or not {"x", "y", "z"}.issubset({name for name, _ in properties}):
        return None
    # The project writes vertices as the first binary element.  Refuse a
    # layout with a preceding element rather than mapping the wrong offset.
    preceding_elements = [line for line in lines[:vertex_index]
                          if line.startswith("element ")]
    if preceding_elements:
        return None
    return str(path), len(header), vertex_count, np.dtype(properties)


def checkpoint_centers(path):
    """Read only owner Gaussian centers for the coverage preflight."""
    path = Path(path)
    info_path = (path if path.is_dir() else path.parent) / "pc_info.txt"
    prefix_count = int(info_path.read_text().splitlines()[1])
    if path.is_dir():
        xyz = torch.load(path / "done_xyz.pt", map_location="cpu").detach().numpy()
    else:
        layout = _binary_ply_layout(path)
        if layout is None:
            vertices = PlyData.read(str(path))["vertex"].data
        else:
            filename, offset, count, dtype = layout
            vertices = np.memmap(filename, mode="r", dtype=dtype, offset=offset, shape=(count,))
        xyz = np.stack([vertices[axis] for axis in ("x", "y", "z")], axis=1)
    if not 0 <= prefix_count <= len(xyz):
        raise ValueError(f"Invalid scaffold prefix in {info_path}")
    return xyz[prefix_count:]


def _query_binary_ply(path, region, support_mode, support_scale):
    layout = _binary_ply_layout(path)
    if layout is None:
        return None
    filename, offset, count, dtype = layout
    vertices = np.memmap(filename, mode="r", dtype=dtype, offset=offset, shape=(count,))
    region_min = np.asarray(region.minimum, dtype=np.float32)
    region_max = np.asarray(region.maximum, dtype=np.float32)
    xyz = [np.asarray(vertices[name], dtype=np.float32) for name in ("x", "y", "z")]
    if support_mode == "center":
        # Keep the coordinate arrays separate; do not materialize an N x 3
        # array for a query that only needs three scalar comparisons.
        selected = ((xyz[0] >= region_min[0]) & (xyz[0] <= region_max[0]) &
                    (xyz[1] >= region_min[1]) & (xyz[1] <= region_max[1]) &
                    (xyz[2] >= region_min[2]) & (xyz[2] <= region_max[2]))
    elif support_mode == "scale_aabb":
        scale = [np.asarray(vertices[f"scale_{i}"], dtype=np.float32)
                 for i in range(3)]
        radius = [np.exp(np.clip(value, -20.0, 20.0)) * float(support_scale)
                  for value in scale]
        selected = ((xyz[0] + radius[0] >= region_min[0]) & (xyz[0] - radius[0] <= region_max[0]) &
                    (xyz[1] + radius[1] >= region_min[1]) & (xyz[1] - radius[1] <= region_max[1]) &
                    (xyz[2] + radius[2] >= region_min[2]) & (xyz[2] - radius[2] <= region_max[2]))
    elif support_mode == "covariance_aabb":
        xyz_arr = np.stack(xyz, axis=1)
        scaling = np.stack([np.asarray(vertices[f"scale_{i}"], dtype=np.float32)
                            for i in range(3)], axis=1)
        rotation = np.stack([np.asarray(vertices[f"rot_{i}"], dtype=np.float32)
                             for i in range(4)], axis=1)
        radius = _covariance_aabb_radii(scaling, rotation, support_scale)
        selected = np.all(xyz_arr + radius >= region_min, axis=1) & np.all(
            xyz_arr - radius <= region_max, axis=1
        )
    else:
        raise ValueError(f"Unknown snapshot support mode: {support_mode}")
    indices = np.flatnonzero(selected).astype(np.int64)
    names = {name for name, _ in dtype.fields.items()}
    rest_names = sorted((name for name in names if name.startswith("f_rest_")),
                        key=lambda value: int(value.rsplit("_", 1)[1]))
    snapshot = {
        "xyz": np.stack([xyz[i][indices] for i in range(3)], axis=1).copy(),
        "features_dc": np.stack([np.asarray(vertices[f"f_dc_{i}"])[indices]
                                   for i in range(3)], axis=1)[:, None, :].copy(),
        "features_rest": np.stack([np.asarray(vertices[name])[indices]
                                    for name in rest_names], axis=1)
        .reshape(indices.size, 3, -1).transpose(0, 2, 1).copy(),
        "opacity": np.asarray(vertices["opacity"])[indices, None].copy(),
        "scaling": np.stack([np.asarray(vertices[f"scale_{i}"])[indices]
                              for i in range(3)], axis=1).copy(),
        "rotation": np.stack([np.asarray(vertices[f"rot_{i}"])[indices]
                               for i in range(4)], axis=1).copy(),
        "active_sh_degree": int(round(np.sqrt(len(rest_names) // 3 + 1))) - 1,
        "source_indices": indices,
    }
    del vertices
    return snapshot, count, indices.size


def _read_pt_arrays(path):
    path = Path(path)
    tensors = {
        name: torch.load(str(path / filename), map_location="cpu")
        for name, filename in {
            "xyz": "done_xyz.pt",
            "features_dc": "done_dc.pt",
            "features_rest": "done_rest.pt",
            "opacity": "done_opacity.pt",
            "scaling": "done_scaling.pt",
            "rotation": "done_rotation.pt",
        }.items()
    }
    xyz = tensors["xyz"].detach().cpu().numpy().astype(np.float32, copy=False)
    features_dc = tensors["features_dc"].detach().cpu().numpy().astype(np.float32, copy=False)
    features_rest = tensors["features_rest"].detach().cpu().numpy().astype(np.float32, copy=False)
    opacity = tensors["opacity"].detach().cpu().numpy().astype(np.float32, copy=False)
    scaling = tensors["scaling"].detach().cpu().numpy().astype(np.float32, copy=False)
    rotation = tensors["rotation"].detach().cpu().numpy().astype(np.float32, copy=False)
    return {
        "xyz": xyz,
        "features_dc": features_dc,
        "features_rest": features_rest,
        "opacity": opacity,
        "scaling": scaling,
        "rotation": rotation,
        "active_sh_degree": int(round(np.sqrt(features_rest.shape[1] + 1))) - 1,
    }


def _read_checkpoint_arrays(path):
    path = Path(path)
    if path.is_dir():
        if (path / "point_cloud.ply").exists():
            return _read_ply_arrays(path / "point_cloud.ply")
        if (path / "done_xyz.pt").exists():
            return _read_pt_arrays(path)
    if path.suffix.lower() == ".ply":
        return _read_ply_arrays(path)
    raise FileNotFoundError(
        f"Checkpoint must be a PLY file or tensor checkpoint directory: {path}"
    )


def _query_pt_checkpoint(path, region, support_mode, support_scale):
    path = Path(path)
    xyz = torch.load(str(path / "done_xyz.pt"), map_location="cpu")
    xyz = xyz.detach().cpu().numpy().astype(np.float32, copy=False)
    region_min = np.asarray(region.minimum, dtype=np.float32)
    region_max = np.asarray(region.maximum, dtype=np.float32)
    if support_mode == "center":
        selected = np.all(xyz >= region_min, axis=1) & np.all(xyz <= region_max, axis=1)
    elif support_mode == "scale_aabb":
        scaling = torch.load(str(path / "done_scaling.pt"), map_location="cpu")
        scaling = scaling.detach().cpu().numpy().astype(np.float32, copy=False)
        radius = np.exp(np.clip(scaling, -20.0, 20.0)) * float(support_scale)
        selected = np.all(xyz + radius >= region_min, axis=1) & np.all(xyz - radius <= region_max, axis=1)
        del scaling, radius
    elif support_mode == "covariance_aabb":
        scaling = torch.load(str(path / "done_scaling.pt"), map_location="cpu")
        rotation = torch.load(str(path / "done_rotation.pt"), map_location="cpu")
        radius = _covariance_aabb_radii(
            scaling.detach().cpu().numpy(), rotation.detach().cpu().numpy(), support_scale
        )
        selected = np.all(xyz + radius >= region_min, axis=1) & np.all(xyz - radius <= region_max, axis=1)
        del scaling, rotation, radius
    else:
        raise ValueError(f"Unknown snapshot support mode: {support_mode}")
    indices = np.flatnonzero(selected).astype(np.int64)

    def load_selected(filename):
        tensor = torch.load(str(path / filename), map_location="cpu")
        return tensor.detach().cpu().numpy().astype(np.float32, copy=False)[indices].copy()

    features_rest = load_selected("done_rest.pt")
    snapshot = {
        "xyz": xyz[indices].copy(),
        "features_dc": load_selected("done_dc.pt"),
        "features_rest": features_rest,
        "opacity": load_selected("done_opacity.pt"),
        "scaling": load_selected("done_scaling.pt"),
        "rotation": load_selected("done_rotation.pt"),
        "active_sh_degree": int(round(np.sqrt(features_rest.shape[1] + 1))) - 1,
        "source_indices": indices,
    }
    return snapshot, xyz.shape[0], indices.size


def ensure_ply_checkpoint(path, chunk_size=1_000_000, *, output_path=None):
    """Materialize a tensor checkpoint as PLY for the legacy hierarchy tool."""
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() != ".ply":
            raise ValueError(f"Hierarchy input must be a PLY checkpoint: {path}")
        return str(path)
    output = Path(output_path) if output_path is not None else path / "point_cloud.ply"
    if output.exists():
        return str(output)
    arrays = _read_pt_arrays(path)
    xyz = arrays["xyz"]
    features_dc = arrays["features_dc"]
    features_rest = arrays["features_rest"]
    fields = [(name, "f4") for name in ("x", "y", "z", "nx", "ny", "nz")]
    fields += [(f"f_dc_{i}", "f4") for i in range(3)]
    fields += [(f"f_rest_{i}", "f4")
               for i in range(features_rest.shape[1] * features_rest.shape[2])]
    fields += [("opacity", "f4")]
    fields += [(f"scale_{i}", "f4") for i in range(3)]
    fields += [(f"rot_{i}", "f4") for i in range(4)]
    dtype = np.dtype(fields)
    header = [
        "ply", "format binary_little_endian 1.0",
        f"element vertex {xyz.shape[0]}",
    ] + [f"property float {name}" for name, _ in fields] + ["end_header", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        handle.write("\n".join(header).encode("ascii"))
        rest_flat = features_rest.transpose(0, 2, 1).reshape(xyz.shape[0], -1)
        for start in range(0, xyz.shape[0], chunk_size):
            end = min(xyz.shape[0], start + chunk_size)
            records = np.empty(end - start, dtype=dtype)
            records["x"] = xyz[start:end, 0]
            records["y"] = xyz[start:end, 1]
            records["z"] = xyz[start:end, 2]
            records["nx"] = 0.0
            records["ny"] = 0.0
            records["nz"] = 0.0
            records["f_dc_0"] = features_dc[start:end, 0, 0]
            records["f_dc_1"] = features_dc[start:end, 0, 1]
            records["f_dc_2"] = features_dc[start:end, 0, 2]
            for index in range(rest_flat.shape[1]):
                records[f"f_rest_{index}"] = rest_flat[start:end, index]
            records["opacity"] = arrays["opacity"][start:end, 0]
            for index in range(3):
                records[f"scale_{index}"] = arrays["scaling"][start:end, index]
            for index in range(4):
                records[f"rot_{index}"] = arrays["rotation"][start:end, index]
            handle.write(records.tobytes(order="C"))
    return str(output)


def query_snapshot_from_checkpoint(path, region, support_mode="center", support_scale=1.0,
                                  exclude_prefix_count=0):
    """Return a deterministic CPU snapshot and query statistics."""
    if support_mode == "covariance_aabb" and (
        not math.isfinite(float(support_scale)) or float(support_scale) <= 0.0
    ):
        raise ValueError("covariance_aabb support_scale must be finite and positive")
    start = time.perf_counter()
    path = Path(path)
    binary_result = _query_binary_ply(path, region, support_mode, support_scale) \
        if path.suffix.lower() == ".ply" else None
    if binary_result is not None:
        snapshot, source_count, selected_count = binary_result
        snapshot = _exclude_prefix(snapshot, exclude_prefix_count)
        elapsed = time.perf_counter() - start
        return snapshot, {
            "source_gaussian_count": int(source_count),
            "queried_gaussian_count": int(len(snapshot["source_indices"])),
            "query_ratio": float(len(snapshot["source_indices"]) / max(1, source_count)),
            "excluded_scaffold_count": int(selected_count - len(snapshot["source_indices"])),
            "query_seconds": elapsed,
            "support_mode": support_mode,
            "support_scale": float(support_scale),
            "query_backend": "binary_ply_memmap",
        }
    if path.is_dir() and (path / "done_xyz.pt").exists():
        snapshot, source_count, selected_count = _query_pt_checkpoint(
            path, region, support_mode, support_scale
        )
        snapshot = _exclude_prefix(snapshot, exclude_prefix_count)
        elapsed = time.perf_counter() - start
        return snapshot, {
            "source_gaussian_count": int(source_count),
            "queried_gaussian_count": int(len(snapshot["source_indices"])),
            "query_ratio": float(len(snapshot["source_indices"]) / max(1, source_count)),
            "excluded_scaffold_count": int(selected_count - len(snapshot["source_indices"])),
            "query_seconds": elapsed,
            "support_mode": support_mode,
            "support_scale": float(support_scale),
            "query_backend": "tensor_checkpoint_indexed",
        }
    arrays = _read_checkpoint_arrays(path)
    xyz = arrays["xyz"]
    region_min = np.asarray(region.minimum, dtype=np.float32)
    region_max = np.asarray(region.maximum, dtype=np.float32)
    if support_mode == "center":
        query_min, query_max = xyz, xyz
    elif support_mode == "scale_aabb":
        radius = np.exp(np.clip(arrays["scaling"], -20.0, 20.0)) * float(support_scale)
        query_min, query_max = xyz - radius, xyz + radius
    elif support_mode == "covariance_aabb":
        radius = _covariance_aabb_radii(
            arrays["scaling"], arrays["rotation"], support_scale
        )
        query_min, query_max = xyz - radius, xyz + radius
    else:
        raise ValueError(f"Unknown snapshot support mode: {support_mode}")
    selected = np.all(query_max >= region_min, axis=1) & np.all(query_min <= region_max, axis=1)
    indices = np.flatnonzero(selected).astype(np.int64)
    snapshot = {
        key: value[indices].copy() if isinstance(value, np.ndarray) else value
        for key, value in arrays.items()
    }
    snapshot["source_indices"] = indices
    selected_count = int(indices.size)
    snapshot = _exclude_prefix(snapshot, exclude_prefix_count)
    elapsed = time.perf_counter() - start
    stats = {
        "source_gaussian_count": int(xyz.shape[0]),
        "queried_gaussian_count": int(len(snapshot["source_indices"])),
        "query_ratio": float(len(snapshot["source_indices"]) / max(1, xyz.shape[0])),
        "excluded_scaffold_count": int(selected_count - len(snapshot["source_indices"])),
        "query_seconds": elapsed,
        "support_mode": support_mode,
        "support_scale": float(support_scale),
        "query_backend": "full_checkpoint_load",
    }
    return snapshot, stats


def _exclude_prefix(snapshot, count):
    count = max(0, int(count))
    source_indices = np.asarray(snapshot.get("source_indices", []), dtype=np.int64)
    keep = source_indices >= count
    for key, value in tuple(snapshot.items()):
        if isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == keep.shape[0]:
            snapshot[key] = value[keep].copy()
    return snapshot


def query_snapshot_from_ply(path, region, support_mode="center", support_scale=1.0):
    """Backward-compatible name for PLY or tensor-backed checkpoints."""
    return query_snapshot_from_checkpoint(path, region, support_mode, support_scale)


def _snapshot_payload(snapshot):
    return {
        key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
        for key, value in snapshot.items()
    }


def write_snapshot(snapshot, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(_snapshot_payload(snapshot), buffer)
    payload = buffer.getvalue()
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Snapshot path already contains different data: {path}")
        return
    path.write_bytes(payload)


def _write_json_immutable(path, value):
    path = Path(path)
    encoded = json.dumps(value, indent=2)
    if path.exists():
        existing = json.loads(path.read_text())
        # Ignore timestamps when comparing identical source content.
        def normalize(item):
            if isinstance(item, dict):
                return {key: normalize(val) for key, val in item.items()
                        if key != "mtime_ns"}
            if isinstance(item, (list, tuple)):
                return [normalize(val) for val in item]
            return item
        if normalize(existing) != normalize(value):
            raise RuntimeError(f"Run metadata already exists with different data: {path}")
        return
    path.write_text(encoded)


def _source_fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    if path.is_dir():
        files = sorted(item for item in path.iterdir() if item.is_file())
        for item in files:
            digest.update(item.name.encode("utf-8"))
            stat = item.stat()
            digest.update(str(stat.st_size).encode("ascii"))
            with item.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
        return {
            "path": str(path.resolve()),
            "kind": "directory",
            "files": [item.name for item in files],
            "sha256": digest.hexdigest(),
        }
    stat = path.stat()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(path.resolve()),
        "kind": "file",
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def source_fingerprint(path):
    """Return the content fingerprint used by all derived-stage records."""
    return _source_fingerprint(path)


def content_run_id(config, source_fingerprints):
    """Create a stable ID for one immutable joint-training input/config set."""
    payload = {
        "config": config,
        "sources": source_fingerprints,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "run_" + hashlib.sha256(encoded).hexdigest()[:16]


def build_snapshot_manifests(interfaces, source_ply_by_chunk, output_dir,
                            width_fraction, support_mode="center", support_scale=1.0,
                            snapshot_round=0, run_id="", training_config=None,
                            chunk_centers=None):
    """Query all interfaces and write immutable per-owner manifests."""
    output_dir = Path(output_dir)
    snapshot_dir = output_dir / "snapshots"
    manifest_dir = output_dir / "manifests"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    by_owner = {}
    for interface in sorted(interfaces, key=lambda item: item.interface_id):
        source = source_ply_by_chunk[interface.neighbor]
        source_path = Path(source)
        info_path = source_path.parent / "pc_info.txt" if source_path.is_file() else source_path / "pc_info.txt"
        scaffold_prefix_count = None
        skybox_count = None
        if info_path.exists():
            info_lines = info_path.read_text().splitlines()
            if info_lines:
                skybox_count = int(info_lines[0])
            if len(info_lines) > 1 and info_lines[1].strip():
                scaffold_prefix_count = int(info_lines[1])
                if scaffold_prefix_count < 0:
                    scaffold_prefix_count = None
        snapshot, stats = query_snapshot_from_checkpoint(
            source, interface.region, support_mode, support_scale,
            exclude_prefix_count=scaffold_prefix_count or 0,
        )
        snapshot_path = snapshot_dir / f"{interface.interface_id}.pt"
        write_snapshot(snapshot, snapshot_path)
        record = {
            "primary": interface.primary,
            "neighbor": interface.neighbor,
            "interface_id": interface.interface_id,
            "region_min": list(interface.region.minimum),
            "region_max": list(interface.region.maximum),
            "axis": interface.axis,
            "interface_width": interface.width,
            "width_fraction": float(width_fraction),
            "policy": interface.policy,
            "snapshot_round": int(snapshot_round),
            "snapshot_age": 0,
            "snapshot_path": str(snapshot_path.resolve()),
            "snapshot": _source_fingerprint(snapshot_path),
            "source": _source_fingerprint(source),
            "source_scaffold_prefix_count": scaffold_prefix_count,
            "source_skybox_count": skybox_count,
            "source_scaffold_metadata_path": str(info_path.resolve()) if info_path.exists() else None,
            "source_scaffold_metadata": _source_fingerprint(info_path) if info_path.exists() else None,
            "exposure_contract": {
                "policy": (training_config or {}).get("exposure_mode", "freeze"),
                "render_domain": "owner_exposure_applied_after_composite",
            },
            "chunk_centers": chunk_centers or {},
            **{key: value for key, value in stats.items() if key != "query_seconds"},
        }
        by_owner.setdefault(interface.primary, []).append(record)

    common = {
        "format": MANIFEST_FORMAT,
        "run_id": str(run_id),
        "snapshot_round": int(snapshot_round),
        "support_mode": support_mode,
        "support_scale": float(support_scale),
        "width_fraction": float(width_fraction),
        "training_config": training_config or {},
        "chunk_centers": chunk_centers or {},
    }
    manifests = {}
    for owner, records in sorted(by_owner.items()):
        owner_source = source_ply_by_chunk[owner]
        owner_source_path = Path(owner_source)
        owner_model_root = owner_source_path.parents[1] if owner_source_path.is_dir() else owner_source_path.parents[2]
        manifest = {
            **common,
            "owner": owner,
            "source_chunk_id": owner,
            "owner_base_checkpoint": _source_fingerprint(owner_source),
            "owner_exposure": _source_fingerprint(
                owner_model_root / "exposure.json"
            ) if (owner_model_root / "exposure.json").exists() else None,
            "interfaces": records,
        }
        path = manifest_dir / f"{owner}.json"
        _write_json_immutable(path, manifest)
        manifests[owner] = str(path.resolve())
    serializable_interfaces = []
    for interface in interfaces:
        item = asdict(interface)
        item["region"] = asdict(interface.region)
        serializable_interfaces.append(item)
    _write_json_immutable(
        output_dir / "manifest.json",
        {**common, "interfaces": serializable_interfaces},
    )
    return manifests


class FrozenGaussianSnapshot:
    """Renderer-compatible snapshot with no parameter or optimizer state."""

    def __init__(self, payload, device="cuda", cache_activations=True):
        self.cache_activations = bool(cache_activations)
        self.active_sh_degree = int(payload.get("active_sh_degree", 0))
        self.max_sh_degree = self.active_sh_degree
        self._xyz = payload["xyz"].to(device=device, dtype=torch.float32).detach()
        self._features_dc = payload["features_dc"].to(device=device, dtype=torch.float32).detach()
        self._features_rest = payload["features_rest"].to(device=device, dtype=torch.float32).detach()
        self._opacity = payload["opacity"].to(device=device, dtype=torch.float32).detach()
        self._scaling = payload["scaling"].to(device=device, dtype=torch.float32).detach()
        self._rotation = payload["rotation"].to(device=device, dtype=torch.float32).detach()
        self._features = None
        self._activated_opacity = None
        self._activated_scaling = None
        self._activated_rotation = None
        self._render_cache_stamps = {}
        self.skybox_points = 0
        self.pretrained_exposures = None
        for tensor in (self._xyz, self._features_dc, self._features_rest,
                       self._opacity, self._scaling, self._rotation):
            tensor.requires_grad_(False)

    @classmethod
    def from_file(cls, path, device="cuda", cache_activations=True):
        return cls(
            torch.load(str(path), map_location="cpu"), device=device,
            cache_activations=cache_activations,
        )

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        if not self.cache_activations:
            return torch.cat((self._features_dc, self._features_rest), dim=1)
        stamp = ((id(self._features_dc), self._features_dc._version),
                 (id(self._features_rest), self._features_rest._version))
        if self._render_cache_stamps.get("features") != stamp:
            self._features = torch.cat((self._features_dc, self._features_rest), dim=1)
            self._render_cache_stamps["features"] = stamp
        return self._features

    @property
    def get_scaling(self):
        if not self.cache_activations:
            return torch.exp(self._scaling)
        stamp = (id(self._scaling), self._scaling._version)
        if self._render_cache_stamps.get("scaling") != stamp:
            self._activated_scaling = torch.exp(self._scaling)
            self._render_cache_stamps["scaling"] = stamp
        return self._activated_scaling

    @property
    def get_rotation(self):
        if not self.cache_activations:
            return torch.nn.functional.normalize(self._rotation)
        stamp = (id(self._rotation), self._rotation._version)
        if self._render_cache_stamps.get("rotation") != stamp:
            self._activated_rotation = torch.nn.functional.normalize(self._rotation)
            self._render_cache_stamps["rotation"] = stamp
        return self._activated_rotation

    @property
    def get_opacity(self):
        if not self.cache_activations:
            return torch.sigmoid(self._opacity)
        stamp = (id(self._opacity), self._opacity._version)
        if self._render_cache_stamps.get("opacity") != stamp:
            self._activated_opacity = torch.sigmoid(self._opacity)
            self._render_cache_stamps["opacity"] = stamp
        return self._activated_opacity

    def activation_memory_bytes(self):
        tensors = (self._features, self._activated_opacity,
                   self._activated_scaling, self._activated_rotation)
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in tensors if tensor is not None
        )

    def source_memory_bytes(self):
        tensors = (self._xyz, self._features_dc, self._features_rest,
                   self._opacity, self._scaling, self._rotation)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    def get_covariance(self, scaling_modifier=1.0):
        transform = build_scaling_rotation(scaling_modifier * self.get_scaling, self._rotation)
        return strip_symmetric(transform @ transform.transpose(1, 2))


def _verify_fingerprint(record, label):
    expected = record.get(label)
    if not expected:
        raise RuntimeError(f"Joint manifest is missing {label} provenance")
    source_path = expected.get("path", "")
    if not source_path or not os.path.exists(source_path):
        raise RuntimeError(f"Joint manifest {label} path is unavailable: {source_path}")
    current = _source_fingerprint(source_path)
    if current.get("sha256") != expected.get("sha256"):
        raise RuntimeError(
            f"Joint manifest {label} changed since snapshot creation: {source_path}"
        )


def validate_manifest_contract(path, expected_owner=None, expected_base_model=None,
                               expected_source_chunk=None, expected_run_id=None,
                               expected_training_config=None):
    """Validate identity/config before loading snapshot tensors to the GPU."""
    manifest = json.loads(Path(path).read_text())
    if manifest.get("format") != MANIFEST_FORMAT:
        raise RuntimeError(
            f"Unsupported joint manifest format {manifest.get('format')!r}; "
            f"expected {MANIFEST_FORMAT}"
        )
    if expected_owner is not None and manifest.get("owner") != expected_owner:
        raise RuntimeError(
            f"Joint manifest owner {manifest.get('owner')!r} does not match {expected_owner!r}"
        )
    if expected_source_chunk is not None:
        source_id = Path(expected_source_chunk).resolve().name
        if manifest.get("source_chunk_id") != source_id:
            raise RuntimeError(
                f"Joint manifest source chunk {manifest.get('source_chunk_id')!r} "
                f"does not match {source_id!r}"
            )
    if expected_run_id is not None and manifest.get("run_id") != expected_run_id:
        raise RuntimeError(
            f"Joint manifest run ID {manifest.get('run_id')!r} does not match {expected_run_id!r}"
        )
    actual_config = manifest.get("training_config", {})
    for key, value in (expected_training_config or {}).items():
        if actual_config.get(key) != value:
            raise RuntimeError(
                f"Joint manifest configuration mismatch for {key}: "
                f"{actual_config.get(key)!r} != {value!r}"
            )
    if expected_base_model is not None:
        expected = manifest.get("owner_base_checkpoint")
        if not expected:
            raise RuntimeError("Joint manifest is missing owner base checkpoint provenance")
        recorded_path = Path(expected["path"]).resolve()
        base_root = Path(expected_base_model).resolve()
        try:
            recorded_path.relative_to(base_root)
        except ValueError as exc:
            raise RuntimeError(
                "Joint manifest base checkpoint is outside the requested base model"
            ) from exc
        current = _source_fingerprint(recorded_path)
        if current.get("sha256") != expected.get("sha256"):
            raise RuntimeError("Joint base checkpoint changed since manifest creation")
    return manifest


def load_manifest(path, device="cuda", verify_provenance=True,
                  snapshot_activation_cache=True, **contract):
    if verify_provenance:
        validate_manifest_contract(path, **contract)
    manifest = json.loads(Path(path).read_text())
    loaded = []
    if verify_provenance and manifest.get("owner_exposure"):
        _verify_fingerprint(manifest, "owner_exposure")
    for interface in manifest.get("interfaces", []):
        if verify_provenance:
            snapshot_path = Path(interface.get("snapshot_path", "")).resolve()
            recorded_path = Path(interface.get("snapshot", {}).get("path", "")).resolve()
            if snapshot_path != recorded_path:
                raise RuntimeError("Joint manifest snapshot path does not match its provenance")
            _verify_fingerprint(interface, "snapshot")
            _verify_fingerprint(interface, "source")
            if interface.get("source_scaffold_metadata"):
                _verify_fingerprint(interface, "source_scaffold_metadata")
        loaded.append((interface, FrozenGaussianSnapshot.from_file(
            interface["snapshot_path"], device,
            cache_activations=snapshot_activation_cache,
        )))
    return manifest, loaded


def _same_json(left, right):
    return json.dumps(left, sort_keys=True, separators=(",", ":")) == json.dumps(
        right, sort_keys=True, separators=(",", ":")
    )


def write_refinement_completion(model_dir, manifest_path, checkpoint_path,
                                owner, run_id, training_config,
                                refinement_stats=None):
    """Write an immutable receipt binding a refined checkpoint to its inputs."""
    model_dir = Path(model_dir)
    manifest = json.loads(Path(manifest_path).read_text())
    record = {
        "format": REFINEMENT_COMPLETION_FORMAT,
        "owner": owner,
        "run_id": run_id,
        "training_config": training_config,
        "manifest": _source_fingerprint(manifest_path),
        "base_checkpoint": manifest["owner_base_checkpoint"],
        "checkpoint": _source_fingerprint(checkpoint_path),
    }
    if refinement_stats is not None:
        record["refinement_stats"] = refinement_stats
    receipt = model_dir / "joint_refinement.json"
    if receipt.exists():
        existing = json.loads(receipt.read_text())
        comparable_existing = dict(existing)
        comparable_record = dict(record)
        if refinement_stats is None:
            comparable_existing.pop("refinement_stats", None)
        if not _same_json(comparable_existing, comparable_record):
            raise RuntimeError(f"Refinement receipt already exists with different inputs: {receipt}")
    else:
        receipt.write_text(json.dumps(record, indent=2))
    return receipt


def refinement_is_valid(model_dir, manifest_path, checkpoint_path, owner, run_id,
                        training_config):
    receipt_path = Path(model_dir) / "joint_refinement.json"
    if not receipt_path.exists() or not Path(checkpoint_path).exists():
        return False
    try:
        record = json.loads(receipt_path.read_text())
        if record.get("format") != REFINEMENT_COMPLETION_FORMAT:
            return False
        if record.get("owner") != owner or record.get("run_id") != run_id:
            return False
        if not _same_json(record.get("training_config", {}), training_config):
            return False
        if Path(record["manifest"]["path"]).resolve() != Path(manifest_path).resolve():
            return False
        _verify_fingerprint(record, "manifest")
        _verify_fingerprint(record, "base_checkpoint")
        checkpoint_record = record["checkpoint"]
        if Path(checkpoint_record["path"]).resolve() != Path(checkpoint_path).resolve():
            return False
        _verify_fingerprint(record, "checkpoint")
        return True
    except (KeyError, OSError, RuntimeError, json.JSONDecodeError):
        return False


def interface_mask(camera, depth, rect):
    mask = torch.zeros((camera.image_height, camera.image_width), dtype=torch.bool, device=depth.device)
    if rect is not None:
        x0, y0, x1, y1 = rect
        visible_depth = depth.reshape_as(mask)[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] = torch.isfinite(visible_depth) & (visible_depth > 0)
    return mask


def routed_composite_photo_loss(owner, composite, target, seam_mask, valid_mask,
                                lambda_dssim, strength, window_size=11):
    """Replace owner supervision on valid seam support, preserving full-frame means."""
    from utils.loss_utils import ssim_map

    strength = float(strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("composite strength must be in [0, 1]")
    if strength == 0.0:
        from utils.loss_utils import l1_loss, ssim
        l1 = l1_loss(owner, target)
        return (1.0 - lambda_dssim) * l1 + lambda_dssim * (1.0 - ssim(owner, target))
    valid = valid_mask.squeeze(0).to(dtype=torch.bool)
    if valid.ndim == 3:
        valid = valid.squeeze(0)
    seam = seam_mask.squeeze(0).to(dtype=torch.bool)
    seam = seam & valid
    seam_weight = seam.to(dtype=owner.dtype)
    owner_error = torch.abs(owner - target).mean(dim=0)
    composite_error = torch.abs(composite - target).mean(dim=0)
    routed = (1.0 - strength * seam_weight) * owner_error + strength * seam_weight * composite_error
    # Keep the same full-frame normalization as the single-chunk loss.
    l1 = routed.mean()

    owner_ssim = ssim_map(owner.unsqueeze(0), target.unsqueeze(0), window_size)[0]
    composite_ssim = ssim_map(composite.unsqueeze(0), target.unsqueeze(0), window_size)[0]
    # A window touching the interface receives composite supervision as a whole.
    seam_window = F.max_pool2d(
        seam_weight[None, None], kernel_size=window_size, stride=1, padding=window_size // 2
    )[0, 0]
    routed_ssim = (1.0 - strength * seam_window) * (1.0 - owner_ssim) + (
        strength * seam_window
    ) * (1.0 - composite_ssim)
    ssim_loss = routed_ssim.mean()
    return (1.0 - lambda_dssim) * l1 + lambda_dssim * ssim_loss
