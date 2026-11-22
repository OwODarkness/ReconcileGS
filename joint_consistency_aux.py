"""Training-only interface filtering and owner-specific consistency correction."""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn


def canonical_edge_key(owner: str, neighbor: str) -> tuple[str, str]:
    for name in (owner, neighbor):
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError("chunk identifiers must be nonempty, unpadded strings")
    if owner == neighbor:
        raise ValueError("an interface must connect different chunks")
    return tuple(sorted((owner, neighbor)))


@dataclass(frozen=True)
class JointConsistencyConfig:
    feature_channels: int = 20
    filter_width: int = 32
    compensator_width: int = 16
    context_channels: int = 8
    downsample: int = 4
    compensator_bound: float = 0.05
    aux_lr: float = 0.001
    residual_weight: float = 0.001
    charbonnier_eps: float = 0.001
    warmup_fraction: float = 0.05
    freeze_fraction: float = 0.50
    withdraw_fraction: float = 0.85
    spatial_gradient_ratio: float = 0.25
    spatial_max_delta: float = 0.05
    spatial_error_fraction: float = 0.5
    spatial_teacher_gain: float = 0.05
    spatial_identity_weight: float = 0.001
    def __post_init__(self):
        for name in ("spatial_gradient_ratio", "spatial_max_delta", "spatial_error_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not math.isfinite(self.spatial_teacher_gain) or not 0 < self.spatial_teacher_gain < 1:
            raise ValueError("spatial_teacher_gain must be in (0, 1)")
        if not math.isfinite(self.spatial_identity_weight) or self.spatial_identity_weight < 0:
            raise ValueError("spatial_identity_weight must be finite and nonnegative")
        for name in ("feature_channels", "filter_width", "compensator_width",
                     "context_channels", "downsample"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.feature_channels != 20:
            raise ValueError("joint_consistency_features_v1 requires 20 channels")
        for name in ("compensator_bound", "aux_lr", "charbonnier_eps"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.residual_weight) or self.residual_weight < 0:
            raise ValueError("residual_weight must be finite and nonnegative")
        if not (0 < self.warmup_fraction < self.freeze_fraction
                < self.withdraw_fraction < 1):
            raise ValueError("require 0 < warmup < freeze < withdraw < 1")

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class AuxPhase:
    name: str
    alpha: float
    train_aux: bool

    @property
    def needs_guidance(self):
        return self.alpha > 0


class AuxSchedule:
    def __init__(self, config=None):
        self.config = config or JointConsistencyConfig()

    def boundaries(self, total_updates):
        if type(total_updates) is not int or total_updates < 4:
            raise ValueError("at least four Gaussian updates are required")
        cfg = self.config
        cuts = tuple(math.ceil(fraction * (total_updates - 1)) for fraction in
                     (cfg.warmup_fraction, cfg.freeze_fraction, cfg.withdraw_fraction))
        if not 0 < cuts[0] < cuts[1] < cuts[2] <= total_updates - 1:
            raise ValueError("update budget cannot represent all schedule stages")
        return cuts

    def at(self, owner_step, total_updates):
        warmup, freeze, withdraw = self.boundaries(total_updates)
        if type(owner_step) is not int or not 0 <= owner_step < total_updates:
            raise ValueError("owner_step is the number of completed Gaussian updates")
        if owner_step >= withdraw:
            return AuxPhase("raw", 0.0, False)
        if owner_step >= freeze:
            strength = (withdraw - owner_step) / (withdraw - freeze)
            return AuxPhase("withdraw", strength, False)
        strength = min(owner_step / warmup, 1.0)
        return AuxPhase("learn", strength, True)

    def round_end(self, owner_step, total_updates, window=256):
        self.at(owner_step, total_updates)
        if type(window) is not int or window <= 0:
            raise ValueError("round window must be positive")
        boundaries = (*self.boundaries(total_updates), total_updates)
        return min(owner_step + window, *(cut for cut in boundaries if cut > owner_step))


def _check_image(value, channels, name):
    if value.ndim != 4 or value.shape[1] != channels or min(value.shape[0], *value.shape[2:]) < 1:
        raise ValueError(f"{name} must have shape [B,{channels},H,W]")
    if value.dtype != torch.float32:
        raise ValueError(f"{name} requires FP32")


def _check_aligned(value, reference, channels, name):
    _check_image(value, channels, name)
    if (value.shape[0] != reference.shape[0] or value.shape[2:] != reference.shape[2:]
            or value.device != reference.device):
        raise ValueError(f"{name} must match the reference batch, resolution and device")


def build_aux_features(composite, owner_rgb, ghost_rgb, owner_inverse_depth,
                       ghost_inverse_depth, seam_mask, ray_directions, interface_uv,
                       *, owner, neighbor):
    """Pack detached renders, depths and camera features for the interface networks."""
    edge = canonical_edge_key(owner, neighbor)
    _check_image(composite, 3, "composite")
    for value, channels, name in (
        (owner_rgb, 3, "owner_rgb"), (ghost_rgb, 3, "ghost_rgb"),
        (owner_inverse_depth, 1, "owner_inverse_depth"),
        (ghost_inverse_depth, 1, "ghost_inverse_depth"), (seam_mask, 1, "seam_mask"),
        (ray_directions, 3, "ray_directions"), (interface_uv, 2, "interface_uv"),
    ):
        _check_aligned(value, composite, channels, name)
    valid_owner = torch.isfinite(owner_inverse_depth) & (owner_inverse_depth > 0)
    valid_ghost = torch.isfinite(ghost_inverse_depth) & (ghost_inverse_depth > 0)
    owner_depth = torch.where(valid_owner, owner_inverse_depth, 0.)
    ghost_depth = torch.where(valid_ghost, ghost_inverse_depth, 0.)
    role = torch.full_like(seam_mask, -1. if owner == edge[0] else 1.)
    return torch.cat((composite, owner_rgb, ghost_rgb,
                      owner_depth / (1. + owner_depth), ghost_depth / (1. + ghost_depth),
                      valid_owner.float(), valid_ghost.float(), seam_mask.clamp(0., 1.),
                      ray_directions, role, interface_uv), dim=1).detach()


class OwnerInterfaceCompensator(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or JointConsistencyConfig()
        cfg = self.config
        self.body = nn.Sequential(nn.Conv2d(cfg.feature_channels + cfg.context_channels,
                                           cfg.compensator_width, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(cfg.compensator_width, cfg.compensator_width, 3, padding=1),
                                  nn.SiLU())
        self.correction_head = nn.Conv2d(cfg.compensator_width, 3, 1)
        nn.init.zeros_(self.correction_head.weight)
        nn.init.zeros_(self.correction_head.bias)

    def forward(self, features, shared_context):
        _check_image(features, self.config.feature_channels, "features")
        _check_aligned(shared_context, features, self.config.context_channels, "shared_context")
        hidden = self.body(torch.cat((features, shared_context), dim=1))
        return self.config.compensator_bound * self.correction_head(hidden).tanh()


def masked_charbonnier(prediction, target, mask, eps=0.001):
    _check_image(prediction, 3, "prediction")
    _check_aligned(target, prediction, 3, "target")
    _check_aligned(mask, prediction, 1, "mask")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Charbonnier epsilon must be finite and positive")
    valid = mask.detach().clamp(0., 1.)
    residual = prediction - target.detach()
    error = (residual.square() + eps * eps).sqrt() - eps
    return (error.mean(1, keepdim=True) * valid).sum() / valid.sum().clamp_min(1.)


def masked_residual_penalty(correction, mask):
    _check_image(correction, 3, "correction")
    _check_aligned(mask, correction, 1, "mask")
    valid = mask.detach().clamp(0., 1.)
    return (correction.abs().mean(1, keepdim=True) * valid).sum() / valid.sum().clamp_min(1.)
