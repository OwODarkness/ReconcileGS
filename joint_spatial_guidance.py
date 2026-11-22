"""Training-only shared spatial kernels and private consistency teachers."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from joint_consistency_aux import JointConsistencyConfig, _check_image, _check_aligned


@dataclass(frozen=True)
class SpatialFilterOutput:
    kernels: torch.Tensor
    context: torch.Tensor


class SharedSpatialFilter(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or JointConsistencyConfig()
        cfg = self.config
        self.body = nn.Sequential(nn.Conv2d(cfg.feature_channels, cfg.filter_width, 3, padding=1),
                                  nn.SiLU(), nn.Conv2d(cfg.filter_width, cfg.filter_width, 3, padding=1),
                                  nn.SiLU())
        self.context_head = nn.Conv2d(cfg.filter_width, cfg.context_channels, 1)
        self.kernel_head = nn.Conv2d(cfg.filter_width, 9, 1)
        nn.init.zeros_(self.kernel_head.weight)
        nn.init.zeros_(self.kernel_head.bias)
        with torch.no_grad():
            self.kernel_head.bias[4] = 3.5

    def forward(self, features):
        _check_image(features, self.config.feature_channels, "features")
        size = features.shape[-2:]
        stride = min(self.config.downsample, *size)
        hidden = self.body(F.avg_pool2d(features.detach(), stride, stride=stride,
                                       ceil_mode=True, count_include_pad=False))
        logits = F.interpolate(self.kernel_head(hidden), size=size, mode="bilinear", align_corners=False)
        identity = torch.zeros_like(logits)
        identity[:, 4] = 1.
        kernels = .5 * (logits.softmax(1) + identity)
        context = F.interpolate(self.context_head(hidden), size=size, mode="bilinear", align_corners=False)
        return SpatialFilterOutput(kernels, context)


def spatial_filter(image, kernels, validity):
    """Apply a channel-shared kernel without including invalid neighbors."""
    _check_image(image, 3, "image")
    _check_aligned(kernels, image, 9, "kernels")
    _check_aligned(validity, image, 1, "validity")
    b, c, h, w = image.shape
    valid = validity.detach().clamp(0., 1.)
    samples = F.unfold(F.pad(image, (1, 1, 1, 1), mode="replicate"), 3).reshape(b, c, 9, h, w)
    neighbors = F.unfold(F.pad(valid, (1, 1, 1, 1), mode="replicate"), 3).reshape(b, 9, h, w)
    weights = kernels * neighbors
    normalized = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
    return (samples * normalized[:, None]).sum(2)


def masked_mse(prediction, target, mask):
    weight = mask.detach().clamp(0., 1.)
    return ((prediction - target).square().mean(1, keepdim=True) * weight).sum((-3, -2, -1)) / (
        weight.sum((-3, -2, -1)).clamp_min(1.))


def consistency_teacher(image, candidate, target, mask, config):
    """Admit bounded patch corrections only after a detached GT error check."""
    with torch.no_grad():
        source, truth, weight = image.detach(), target.detach(), mask.detach().clamp(0., 1.)
        # Off-seam/padded predictions must not consume the boundary trust region.
        proposal = (candidate.detach() - source) * (weight > 0)
        raw_mse = masked_mse(source, truth, weight)
        proposal_mse = masked_mse(proposal, torch.zeros_like(proposal), weight)
        rms_scale = config.spatial_error_fraction * torch.sqrt(raw_mse / proposal_mse.clamp_min(1e-12))
        max_scale = config.spatial_max_delta / proposal.abs().amax((-3, -2, -1)).clamp_min(1e-12)
        scale = torch.minimum(rms_scale, max_scale).clamp_max(1.)
        corrected = source + proposal * scale[:, None, None, None]
        new_mse = masked_mse(corrected, truth, weight)
        accepted = ((raw_mse > 1e-12) & (weight.sum((-3, -2, -1)) > 0)
                    & (new_mse <= (1. - config.spatial_teacher_gain) * raw_mse))
        teacher = torch.where(accepted[:, None, None, None], corrected, source)
    return teacher


def spatial_student_loss(image, target, mask, validity, filtered, correction, config):
    kernels = filtered.kernels.detach()
    projected = spatial_filter(image, kernels, validity)
    with torch.no_grad():
        projected_target = spatial_filter(target.detach(), kernels, validity)
        candidate = projected.detach() + correction.detach()
        teacher = consistency_teacher(image, candidate, target, mask, config)
    metric = .5 * masked_mse(projected, projected_target, mask).mean()
    bake = .5 * masked_mse(image, teacher, mask).mean()
    return metric + bake


def budget_image_gradient(base_loss, aux_loss, image, support, ratio):
    """Stop image-gradient probes before the rasterizer; scale the final loss once."""
    if not 0 <= ratio <= 1:
        raise ValueError("image gradient ratio must be in [0, 1]")
    g_base = torch.autograd.grad(base_loss, image, retain_graph=True, allow_unused=True)[0]
    g_aux = torch.autograd.grad(aux_loss, image, retain_graph=True, allow_unused=True)[0]
    with torch.no_grad():
        zero = torch.zeros_like(image)
        g_base = zero if g_base is None else g_base
        g_aux = zero if g_aux is None else g_aux
        b = g_base * support.detach().clamp(0., 1.)
        base_norm, aux_norm = b.norm(), g_aux.norm()
        scale = torch.minimum(torch.ones_like(base_norm), ratio * base_norm / aux_norm.clamp_min(1e-20))
    return aux_loss * scale


def spatial_guidance_from_batch(batch, camera, owner, registry, phase, *, crop_size, halo, token):
    from joint_owner_session import interface_crop, _crop

    zero = batch.composite.new_zeros(())
    crops = [interface_crop(batch, view, camera, owner, crop_size=crop_size, halo=halo, token=token)
             for view in batch.interfaces]
    covered = torch.stack([sample.mask.any() for sample, _, _ in crops]).tolist() if crops else []
    losses = []
    support = torch.zeros_like(batch.valid)
    for (sample, x, y), active in zip(crops, covered):
        if not active:
            continue
        modules = registry.resolve(sample.neighbor)
        size = sample.features.shape[-1]
        with torch.no_grad():
            filtered = modules.shared_filter(sample.features)
            correction = modules.compensator(sample.features, filtered.context)
        live = _crop(batch.composite, x, y, size)[None]
        losses.append(spatial_student_loss(live, sample.target, sample.mask, sample.validity,
                                           filtered, correction, registry.config))
        height, width = support.shape[-2:]
        dst = (..., slice(max(0, y), min(height, y + size)), slice(max(0, x), min(width, x + size)))
        src = (..., slice(max(0, -y), min(size, height - y)), slice(max(0, -x), min(size, width - x)))
        # Include the kernel adjoint's one-pixel reach in the reference gradient support.
        region = F.max_pool2d((sample.mask > 0).float(), 3, stride=1, padding=1)
        support[dst] = torch.maximum(support[dst], region[0][src])
    if not losses:
        return zero
    return budget_image_gradient(batch.photo_loss + batch.depth_loss, torch.stack(losses).mean(),
        batch.composite, support, registry.config.spatial_gradient_ratio * phase.alpha)
