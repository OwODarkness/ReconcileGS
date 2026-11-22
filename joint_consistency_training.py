"""Fit the spatial filter and directional compensator on detached crops."""

from dataclasses import dataclass

import torch
from torch import nn

from joint_consistency_aux import (
    OwnerInterfaceCompensator, masked_charbonnier, masked_residual_penalty,
)
from joint_spatial_guidance import SharedSpatialFilter, spatial_filter


@dataclass(frozen=True)
class AuxTrainingBatch:
    neighbor: str
    features: torch.Tensor
    composite: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor
    validity: torch.Tensor


class InterfaceNetworks(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.shared_filter = SharedSpatialFilter(config)
        self.compensator = OwnerInterfaceCompensator(config)


class InterfaceAuxRegistry(nn.Module):
    def __init__(self, neighbors, config):
        super().__init__()
        self.config = config
        self.neighbors = {name: index for index, name in enumerate(sorted(neighbors))}
        self.networks = nn.ModuleList(InterfaceNetworks(config) for _ in self.neighbors)

    def resolve(self, neighbor):
        return self.networks[self.neighbors[neighbor]]


class InterfaceAuxTrainer:
    def __init__(self, registry):
        self.registry = registry
        self.optimizers = {
            name: (
                torch.optim.Adam(registry.resolve(name).shared_filter.parameters(), lr=registry.config.aux_lr),
                torch.optim.Adam(registry.resolve(name).compensator.parameters(), lr=registry.config.aux_lr),
            )
            for name in registry.neighbors
        }

    def fit_edge(self, batch, steps):
        modules = self.registry.resolve(batch.neighbor)
        optimizers = self.optimizers[batch.neighbor]
        cfg = self.registry.config
        features, composite, target, mask, validity = (
            value.detach() for value in (batch.features, batch.composite, batch.target, batch.mask, batch.validity)
        )
        inputs = (features, composite, target, mask, validity)
        if not bool(torch.stack([tensor.isfinite().all() for tensor in inputs]).all()):
            raise ValueError("Nonfinite values in auxiliary interface crops")
        for _ in range(steps):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            filtered = modules.shared_filter(features)
            correction = modules.compensator(features, filtered.context)
            image = spatial_filter(composite, filtered.kernels, validity) + correction
            loss = masked_charbonnier(image, target, mask, cfg.charbonnier_eps)
            loss = loss + cfg.spatial_identity_weight * (1. - filtered.kernels[:, 4]).mean()
            loss = loss + cfg.residual_weight * masked_residual_penalty(correction, mask)
            loss.backward()
            for optimizer in optimizers:
                optimizer.step()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
