#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C

def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
):
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    )

class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg, 
            raster_settings.render_indices,
            raster_settings.parent_indices,
            raster_settings.interpolation_weights,
            raster_settings.num_node_kids,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
            raster_settings.do_depth,
            raster_settings.do_alpha,
            raster_settings.do_visibility,
            raster_settings.source_visibility_indices,
            raster_settings.source_visibility_count,
        )

        # Invoke C++/CUDA rasterizer
        num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer, invdepths, alpha, contribution, source_visibility = _C.rasterize_gaussians(*args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, opacities, geomBuffer, binningBuffer, imgBuffer)
        ctx.mark_non_differentiable(radii, alpha, contribution, source_visibility)
        return color, radii, invdepths, alpha, contribution, source_visibility

    @staticmethod
    def backward(ctx, grad_out_color, grad_out_radii, grad_out_depth, grad_out_alpha,
                 grad_out_contribution, grad_out_source_visibility):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, opacities, geomBuffer, binningBuffer, imgBuffer = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (raster_settings.bg,
                raster_settings.render_indices,
                raster_settings.parent_indices,
                raster_settings.interpolation_weights,
                raster_settings.num_node_kids,
                means3D, 
                radii, 
                colors_precomp, 
                opacities,
                scales, 
                rotations, 
                raster_settings.scale_modifier, 
                cov3Ds_precomp, 
                raster_settings.viewmatrix, 
                raster_settings.projmatrix, 
                raster_settings.tanfovx, 
                raster_settings.tanfovy, 
                grad_out_color,
                grad_out_depth, 
                sh, 
                raster_settings.sh_degree, 
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                raster_settings.debug)

        # Compute gradients for relevant tensors by invoking backward method
        if hasattr(ctx, "trainable_count"):
            backward = _C.rasterize_gaussians_backward_prefix
            args = (*args, ctx.trainable_count)
        else:
            backward = _C.rasterize_gaussians_backward
        grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations = backward(*args)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
        )

        return grads


class _RasterizeOwnerGaussians(_RasterizeGaussians):
    @staticmethod
    def forward(ctx, means3D, means2D, sh, colors, opacities, scales, rotations,
                covariance, frozen_inputs, raster_settings):
        if raster_settings.render_indices.numel() or raster_settings.parent_indices.numel():
            raise ValueError("frozen backward requires preselected, interpolated Gaussians")
        if not hasattr(_C, "rasterize_gaussians_backward_prefix"):
            raise RuntimeError("Rebuild hierarchy-rasterizer for frozen-context backward")
        ctx.trainable_count = means3D.shape[0]
        owner = (means3D, means2D, sh, colors, opacities, scales, rotations, covariance)
        full = tuple(value if index == 1 or frozen.shape[0] == 0 else
                     frozen.detach() if value.shape[0] == 0 else
                     torch.cat((value, frozen.detach()), dim=0).contiguous()
                     for index, (value, frozen) in enumerate(zip(owner, frozen_inputs)))
        return _RasterizeGaussians.forward(ctx, *full, raster_settings)

    @staticmethod
    def backward(ctx, *grad_outputs):
        gradients = _RasterizeGaussians.backward(ctx, *grad_outputs)
        return (*gradients[:-1], None, None)


def rasterize_gaussians_with_frozen(owner_inputs, frozen_inputs, raster_settings):
    """Keep frozen splats in blending while returning gradients for the owner only."""
    if len(owner_inputs) != 8 or len(frozen_inputs) != 8:
        raise ValueError("owner and frozen attributes must have eight tensor entries")
    return _RasterizeOwnerGaussians.apply(*owner_inputs, frozen_inputs, raster_settings)

class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int 
    tanfovx : float
    tanfovy : float
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    debug : bool
    render_indices : torch.Tensor
    parent_indices : torch.Tensor
    interpolation_weights : torch.Tensor
    num_node_kids : torch.Tensor
    do_depth : bool
    do_alpha : bool = False
    do_visibility : bool = False
    source_visibility_indices: torch.Tensor = torch.Tensor([]).int()
    source_visibility_count: int = 0


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean 
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)
            
        return visible

    def forward(self, means3D, means2D, opacities, shs = None, colors_precomp = None, scales = None, rotations = None, cov3D_precomp = None):
        
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')
        
        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales, 
            rotations,
            cov3D_precomp,
            raster_settings, 
        )

