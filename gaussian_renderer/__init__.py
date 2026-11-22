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

import math

import torch

import diff_gaussian_rasterization as _hierarchy_rasterizer
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

_required_rasterizer_fields = {
    "do_visibility", "source_visibility_indices", "source_visibility_count",
}
_missing_rasterizer_fields = _required_rasterizer_fields.difference(
    GaussianRasterizationSettings._fields
)
if _missing_rasterizer_fields:
    raise ImportError(
        "Incompatible diff_gaussian_rasterization loaded from "
        f"{GaussianRasterizationSettings.__module__}: missing settings "
        f"{sorted(_missing_rasterizer_fields)}. Rebuild the bundled hierarchy-rasterizer."
    )

from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

def render(
        viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0,
        override_color = None, indices = None, use_trained_exp=False,
        composite_contexts=None, gaussian_opacity_weight=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    render_indices = torch.empty(0).int().cuda()
    parent_indices = torch.empty(0).int().cuda()
    interpolation_weights = torch.empty(0).float().cuda()
    num_siblings = torch.empty(0).int().cuda()

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        do_depth=True,
        render_indices=render_indices,
        parent_indices=parent_indices,
        interpolation_weights=interpolation_weights,
        num_node_kids=num_siblings
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity
    if gaussian_opacity_weight is not None:
        opacity = opacity * torch.as_tensor(
            gaussian_opacity_weight, device=opacity.device, dtype=opacity.dtype
        ).reshape(-1, 1).detach()

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    owner_count = int(means3D.shape[0])
    owner_indices = (torch.arange(owner_count, device=means3D.device)
                     if indices is None else indices.to(device=means3D.device, dtype=torch.long))
    context_count = 0
    if composite_contexts:
        if override_color is not None:
            raise ValueError("composite context requires renderer-evaluated SH colors")
        means_parts = [means3D]
        opacity_parts = [opacity]
        screen_parts = [means2D]
        scale_parts = [] if scales is None else [scales]
        rotation_parts = [] if rotations is None else [rotations]
        covariance_parts = [] if cov3D_precomp is None else [cov3D_precomp]
        sh_parts = [] if shs is None else [shs]
        color_parts = [] if colors_precomp is None else [colors_precomp]
        for context, opacity_weight in composite_contexts:
            context_xyz = context.get_xyz.detach()
            count = int(context_xyz.shape[0])
            if count == 0:
                continue
            context_opacity = context.get_opacity.detach()
            weight = torch.as_tensor(
                opacity_weight, device=context_opacity.device, dtype=context_opacity.dtype
            ).reshape(-1, 1).detach()
            if weight.shape[0] == 1:
                weight = weight.expand(count, 1)
            if weight.shape[0] != count:
                raise ValueError("context opacity weights must have one row per Gaussian")
            means_parts.append(context_xyz)
            opacity_parts.append(context_opacity * weight)
            screen_parts.append(torch.zeros_like(context_xyz, requires_grad=False))
            if cov3D_precomp is None:
                scale_parts.append(context.get_scaling.detach())
                rotation_parts.append(context.get_rotation.detach())
            else:
                covariance_parts.append(context.get_covariance(scaling_modifier).detach())
            context_features = context.get_features.detach()
            if pipe.convert_SHs_python:
                context_sh = context_features.transpose(1, 2).reshape(
                    -1, 3, (context.max_sh_degree + 1) ** 2
                )
                direction = context_xyz - viewpoint_camera.camera_center.repeat(count, 1)
                direction = direction / direction.norm(dim=1, keepdim=True).clamp_min(1e-8)
                context_rgb = torch.clamp_min(
                    eval_sh(context.active_sh_degree, context_sh, direction) + 0.5, 0.0
                )
                color_parts.append(context_rgb)
            else:
                sh_parts.append(context_features)
            context_count += count
        means3D = torch.cat(means_parts, dim=0).contiguous()
        opacity = torch.cat(opacity_parts, dim=0).contiguous()
        means2D = torch.cat(screen_parts, dim=0).contiguous()
        if scales is None:
            cov3D_precomp = torch.cat(covariance_parts, dim=0).contiguous()
        else:
            scales = torch.cat(scale_parts, dim=0).contiguous()
            rotations = torch.cat(rotation_parts, dim=0).contiguous()
        if shs is None:
            colors_precomp = torch.cat(color_parts, dim=0).contiguous()
        else:
            shs = torch.cat(sh_parts, dim=0).contiguous()

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    
    if indices is not None:
        all_means3D = means3D
        means3D = all_means3D[indices].contiguous()
        owner_means2D = means2D[indices].contiguous()
        if composite_contexts:
            context_start = owner_count
            means2D = torch.cat((owner_means2D, means2D[context_start:]), dim=0).contiguous()
            means3D = torch.cat((means3D, all_means3D[context_start:]), dim=0).contiguous()
            indices_full = torch.cat((indices.long(), torch.arange(owner_count, owner_count + context_count, device=indices.device)))
            opacity = opacity[indices_full].contiguous()
            if shs is not None:
                shs = shs[indices_full].contiguous()
            if colors_precomp is not None:
                colors_precomp = colors_precomp[indices_full].contiguous()
            if scales is not None:
                scales = scales[indices_full].contiguous()
                rotations = rotations[indices_full].contiguous()
            if cov3D_precomp is not None:
                cov3D_precomp = cov3D_precomp[indices_full].contiguous()
        else:
            means2D = owner_means2D
            opacity = opacity[indices].contiguous()
            if shs is not None:
                shs = shs[indices].contiguous()
            if colors_precomp is not None:
                colors_precomp = colors_precomp[indices].contiguous()
            if scales is not None:
                scales = scales[indices].contiguous()
                rotations = rotations[indices].contiguous()
            if cov3D_precomp is not None:
                cov3D_precomp = cov3D_precomp[indices].contiguous()

    rendered_image, radii, depth_image, _, _, _ = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3,   None, None]
    rendered_image = rendered_image.clamp(0, 1)

    owner_radii = radii[:len(owner_indices)]
    subfilter = owner_radii > 0
    if indices is not None:
        vis_filter = torch.zeros(pc._xyz.size(0), dtype=bool, device="cuda")
        vis_filter[owner_indices[subfilter]] = True
    else:
        vis_filter = subfilter

    return {
        "render": rendered_image,
        "depth": depth_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": vis_filter.nonzero().flatten(),
        "radii": owner_radii[subfilter],
    }


def render_post(
        viewpoint_camera, 
        pc : GaussianModel, 
        pipe, 
        bg_color : torch.Tensor, 
        scaling_modifier = 1.0,
        override_color = None,
        render_indices = torch.Tensor([]).int(),
        parent_indices = torch.Tensor([]).int(),
        interpolation_weights = torch.Tensor([]).float(),
        num_node_kids = torch.Tensor([]).int(),
        interp_python = True,
        use_trained_exp = False,
        append_skybox = False,
        compact_attributes = True,
        return_visibility = False,
        source_visibility_gaussian_ids = None,
        merger_chunk_centers = None,
        merger_chunk_id = None,
        merger_root_source_id = 0,
        composite_contexts = None,
        gaussian_opacity_weight = None,
        hierarchy_cut = False):
    """
    Render the scene from a hierarchy.  
    
    Background tensor (bg_color) must be on GPU!
    """
 
    has_selection = render_indices.numel() > 0 or hierarchy_cut
    direct_selected = compact_attributes and has_selection and not interp_python
    compact_interp = (
        compact_attributes and has_selection and interp_python
        and not pipe.compute_cov3D_python and not pipe.convert_SHs_python
        and override_color is None
    )
    selected_inds = None
    if compact_interp:
        num_selected = render_indices.numel()
        render_ids = render_indices.long()
        parent_ids = parent_indices[:num_selected].long()
        if pc.skybox_points > 0:
            skybox_ids = torch.arange(
                pc._xyz.size(0) - pc.skybox_points, pc._xyz.size(0),
                device=render_ids.device, dtype=torch.long,
            )
        else:
            skybox_ids = render_ids.new_empty((0,))
        selected_inds = torch.cat((render_ids, parent_ids, skybox_ids))
        render_indices = torch.arange(num_selected, device=render_ids.device, dtype=torch.int32)
        parent_indices = torch.arange(
            num_selected, 2 * num_selected, device=render_ids.device, dtype=torch.int32
        )
        selected_xyz = pc._xyz[selected_inds]
        screenspace_points = torch.zeros(
            (num_selected + pc.skybox_points, 3),
            dtype=selected_xyz.dtype, device=selected_xyz.device, requires_grad=True,
        ) + 0
    elif direct_selected or compact_interp:
        selected_inds = render_indices.long()
        if append_skybox and pc.skybox_points > 0:
            skybox_inds = torch.arange(
                pc._xyz.size(0) - pc.skybox_points, pc._xyz.size(0),
                device=selected_inds.device, dtype=torch.long,
            )
            selected_inds = torch.cat((selected_inds, skybox_inds))
        selected_xyz = pc._xyz[selected_inds]
        screenspace_points = torch.zeros_like(selected_xyz, requires_grad=True) + 0
    else:
        selected_xyz = pc.get_xyz
        screenspace_points = torch.zeros_like(selected_xyz, requires_grad=True) + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    means3D = selected_xyz
    means2D = screenspace_points
    if merger_chunk_centers is not None:
        if merger_chunk_id is None:
            raise ValueError("merger_chunk_id is required with merger_chunk_centers")
        source_rows = (
            selected_inds if selected_inds is not None else
            torch.arange(pc._xyz.shape[0], device=pc._xyz.device)
        )
        root_rows = source_rows == int(merger_root_source_id)
        if root_rows.any():
            center = torch.as_tensor(
                merger_chunk_centers, device=selected_xyz.device,
                dtype=selected_xyz.dtype,
            )[int(merger_chunk_id)]
            selected_xyz = torch.where(root_rows[:, None], center[None, :], selected_xyz)
            means3D = selected_xyz
    opacity = (pc.opacity_activation(pc._opacity[selected_inds])
               if selected_inds is not None else pc.get_opacity)
    if gaussian_opacity_weight is not None:
        owner_weights = torch.as_tensor(
            gaussian_opacity_weight, device=opacity.device, dtype=opacity.dtype,
        ).reshape(-1, 1)
        if selected_inds is not None:
            owner_weights = owner_weights.index_select(0, selected_inds.long())
        if owner_weights.shape != opacity.shape:
            raise ValueError(
                "gaussian_opacity_weight must have one row per rendered source Gaussian"
            )
        opacity = opacity * owner_weights
    if merger_chunk_centers is not None:
        from joint_training import merger_taper_weights
        owner_count = pc._xyz.shape[0] - int(pc.skybox_points)
        source_indices = (
            selected_inds if selected_inds is not None else
            torch.arange(pc._xyz.shape[0], device=pc._xyz.device)
        )
        owner_rows = source_indices < owner_count
        weights = torch.ones_like(opacity)
        weights[owner_rows] = merger_taper_weights(
            pc._xyz[source_indices[owner_rows]], merger_chunk_id,
            merger_chunk_centers, straight_through=True,
        )
        opacity = opacity * weights

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        if selected_inds is not None:
            cov3D_precomp = pc.covariance_activation(
                pc.scaling_activation(pc._scaling[selected_inds]),
                scaling_modifier, pc._rotation[selected_inds],
            )
        else:
            cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = (pc.scaling_activation(pc._scaling[selected_inds])
                  if selected_inds is not None else pc.get_scaling)
        rotations = (pc.rotation_activation(pc._rotation[selected_inds])
                     if selected_inds is not None else pc.get_rotation)

    shs = None
    colors_precomp = None
    if override_color is None:
        features = (torch.cat((pc._features_dc[selected_inds],
                               pc._features_rest[selected_inds]), dim=1)
                    if selected_inds is not None else pc.get_features)
        if pipe.convert_SHs_python:
            shs_view = features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = means3D - viewpoint_camera.camera_center.unsqueeze(0)
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = features
    else:
        colors_precomp = (override_color[selected_inds]
                          if direct_selected and override_color.shape[0] == pc._xyz.shape[0]
                          else override_color)

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
        
    if render_indices.size(0) != 0 and not direct_selected:
        render_inds = render_indices.long()
        if interp_python:
            num_entries = render_indices.size(0)

            interps = interpolation_weights[:num_entries]
            interps = interps.unsqueeze(1)
            interps_inv = 1.0 - interps
            parent_inds = parent_indices[:num_entries].long()

            means3D_base = (interps * means3D[render_inds] + interps_inv * means3D[parent_inds]).contiguous()
            shs_base = (interps.unsqueeze(2) * shs[render_inds] + interps_inv.unsqueeze(2) * shs[parent_inds]).contiguous()

            if cov3D_precomp is None:
                scales_base = (interps * scales[render_inds] + interps_inv * scales[parent_inds]).contiguous()
                parents = rotations[parent_inds]
                rots = rotations[render_inds]
                dots = torch.bmm(rots.unsqueeze(1), parents.unsqueeze(2)).flatten()
                parents[dots < 0] *= -1
                rotations_base = ((interps * rots) + interps_inv * parents).contiguous()
            else:
                scales_for_cov = pc.scaling_activation(pc._scaling)
                rotations_for_cov = pc.rotation_activation(pc._rotation)
                scales_base = (
                    interps * scales_for_cov[render_inds]
                    + interps_inv * scales_for_cov[parent_inds]
                ).contiguous()
                parents = rotations_for_cov[parent_inds]
                rots = rotations_for_cov[render_inds]
                dots = torch.bmm(rots.unsqueeze(1), parents.unsqueeze(2)).flatten()
                parents[dots < 0] *= -1
                rotations_base = ((interps * rots) + interps_inv * parents).contiguous()
                cov3D_base = pc.covariance_activation(
                    scales_base, scaling_modifier, rotations_base,
                )
            
            opacity_base = (interps * opacity[render_inds] + interps_inv * opacity[parent_inds]).contiguous()

            if pc.skybox_points == 0:
                skybox_inds = torch.Tensor([]).long()
            elif compact_interp:
                skybox_inds = torch.arange(
                    2 * num_entries, 2 * num_entries + pc.skybox_points,
                    device=render_inds.device, dtype=torch.long,
                )
            else:
                skybox_inds = torch.arange(
                    pc._xyz.size(0) - pc.skybox_points, pc._xyz.size(0),
                    device="cuda", dtype=torch.long,
                )

            means3D = torch.cat((means3D_base, means3D[skybox_inds])).contiguous()  
            shs = torch.cat((shs_base, shs[skybox_inds])).contiguous() 
            opacity = torch.cat((opacity_base, opacity[skybox_inds])).contiguous()  
            means2D = means2D[:(num_entries + pc.skybox_points)].contiguous()     
            if cov3D_precomp is None:
                rotations = torch.cat((rotations_base, rotations[skybox_inds])).contiguous()
                scales = torch.cat((scales_base, scales[skybox_inds])).contiguous()
            else:
                cov3D_precomp = torch.cat((cov3D_base, cov3D_precomp[skybox_inds])).contiguous()

            interpolation_weights = interpolation_weights.clone().detach()
            interpolation_weights[num_entries:num_entries+pc.skybox_points] = 1.0 
            num_node_kids[num_entries:num_entries+pc.skybox_points] = 1 
        
        else:
            num_entries = render_indices.size(0)
            if append_skybox and pc.skybox_points > 0:
                skybox_inds = torch.arange(
                    pc._xyz.size(0) - pc.skybox_points,
                    pc._xyz.size(0),
                    device=render_inds.device,
                    dtype=torch.long,
                )
            else:
                skybox_inds = render_inds.new_empty((0,))

            def gather_with_skybox(value):
                selected = value[render_inds]
                if skybox_inds.numel() > 0:
                    selected = torch.cat((selected, value[skybox_inds]), dim=0)
                return selected.contiguous()

            means3D = gather_with_skybox(means3D)
            opacity = gather_with_skybox(opacity)
            if append_skybox:
                means2D = means2D[:num_entries + skybox_inds.numel()].contiguous()
            else:
                means2D = means2D[render_inds].contiguous()
            if cov3D_precomp is None:
                scales = gather_with_skybox(scales)
                rotations = gather_with_skybox(rotations)
            else:
                cov3D_precomp = gather_with_skybox(cov3D_precomp)
            if shs is not None:
                shs = gather_with_skybox(shs)
            if colors_precomp is not None:
                colors_precomp = gather_with_skybox(colors_precomp)

        render_indices = torch.Tensor([]).int()
        parent_indices = torch.Tensor([]).int()
        # The selected hierarchy entries have already been interpolated into
        # means3D/scales/rotations; do not ask the rasterizer to interpolate
        # them a second time after the index list has been cleared.
        interpolation_weights = torch.empty(
            0, dtype=torch.float32, device=means3D.device
        )
        num_node_kids = torch.empty(
            0, dtype=torch.int32, device=means3D.device
        )
    elif direct_selected:
        render_indices = torch.empty(0, dtype=torch.int32, device=means3D.device)
        parent_indices = torch.empty(0, dtype=torch.int32, device=means3D.device)
        interpolation_weights = torch.empty(0, dtype=torch.float32, device=means3D.device)
        num_node_kids = torch.empty(0, dtype=torch.int32, device=means3D.device)
        
    if composite_contexts:
        if override_color is not None:
            raise ValueError("composite context requires renderer-evaluated SH colors")
        means_parts = [means3D]
        opacity_parts = [opacity]
        screen_parts = [means2D]
        scale_parts = [] if scales is None else [scales]
        rotation_parts = [] if rotations is None else [rotations]
        covariance_parts = [] if cov3D_precomp is None else [cov3D_precomp]
        sh_parts = [] if shs is None else [shs]
        color_parts = [] if colors_precomp is None else [colors_precomp]
        for context, opacity_weight in composite_contexts:
            context_xyz = context.get_xyz.detach()
            count = context_xyz.shape[0]
            if count == 0:
                continue
            context_opacity = context.get_opacity.detach()
            weight = torch.as_tensor(
                opacity_weight, device=context_xyz.device,
                dtype=context_opacity.dtype,
            ).reshape(-1, 1).detach()
            if weight.shape[0] == 1:
                weight = weight.expand(count, 1)
            if weight.shape[0] != count:
                raise ValueError("context opacity weights must have one row per Gaussian")
            means_parts.append(context_xyz)
            opacity_parts.append(context_opacity * weight)
            if not getattr(pipe, "frozen_context_backward", True):
                screen_parts.append(torch.zeros_like(context_xyz))
            if cov3D_precomp is None:
                scale_parts.append(context.get_scaling.detach())
                rotation_parts.append(context.get_rotation.detach())
            else:
                covariance_parts.append(context.get_covariance(scaling_modifier).detach())
            context_features = context.get_features.detach()
            if pipe.convert_SHs_python:
                context_sh = context_features.transpose(1, 2).reshape(
                    -1, 3, (context.max_sh_degree + 1) ** 2
                )
                direction = context_xyz - viewpoint_camera.camera_center.unsqueeze(0)
                direction = direction / direction.norm(dim=1, keepdim=True).clamp_min(1e-8)
                color_parts.append(torch.clamp_min(
                    eval_sh(context.active_sh_degree, context_sh, direction) + 0.5, 0.0,
                ))
            else:
                sh_parts.append(context_features)
        if getattr(pipe, "frozen_context_backward", True):
            empty = torch.empty(0, device=means3D.device)
            owner_inputs = tuple(value if value is not None else empty for value in
                                 (means3D, means2D, shs, colors_precomp, opacity,
                                  scales, rotations, cov3D_precomp))
            parts = (means_parts, screen_parts, sh_parts, color_parts, opacity_parts,
                     scale_parts, rotation_parts, covariance_parts)
            frozen_inputs = tuple(values[1] if len(values) == 2 else
                                  torch.cat(values[1:], dim=0).contiguous() if len(values) > 2 else
                                  empty for values in parts)
        else:
            means3D = torch.cat(means_parts, dim=0).contiguous()
            opacity = torch.cat(opacity_parts, dim=0).contiguous()
            means2D = torch.cat(screen_parts, dim=0).contiguous()
            if cov3D_precomp is None:
                scales = torch.cat(scale_parts, dim=0).contiguous()
                rotations = torch.cat(rotation_parts, dim=0).contiguous()
            else:
                cov3D_precomp = torch.cat(covariance_parts, dim=0).contiguous()
            if shs is not None:
                shs = torch.cat(sh_parts, dim=0).contiguous()
            if colors_precomp is not None:
                colors_precomp = torch.cat(color_parts, dim=0).contiguous()

    source_visibility_indices = torch.empty(0, dtype=torch.int32, device=means3D.device)
    source_visibility_count = 0
    if source_visibility_gaussian_ids is not None:
        if not direct_selected:
            raise ValueError("source-pixel visibility requires a direct selected-Gaussian render")
        target_ids = source_visibility_gaussian_ids.to(device=selected_inds.device, dtype=torch.long)
        point_ids = selected_inds.long()
        positions = torch.searchsorted(target_ids, point_ids)
        in_range = positions < target_ids.numel()
        matched = in_range & (target_ids[positions.clamp_max(target_ids.numel() - 1)] == point_ids)
        source_visibility_indices = torch.full(
            (point_ids.numel(),), -1, dtype=torch.int32, device=point_ids.device,
        )
        source_visibility_indices[matched] = positions[matched].to(torch.int32)
        source_visibility_count = int(target_ids.numel())

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        render_indices=render_indices,
        parent_indices=parent_indices,
        interpolation_weights=interpolation_weights,
        num_node_kids=num_node_kids,
        do_depth=False,
        do_alpha=False,
        do_visibility=return_visibility,
        source_visibility_indices=source_visibility_indices,
        source_visibility_count=source_visibility_count,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    if composite_contexts and getattr(pipe, "frozen_context_backward", True):
        outputs = _hierarchy_rasterizer.rasterize_gaussians_with_frozen(
            owner_inputs, frozen_inputs, raster_settings,
        )
    else:
        outputs = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)
    rendered_image, radii = outputs[:2]
    
    if hierarchy_cut and radii.shape[0] == 0:
        # The native zero-primitive path leaves its color buffer black.
        rendered_image = bg_color[:, None, None].expand(
            3, viewpoint_camera.image_height, viewpoint_camera.image_width,
        ) + means3D.sum() * 0.0

    if use_trained_exp and pc.pretrained_exposures:
        exposure = pc.pretrained_exposures[viewpoint_camera.image_name]
        rendered_image = (
            (rendered_image.permute(1, 2, 0) @ exposure[:, :3]).permute(2, 0, 1)
            + exposure[:, 3, None, None]
        )
    rendered_image = rendered_image.clamp(0, 1)
    
    vis_filter = radii > 0

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    result = {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : vis_filter,
            "radii": radii[vis_filter]}
    return result

def render_coarse(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, zfar=0.0, override_color = None, indices = None):
    """
    Render the scene for the coarse optimization. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    render_indices = torch.empty(0).int().cuda()
    parent_indices = torch.empty(0).int().cuda()
    interpolation_weights = torch.empty(0).float().cuda()
    num_siblings = torch.empty(0).int().cuda()

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=True,
        do_depth=False,
        render_indices=render_indices,
        parent_indices=parent_indices,
        interpolation_weights=interpolation_weights,
        num_node_kids=num_siblings
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    if indices is not None:
        means3D = means3D[indices].contiguous()
        means2D = means2D[indices].contiguous()
        shs = shs[indices].contiguous()
        opacity = opacity[indices].contiguous()
        scales = scales[indices].contiguous()
        rotations = rotations[indices].contiguous() 

    rendered_image, radii, _, _, _, _ = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)
    

    
    subfilter = radii > 0
    if indices is not None:
        vis_filter = torch.zeros(pc._xyz.size(0), dtype=bool, device="cuda")
        w = vis_filter[indices]
        w[subfilter] = True
        vis_filter[indices] = w
    else:
        vis_filter = subfilter

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : vis_filter,
            "radii": radii[subfilter]}
