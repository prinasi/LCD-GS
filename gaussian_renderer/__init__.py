#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact george.drettakis@inria.fr
#

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh


def normalize_chromaticity(weights, eps=1e-6):
    """Normalize nonnegative RGB weights. At zero mass the color is neutral."""
    mass = weights.sum(dim=1, keepdim=True)
    positive = mass > 0
    safe_mass = torch.where(positive, mass, eps)
    return torch.where(positive, weights, eps / 3) / safe_mass


def apply_chroma_gains(chromaticity: torch.Tensor, gains: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Chromaticity edit chi' = (w * chi) / sum_c(w_c * chi_c).

    chromaticity: (N, 3) normalized chromaticity chi_n(v); gains: (3,) positive channel gains w.
    The result again sums to one per primitive, so multiplying by L_n keeps the RGB sum.
    """
    weighted = chromaticity * gains.view(1, 3)
    return normalize_chromaticity(weighted, eps)


def render(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor, iteration=None, scaling_modifier: float = 1.0, override_color: torch.Tensor = None,
           chroma_gains: torch.Tensor = None, preserve_rgb_sum: bool = True, luminance_only: bool = False):
    """chroma_gains: optional (3,) linear-RGB channel gains w applied after SH evaluation.
    preserve_rgb_sum=True renormalizes the chromaticity (c' = L * chi', RGB sum L kept; LCD-GS only);
    False applies plain gain white balance c' = w * c."""
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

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
        antialiasing=False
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
    if override_color is None:
        directions = torch.nn.functional.normalize(pc.get_xyz - viewpoint_camera.camera_center, dim=1)
        if not luminance_only:
            shs_view = pc.get_features.transpose(1, 2)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, directions)
        if pc.uses_luminance:
            luminance = pc.luminance(directions)
            if luminance_only:
                colors_precomp = (luminance / 3).expand(-1, 3).contiguous()
            else:
                colors = (sh2rgb + 0.5).clamp_min(0)
                if pc.chroma_norm == "paper":
                    colors = colors / (colors.sum(dim=1, keepdim=True) + 1e-6)
                else:
                    colors = normalize_chromaticity(colors)
                if chroma_gains is not None and preserve_rgb_sum:
                    colors = apply_chroma_gains(colors, chroma_gains)
                colors_precomp = colors * luminance
        else:
            if luminance_only:
                raise ValueError("Luminance-only rendering requires the lcdgs representation")
            if chroma_gains is not None and preserve_rgb_sum:
                raise ValueError("RGB-sum-preserving chromaticity edit requires the lcdgs representation")
            colors_precomp = pc.color_activation(sh2rgb + 0.5)
        if chroma_gains is not None and not preserve_rgb_sum:
            colors_precomp = colors_precomp * chroma_gains.view(1, 3)
    else:
        colors_precomp = override_color
    
    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    image, radii, _ = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=None,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp)
    
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": image,
            "viewspace_points": screenspace_points,
            "visibility_filter": radii > 0,
            "radii": radii}

