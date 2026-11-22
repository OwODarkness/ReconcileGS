/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <math.h>
#include <torch/extension.h>
#include <cstdio>
#include <sstream>
#include <iostream>
#include <tuple>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"
#include <fstream>
#include <string>
#include <functional>

std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

template <typename T>
const T* optionalTensorData(const torch::Tensor& tensor, torch::Tensor& storage)
{
    if (tensor.numel() == 0)
        return nullptr;
    storage = tensor.contiguous();
    return storage.data_ptr<T>();
}

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA(
	const torch::Tensor& background,
	const torch::Tensor& indices,
	const torch::Tensor& parent_indices,
	const torch::Tensor& ts,
	const torch::Tensor& kids,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const bool prefiltered,
	const bool debug,
	const bool do_depth,
	const bool do_alpha,
	const bool do_visibility,
	const torch::Tensor& source_visibility_indices,
	const int source_visibility_count)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }
  
  const int P = indices.size(0) == 0 ? means3D.size(0) : indices.size(0);
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHANNELS, H, W}, 0.0, float_opts);
  torch::Tensor out_invdepth = torch::full({0, H, W}, 0.0, float_opts);
  float* out_invdepthptr = nullptr;
  if(do_depth)
  {
	out_invdepth = torch::full({1, H, W}, 0.0, float_opts).contiguous();
	out_invdepthptr = out_invdepth.data<float>();
  }
  torch::Tensor out_alpha = torch::full({0, H, W}, 0.0, float_opts);
  float* out_alphaptr = nullptr;
  if(do_alpha)
  {
	out_alpha = torch::full({1, H, W}, 0.0, float_opts).contiguous();
	out_alphaptr = out_alpha.data<float>();
  }
  torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  torch::Tensor contribution = torch::empty({0}, float_opts);
  float* contribution_ptr = nullptr;
  if (do_visibility)
  {
	contribution = torch::zeros({P}, float_opts);
	contribution_ptr = contribution.data_ptr<float>();
  }
  torch::Tensor source_visibility = torch::empty({0}, int_opts);
  uint32_t* source_visibility_ptr = nullptr;
  if (source_visibility_count > 0)
  {
	const int words = (source_visibility_count + 31) / 32;
	source_visibility = torch::zeros({words, H, W}, int_opts);
	source_visibility_ptr = reinterpret_cast<uint32_t*>(source_visibility.data_ptr<int>());
  }
  
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  torch::Tensor rects = torch::full({P, 2}, 0, means3D.options().dtype(torch::kInt32));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);
  
  int rendered = 0;
  if(P != 0)
  {
	  torch::Tensor indices_storage;
	  torch::Tensor parent_indices_storage;
	  torch::Tensor ts_storage;
	  torch::Tensor kids_storage;
	  torch::Tensor source_visibility_storage;
	  const int* indices_ptr = optionalTensorData<int>(indices, indices_storage);
	  const int* parent_indices_ptr = indices.numel() == 0
		  ? nullptr
		  : optionalTensorData<int>(parent_indices, parent_indices_storage);
	  const float* ts_ptr = indices.numel() == 0
		  ? nullptr
		  : optionalTensorData<float>(ts, ts_storage);
	  const int* kids_ptr = indices.numel() == 0
		  ? nullptr
		  : optionalTensorData<int>(kids, kids_storage);
	  const int* source_visibility_indices_ptr = source_visibility_count == 0
		  ? nullptr
		  : optionalTensorData<int>(source_visibility_indices, source_visibility_storage);

	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
      }

	  rendered = CudaRasterizer::Rasterizer::forward(
	    geomFunc,
		binningFunc,
		imgFunc,
	    P, degree, M,
		background.contiguous().data<float>(),
		W, H,
		indices_ptr,
		parent_indices_ptr,
		ts_ptr,
		kids_ptr,
		means3D.contiguous().data<float>(),
		sh.contiguous().data_ptr<float>(),
		colors.contiguous().data<float>(), 
		opacity.contiguous().data<float>(), 
		scales.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		cov3D_precomp.contiguous().data<float>(), 
		viewmatrix.contiguous().data<float>(), 
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
		tan_fovx,
		tan_fovy,
		prefiltered,
		out_color.contiguous().data<float>(),
		out_invdepthptr,
		radii.contiguous().data<int>(),
		rects.contiguous().data<int>(),
		nullptr,
		nullptr,
		debug,
		0,
		nullptr,
		nullptr,
		INFINITY,
		false,
		out_alphaptr,
		contribution_ptr,
		source_visibility_indices_ptr,
		source_visibility_ptr,
		source_visibility_count);
  }
	return std::make_tuple(rendered, out_color, radii, geomBuffer, binningBuffer,
		imgBuffer, out_invdepth, out_alpha, contribution, source_visibility);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
 RasterizeGaussiansBackwardPrefixCUDA(
 	const torch::Tensor& background,
	const torch::Tensor& indices,
	const torch::Tensor& parent_indices,
	const torch::Tensor& ts,
	const torch::Tensor& kids,
	const torch::Tensor& means3D,
	const torch::Tensor& radii,
    const torch::Tensor& colors,
	const torch::Tensor& opacities,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
    const torch::Tensor& dL_dout_color,
	const torch::Tensor& dL_dout_invdepth,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const bool debug, const int trainable_count)
{
  const int fullP = trainable_count < 0 ? means3D.size(0) : trainable_count;
  TORCH_CHECK(trainable_count >= -1 && fullP <= means3D.size(0), "invalid trainable prefix size");
  TORCH_CHECK(trainable_count < 0 || indices.numel() == 0, "prefix backward requires preselected, interpolated Gaussians");
  const int P = indices.size(0) == 0 ? means3D.size(0) : indices.size(0);
  const int H = dL_dout_color.size(1);
  const int W = dL_dout_color.size(2);
  
  int M = 0;
  if(sh.size(0) != 0)
  {	
	M = sh.size(1);
  }

  torch::Tensor dL_dmeans3D = torch::zeros({fullP, 3}, means3D.options());
  torch::Tensor dL_dmeans2D = torch::zeros({fullP, 3}, means3D.options());
  torch::Tensor dL_dcolors = torch::zeros({fullP, NUM_CHANNELS}, means3D.options());
  torch::Tensor dL_dconic = torch::zeros({fullP, 2, 2}, means3D.options());
  torch::Tensor dL_dopacity = torch::zeros({fullP, 1}, means3D.options());
  torch::Tensor dL_dcov3D = torch::zeros({fullP, 6}, means3D.options());
  torch::Tensor dL_dsh = torch::zeros({fullP, M, 3}, means3D.options());
  torch::Tensor dL_dscales = torch::zeros({fullP, 3}, means3D.options());
  torch::Tensor dL_drotations = torch::zeros({fullP, 4}, means3D.options());
  torch::Tensor dL_dinvdepths = torch::zeros({0, 1}, means3D.options());
  
  float* dL_dinvdepthsptr = nullptr;
  float* dL_dout_invdepthptr = nullptr;
  if(dL_dout_invdepth.size(0) != 0)
  {
	dL_dinvdepths = torch::zeros({fullP, 1}, means3D.options());
	dL_dinvdepths = dL_dinvdepths.contiguous();
	dL_dinvdepthsptr = dL_dinvdepths.data<float>();
	dL_dout_invdepthptr = dL_dout_invdepth.data<float>();
  }

  if(P != 0)
	  {
	  torch::Tensor indices_storage;
	  torch::Tensor parent_indices_storage;
	  torch::Tensor ts_storage;
	  torch::Tensor kids_storage;
	  const int* indices_ptr = optionalTensorData<int>(indices, indices_storage);
	  const int* parent_indices_ptr = indices.numel() == 0
		  ? nullptr
		  : optionalTensorData<int>(parent_indices, parent_indices_storage);
	  const float* ts_ptr = indices.numel() == 0
		  ? nullptr
		  : optionalTensorData<float>(ts, ts_storage);
	  const int* kids_ptr = indices.numel() == 0
		  ? nullptr
		  : optionalTensorData<int>(kids, kids_storage);

	  CudaRasterizer::Rasterizer::backward(P, degree, M, R,
	  background.contiguous().data<float>(),
	  W, H, 
	  indices_ptr,
	  parent_indices_ptr,
	  ts_ptr,
	  kids_ptr,
	  means3D.contiguous().data<float>(),
	  sh.contiguous().data<float>(),
	  colors.contiguous().data<float>(),
	  opacities.contiguous().data<float>(),
	  scales.data_ptr<float>(),
	  scale_modifier,
	  rotations.data_ptr<float>(),
	  cov3D_precomp.contiguous().data<float>(),
	  viewmatrix.contiguous().data<float>(),
	  projmatrix.contiguous().data<float>(),
	  campos.contiguous().data<float>(),
	  tan_fovx,
	  tan_fovy,
	  radii.contiguous().data<int>(),
	  reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr()),
	  dL_dout_color.contiguous().data<float>(),
	  dL_dout_invdepthptr,
	  dL_dmeans2D.contiguous().data<float>(),
	  dL_dconic.contiguous().data<float>(),  
	  dL_dopacity.contiguous().data<float>(),
	  dL_dcolors.contiguous().data<float>(),
	  dL_dinvdepthsptr,
	  dL_dmeans3D.contiguous().data<float>(),
	  dL_dcov3D.contiguous().data<float>(),
	  dL_dsh.contiguous().data<float>(),
	  dL_dscales.contiguous().data<float>(),
	  dL_drotations.contiguous().data<float>(),
	  debug, trainable_count);
  }

  return std::make_tuple(dL_dmeans2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh, dL_dscales, dL_drotations);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
 RasterizeGaussiansBackwardCUDA(
	const torch::Tensor& background,
	const torch::Tensor& indices,
	const torch::Tensor& parent_indices,
	const torch::Tensor& ts,
	const torch::Tensor& kids,
	const torch::Tensor& means3D,
	const torch::Tensor& radii,
    const torch::Tensor& colors,
	const torch::Tensor& opacities,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
    const torch::Tensor& dL_dout_color,
	const torch::Tensor& dL_dout_invdepth,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const bool debug)
{
  return RasterizeGaussiansBackwardPrefixCUDA(
      background, indices, parent_indices, ts, kids, means3D, radii, colors,
      opacities, scales, rotations, scale_modifier, cov3D_precomp, viewmatrix,
      projmatrix, tan_fovx, tan_fovy, dL_dout_color, dL_dout_invdepth, sh, degree,
      campos, geomBuffer, R, binningBuffer, imageBuffer, debug, -1);
}
