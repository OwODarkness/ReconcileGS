/*
 * Copyright (C) 2024, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#pragma once
#include <cstdio>
#include <cstddef>
#include <tuple>
#include <string>
#include <cstdint>

struct CUstream_st;

class SizeSelectionWorkspace
{
public:
	 explicit SizeSelectionWorkspace(int capacity = 0);
	 ~SizeSelectionWorkspace();
	 SizeSelectionWorkspace(const SizeSelectionWorkspace&) = delete;
	 SizeSelectionWorkspace& operator=(const SizeSelectionWorkspace&) = delete;

	 int expandToSize(
		 int N,
		 float target_size,
		 int* nodes,
		 float* boxes,
		 float* viewpoint,
		 float x, float y, float z,
		 int* render_indices,
		 int* node_markers,
		 int* parent_indices,
		 int* nodes_for_render_indices);

	 int capacity() const;

private:
	 void ensureCapacity(int N);
	 struct Impl;
	 Impl* impl_ = nullptr;
};

void BuildSubtreeOwnersCUDA(
	int node_count,
	const int* nodes,
	int candidate_count,
	const int* candidate_ids,
	int* candidate_markers,
	int* owner_by_node,
	CUstream_st* stream);

class Switching
{
public:

	static int expandToTarget(
		int N,
		int target,
		int* nodes,
		int* render_indices
	);

	static int expandToSize(
		int N,
		float target_size,
		int* nodes,
		float* boxes,
		float* viewpoint,
		float x, float y, float z,
		int* render_indices,
		int* node_markers,
		int* parent_indices = nullptr,
		int* nodes_for_render_indices=nullptr);

	static void getTsIndexed(
		int N,
		int* indices,
		float target_size,
		int* nodes,
		float* boxes,
		float vx, float vy, float vz,
		float x, float y, float z,
		float* ts,
		int* kids,
		void* stream
	);

	static void changeToSizeStep(
		float target_size,
		int N,
		int* node_indices,
		int* new_node_indices,
		int* nodes,
		float* boxes,
		float* viewpoint,
		float x, float y, float z,
		int* split,
		int* render_indices,
		int* parent_indices,
		int* nodes_of_render_indices,
		int* nodes_to_expand,
		float* debug,
		char*& scratchspace,
		size_t& scratchspacesize,
		int* NsrcI,
		int* NdstI,
		char* NdstC,
		int* numI,
		int maxN,
		int& add_success,
		int* new_N,
		int* new_R,
		int* need_expansion,
		void* maintenanceStream);

	static void markVisibleForAllViewpoints(
		float target_size,
		int* nodes,
		int num_nodes,
		float* boxes,
		float* viewpoints,
		int num_viewpoints,
		int* seen,
		float zx,
		float zy,
		float zz
	);
};
