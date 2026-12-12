/*
 * Grouwdi-OBS-OptiFlowFG - small CUDA kernels that keep the motion checks on the GPU.
 *
 * Built to PTX text with clang (no CUDA toolkit needed) by gen-ptx.sh, then embedded
 * in the plugin as sc-kernels-ptx.h. The NVIDIA driver compiles the PTX for the GPU
 * when the plugin starts (cuModuleLoadData), so nothing extra ships with the plugin.
 *
 * The math matches the CPU versions in sc-flowmath.c exactly (sfm_downsample_raw,
 * sfm_count_changed); test/kernels_test.c checks that.
 *
 * Copyright (C) 2026 Grouwdi
 * Created by Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
/* no CUDA toolkit headers: the few attributes needed, as clang spells them */
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#include "sc-kernels-body.h"

#define TID_X (__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x())
#define TID_Y (__nvvm_read_ptx_sreg_ctaid_y() * __nvvm_read_ptx_sreg_ntid_y() + __nvvm_read_ptx_sreg_tid_y())

/* raw flow (int16 x, int16 y per vector) averaged into k x k cells */
extern "C" __global__ void sc_flow_reduce(const unsigned char *src, unsigned long long pitch, unsigned ow,
					  unsigned oh, unsigned k, unsigned char *dst, unsigned owa, unsigned oha)
{
	unsigned xa = TID_X, ya = TID_Y;
	if (xa < owa && ya < oha)
		sck_reduce_cell(src, (unsigned long long)pitch, ow, oh, k, dst, owa, xa, ya);
}

/* pixels whose gray value moved by at least min_delta, added into *count */
extern "C" __global__ void sc_gray_changed(const unsigned char *a, const unsigned char *b, unsigned long long pitch,
					   unsigned w, unsigned h, int min_delta, unsigned *count)
{
	unsigned seg = TID_X, y = TID_Y;
	if (y >= h || seg * SCK_SEG >= w)
		return;
	unsigned n = sck_count_segment(a, b, (unsigned long long)pitch, w, y, seg, min_delta);
	if (n)
		__nvvm_atom_add_gen_i((int *)count, (int)n);
}
