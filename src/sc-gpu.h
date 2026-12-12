/*
 * Grouwdi-OBS-OptiFlowFG - NVIDIA optical flow on OBS's Direct3D 11 device (Windows).
 *
 * Loads nvcuda.dll and nvofapi64.dll at runtime (both ship with the NVIDIA
 * display driver), shares two OBS render targets with CUDA, and computes
 * forward + backward optical flow on the GPU's optical-flow hardware.
 *
 * Usage per OBS tick (graphics thread):
 *   sc_gpu_collect()  - wait for / read the oldest submitted job's results (with depth 1
 *                       that is last tick's, with depth 2 the one from two ticks ago)
 *   sc_gpu_commit()   - tell it whether that frame was new (becomes the reference)
 *   sc_gpu_submit()   - queue work for the frame rendered this tick
 *
 * Copyright (C) 2026 Grouwdi
 * Created by Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SC_THUMB_W 128
#define SC_THUMB_H 72
#define SC_MAX_FLOW_TARGETS 16
#define SC_GPU_MAX_DEPTH 2

enum sc_gpu_quality { SC_GPU_FAST = 0, SC_GPU_MEDIUM = 1, SC_GPU_SLOW = 2 };

struct sc_gpu;

struct sc_gpu_result {
	const uint8_t *thumb;     /* SC_THUMB_W x SC_THUMB_H, pitch SC_THUMB_W */
	bool has_flow;            /* false if there was no reference frame yet */
	const uint8_t *fwd;       /* raw flow, input = previous new frame, reference = this frame;
				     NULL when only the GPU-averaged flow came back (has_avg) */
	const uint8_t *bwd;       /* raw flow, input = this frame, reference = previous new frame */
	size_t flow_pitch;        /* bytes per row of fwd/bwd */
	uint32_t ow, oh;          /* flow grid size (vectors per row / column) */
	bool has_avg;             /* flow averaged on the GPU to the checks' grid (owa x oha, pitch owa*4) */
	const uint8_t *avg_fwd, *avg_bwd;
	bool has_changed;         /* changed-pixel count made on the GPU (false for the first frame) */
	uint32_t changed;
	const uint8_t *gray_cur;  /* this frame's gray image, flow_w x flow_h, pitch flow_w;
				     NULL when the GPU counted the changes and calibration is done */
	bool has_gray;            /* gray_prev valid (only when requested in submit) */
	const uint8_t *gray_prev; /* reference frame's gray image */
	double wait_ms;           /* time spent waiting for the GPU in collect */
	const uint8_t *cost;      /* NVIDIA's matching cost for fwd, one byte per vector (pitch ow), or NULL */
	bool was_ready;           /* the work had already finished when collect was called */

	/* GPU time of this frame's steps, from CUDA timestamps (has_times false if unavailable):
	 * before the optical flow (waiting for OBS's drawing, copies, change count), the
	 * optical flow engine itself, and after it (flow into the textures, averaging, copies) */
	bool has_times;
	double t_pre_ms, t_engine_ms, t_post_ms;
};

/* Why sc_gpu_create failed, so the filter can tell the user in plain words. */
enum sc_gpu_fail {
	SC_GPU_FAIL_OTHER = 0,
	SC_GPU_FAIL_NOT_NVIDIA = 1, /* OBS renders on a non-NVIDIA GPU */
	SC_GPU_FAIL_NO_OF = 2,      /* NVIDIA GPU, but no usable optical flow engine or driver too old */
};

/*
 * d3d11_device: ID3D11Device* from gs_get_device_obj().
 * gray_tex: ID3D11Texture2D* of a GS_R8 render target, flow_w x flow_h.
 * thumb_tex: ID3D11Texture2D* of a GS_R8 render target, SC_THUMB_W x SC_THUMB_H.
 * grid: pixels per flow vector, 4 (all GPUs), 2 or 1 (Ampere and newer). If the GPU
 * can't do the finer grid it uses 4; sc_gpu_grid() says which one is in use.
 * On failure returns NULL, writes a readable reason into err and the kind of
 * failure into *why (may be NULL). For SC_GPU_FAIL_NOT_NVIDIA, err holds the
 * adapter's name.
 */
struct sc_gpu *sc_gpu_create(void *d3d11_device, void *gray_tex, void *thumb_tex, uint32_t flow_w, uint32_t flow_h,
			     uint32_t grid, enum sc_gpu_quality q, char *err, size_t err_len, enum sc_gpu_fail *why);
void sc_gpu_destroy(struct sc_gpu *g);

/*
 * Optional, after create: register the filter's raw flow textures (GS_RG16 =
 * DXGI R16G16_UNORM, ow x oh, not dynamic) so flow can be copied into them on the GPU.
 * tex01/tex10 are ID3D11Texture2D* arrays of n entries. Returns false if CUDA refuses;
 * the filter then uploads flow from the CPU copy instead.
 */
bool sc_gpu_set_flow_targets(struct sc_gpu *g, void *const *tex01, void *const *tex10, int n);

/*
 * Optional, after create: run the motion checks' heavy parts on the GPU. Repeat detection
 * (pixels changed by at least min_delta) and averaging the flow k x k to owa x oha (k > 1)
 * then happen there, and only their small results come back to the CPU. Runs a self-test;
 * returns false (and the filter keeps everything on the CPU) if the driver or GPU can't.
 */
bool sc_gpu_enable_checks(struct sc_gpu *g, uint32_t k, uint32_t owa, uint32_t oha, int min_delta);
bool sc_gpu_checks_on(const struct sc_gpu *g);

/* Queue copies of the two render targets and, if a reference exists, both flows.
 * flow_target: index of the registered flow texture pair to fill on the GPU, or -1. */
bool sc_gpu_submit(struct sc_gpu *g, bool want_gray, int flow_target);

/* Wait for the oldest submitted job and expose its results (valid until that job is
 * submitted again: the next submit with depth 1, the one after with depth 2). */
bool sc_gpu_collect(struct sc_gpu *g, struct sc_gpu_result *r);

/* After collect: was that frame new content? New frames become the next reference. */
void sc_gpu_commit(struct sc_gpu *g, bool was_new);

/* Forget the reference frame (after a reset). */
void sc_gpu_drop_reference(struct sc_gpu *g);

/* How many jobs may be queued before collect: 1 (collect every next tick) or 2 (one tick
 * more for the GPU; every frame is then compared with the frame before it). Only while
 * nothing is in flight. Returns the depth in use: 1 if the driver lacks CUDA events. */
int sc_gpu_set_depth(struct sc_gpu *g, int depth);

/* On-demand motion ("Fill missing frames only"): every frame is only copied (cheap) on one
 * stream; a frame later the caller decides, from the copy, whether it is new and needs
 * motion (a new frame right after repeats), and only then is the optical flow queued, on a
 * second stream. Flow jobs are collected with sc_gpu_collect, depth ticks later.
 * Per tick: sc_gpu_od_copy_collect + sc_gpu_od_decide for last tick's copy, then
 * sc_gpu_od_copy for this tick's frame. Switch only while nothing is queued. */
struct sc_gpu_copy_result {
	double wait_ms;
	bool was_ready;
	const uint8_t *thumb;    /* SC_THUMB_W x SC_THUMB_H */
	const uint8_t *gray_cur; /* the frame's gray image (if copied to the CPU) */
	bool has_changed;        /* the GPU counted the changed pixels */
	uint32_t changed;
	bool has_times;
	double t_copy_ms;        /* GPU time of the copy step */
};
bool sc_gpu_od_enable(struct sc_gpu *g, bool on); /* returns whether it is on (needs CUDA events) */
bool sc_gpu_od_active(const struct sc_gpu *g);
int sc_gpu_od_copy(struct sc_gpu *g, bool want_gray); /* copy job id, -1 on error */
bool sc_gpu_od_copy_collect(struct sc_gpu *g, int id, struct sc_gpu_copy_result *r);
/* is_new: the copied frame becomes the reference for later motion. run_flow: queue the
 * optical flow between the reference (before this frame) and this frame, into flow_target.
 * Returns 1 if a flow job was queued, 0 if not (not asked, or no reference yet), -1 on a
 * GPU error. */
int sc_gpu_od_decide(struct sc_gpu *g, int id, bool is_new, bool run_flow, bool want_gray, int flow_target);
void sc_gpu_od_reset(struct sc_gpu *g);
int sc_gpu_depth(const struct sc_gpu *g);
int sc_gpu_inflight(const struct sc_gpu *g);

/* For the next sc_gpu_create: both directions from one call (needs a driver with optical
 * flow API 5.0; otherwise two calls are used) and temporal hints with it. Default: both on. */
void sc_gpu_prefer(bool both, bool hints);
/* How the flow is computed in this session, for the log. */
const char *sc_gpu_flow_mode(const struct sc_gpu *g);

/* Hand each submit's work to the GPU right away (default on); see sc_gpu_submit. */
void sc_gpu_set_flush(struct sc_gpu *g, bool on);

const char *sc_gpu_error(const struct sc_gpu *g);

/* Flow vector grid in use (1, 2 or 4 pixels), and whether a finer one was refused. */
uint32_t sc_gpu_grid(const struct sc_gpu *g);
bool sc_gpu_grid_fallback(const struct sc_gpu *g);

#ifdef __cplusplus
}
#endif
