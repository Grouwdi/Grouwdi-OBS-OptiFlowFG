/*
 * Grouwdi-OBS-OptiFlowFG - NVIDIA optical flow on OBS's Direct3D 11 device. See sc-gpu.h.
 *
 * CUDA declarations: FFmpeg nv-codec-headers (third_party/ffnvcodec), the same
 * ones OBS's own NVENC plugin uses. Optical flow: NVIDIA Optical Flow API 5.0
 * headers (third_party/nvof). Nothing is linked at build time; both DLLs are
 * part of the NVIDIA display driver and loaded with LoadLibrary.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#ifdef _WIN32

#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>

#include <ffnvcodec/dynlink_cuda.h>
#include <nvOpticalFlowCuda.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sc-gpu.h"
#include "sc-kernels-ptx.h"

/* ---------------- runtime-loaded CUDA driver functions ---------------- */

struct cuda_fns {
	tcuInit *cuInit;
	tcuD3D11GetDevice *cuD3D11GetDevice;
	tcuCtxCreate_v2 *cuCtxCreate;
	tcuCtxDestroy_v2 *cuCtxDestroy;
	tcuCtxPushCurrent_v2 *cuCtxPushCurrent;
	tcuCtxPopCurrent_v2 *cuCtxPopCurrent;
	tcuStreamCreate *cuStreamCreate;
	tcuStreamDestroy_v2 *cuStreamDestroy;
	tcuStreamSynchronize *cuStreamSynchronize;
	tcuGraphicsD3D11RegisterResource *cuGraphicsD3D11RegisterResource;
	tcuGraphicsUnregisterResource *cuGraphicsUnregisterResource;
	tcuGraphicsMapResources *cuGraphicsMapResources;
	tcuGraphicsUnmapResources *cuGraphicsUnmapResources;
	tcuGraphicsSubResourceGetMappedArray *cuGraphicsSubResourceGetMappedArray;
	tcuMemcpy2DAsync_v2 *cuMemcpy2DAsync;
	tcuMemHostAlloc *cuMemHostAlloc;
	tcuMemFreeHost *cuMemFreeHost;
	tcuGetErrorString *cuGetErrorString;
};

#define CUDA_SYM(field, name) {offsetof(struct cuda_fns, field), name}
static const struct {
	size_t offset;
	const char *name;
} cuda_syms[] = {
	/* export names as loaded by FFmpeg's dynlink_loader.h / OBS obs-nvenc */
	CUDA_SYM(cuInit, "cuInit"),
	CUDA_SYM(cuD3D11GetDevice, "cuD3D11GetDevice"),
	CUDA_SYM(cuCtxCreate, "cuCtxCreate_v2"),
	CUDA_SYM(cuCtxDestroy, "cuCtxDestroy_v2"),
	CUDA_SYM(cuCtxPushCurrent, "cuCtxPushCurrent_v2"),
	CUDA_SYM(cuCtxPopCurrent, "cuCtxPopCurrent_v2"),
	CUDA_SYM(cuStreamCreate, "cuStreamCreate"),
	CUDA_SYM(cuStreamDestroy, "cuStreamDestroy_v2"),
	CUDA_SYM(cuStreamSynchronize, "cuStreamSynchronize"),
	CUDA_SYM(cuGraphicsD3D11RegisterResource, "cuGraphicsD3D11RegisterResource"),
	CUDA_SYM(cuGraphicsUnregisterResource, "cuGraphicsUnregisterResource"),
	CUDA_SYM(cuGraphicsMapResources, "cuGraphicsMapResources"),
	CUDA_SYM(cuGraphicsUnmapResources, "cuGraphicsUnmapResources"),
	CUDA_SYM(cuGraphicsSubResourceGetMappedArray, "cuGraphicsSubResourceGetMappedArray"),
	CUDA_SYM(cuMemcpy2DAsync, "cuMemcpy2DAsync_v2"),
	CUDA_SYM(cuMemHostAlloc, "cuMemHostAlloc"),
	CUDA_SYM(cuMemFreeHost, "cuMemFreeHost"),
	CUDA_SYM(cuGetErrorString, "cuGetErrorString"),
};

/* optional: for the motion-check kernels (sc_gpu_enable_checks); a driver without
 * them just keeps the checks on the CPU */
struct cuda_kfns {
	tcuModuleLoadData *cuModuleLoadData;
	tcuModuleUnload *cuModuleUnload;
	tcuModuleGetFunction *cuModuleGetFunction;
	tcuLaunchKernel *cuLaunchKernel;
	tcuMemAlloc_v2 *cuMemAlloc;
	tcuMemFree_v2 *cuMemFree;
	tcuMemsetD8Async *cuMemsetD8Async;
	tcuMemsetD32Async *cuMemsetD32Async;
	tcuMemcpyDtoHAsync_v2 *cuMemcpyDtoHAsync;
};


#define CUDA_KSYM(field, name) {offsetof(struct cuda_kfns, field), name}
static const struct {
	size_t offset;
	const char *name;
} cuda_ksyms[] = {
	CUDA_KSYM(cuModuleLoadData, "cuModuleLoadData"),
	CUDA_KSYM(cuModuleUnload, "cuModuleUnload"),
	CUDA_KSYM(cuModuleGetFunction, "cuModuleGetFunction"),
	CUDA_KSYM(cuLaunchKernel, "cuLaunchKernel"),
	CUDA_KSYM(cuMemAlloc, "cuMemAlloc_v2"),
	CUDA_KSYM(cuMemFree, "cuMemFree_v2"),
	CUDA_KSYM(cuMemsetD8Async, "cuMemsetD8Async"),
	CUDA_KSYM(cuMemsetD32Async, "cuMemsetD32Async"),
	CUDA_KSYM(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2"),
};

typedef NV_OF_STATUS(NVOFAPI *PFN_NvOFAPICreateInstanceCuda)(uint32_t apiVer, NV_OF_CUDA_API_FUNCTION_LIST *list);

/* not in the ffnvcodec header; standard CUDA driver API */
typedef CUresult CUDAAPI tcuEventElapsedTime_t(float *ms, CUevent start, CUevent end);

enum { T_START, T_PRE, T_ENGINE, T_END, T_EVENTS };

struct sc_gpu_job {
	/* pinned host memory for this job's results */
	uint8_t *h_thumb, *h_fwd, *h_bwd, *h_gray[2], *h_cost;
	uint8_t *h_ared[2];
	uint32_t *h_count;
	CUevent ev; /* recorded after the job's work (NULL: wait for the whole stream) */
	CUevent t_ev[T_EVENTS]; /* timing events (NULL if unavailable) */
	bool timed;             /* all timing events were recorded for this job */

	bool submitted, sub_flow, sub_gray;
	int sub_cur, sub_ref;
	bool sub_gray_host; /* this frame's gray was copied to the CPU */
	bool sub_full_flow; /* full flow was copied to the CPU */
	bool sub_reduced;   /* averaged flow was copied to the CPU */
	bool sub_counted;   /* changed-pixel count was made on the GPU */
};

struct sc_gpu {
	HMODULE cuda_dll, nvof_dll;
	struct cuda_fns cu;
	NV_OF_CUDA_API_FUNCTION_LIST of;

	CUcontext ctx;
	CUstream stream;
	NvOFHandle hof;

	CUgraphicsResource res[2];            /* 0 = gray, 1 = thumb */
	/* optional: the filter's raw flow textures, filled straight from the GPU (no CPU trip) */
	CUgraphicsResource flow_res[SC_MAX_FLOW_TARGETS][2];
	int n_flow_targets;
	NvOFGPUBufferHandle in[2];            /* two input slots, CUarray */
	NvOFGPUBufferHandle out_fwd, out_bwd; /* CUdeviceptr */
	/* NVIDIA's own matching cost per vector (8-bit, lower = better match); optional */
	/* API 5.0 (driver R525+): both directions from one call, which also lets the engine use
	 * the previous pair's motion as a starting point (temporal hints) */
	bool api5;      /* the driver accepted API 5.0 */
	bool both;      /* one call returns forward and backward flow */
	bool hints;     /* temporal hints wanted (only used with both) */
	bool last_new;  /* the previous submit's frame was new content (its flow is a useful hint) */
	bool want_cost, cost;
	NvOFGPUBufferHandle cost_fwd, cost_bwd;
	uint32_t cost_stride;
	NV_OF_CUDA_BUFFER_STRIDE_INFO out_stride;

	tcuStreamQuery *cuStreamQuery; /* optional */
	/* optional: per-job events, so collect waits only for its own job (needed for depth 2) */
	tcuEventCreate *cuEventCreate;
	tcuEventDestroy_v2 *cuEventDestroy;
	tcuEventSynchronize *cuEventSynchronize;
	tcuEventQuery *cuEventQuery;
	tcuEventRecord *cuEventRecord;
	tcuEventElapsedTime_t *cuEventElapsedTime; /* optional: per-step GPU times */
	bool flush;                    /* hand each frame's work to the GPU right after queueing it */

	uint32_t fw, fh, ow, oh;
	uint32_t grid;       /* flow vector grid in pixels (1, 2 or 4) as used */
	bool grid_fallback; /* a finer grid was asked for but this GPU only does 4x4 */
	int cur; /* input slot written by the next submit */
	int ref; /* input slot holding the reference frame, -1 if none */

	/* Jobs: what each submit queued and where its results land on the CPU. With depth 1
	 * collect follows every submit (as before); with depth 2 a second job is queued
	 * before the first is collected, so OBS rarely waits for the GPU. */
	struct sc_gpu_job job[SC_GPU_MAX_DEPTH];
	int depth;      /* jobs that may be in flight: 1 or 2 */
	int wj;         /* job written by the next submit */
	int rj;         /* oldest job not collected yet */
	int inflight;   /* submitted, not collected */
	int last_cur;   /* depth 2: input slot of the last submitted frame (-1 if none) */
	int sub_cur;    /* the last collected job's input slot and whether it had flow (for commit) */
	bool sub_flow;

	/* motion checks on the GPU (sc_gpu_enable_checks) */
	struct cuda_kfns ck;
	CUmodule mod;
	CUfunction f_reduce, f_changed;
	bool checks;
	int min_delta;
	uint32_t ak, owa, oha;       /* analysis grid; ak > 1 = flow is averaged on the GPU */
	CUdeviceptr d_gray[2];       /* this and the previous frame's gray, for the change count */
	CUdeviceptr d_ared[2];       /* averaged flow, forward / backward */
	CUdeviceptr d_count;
	int dg;                      /* d_gray slot written by the next submit */
	bool dg_prev;                /* the other slot holds the previous submit's gray */

	char err[256];
};

/* what the next sc_gpu_create asks for (see sc_gpu_prefer) */
static bool g_pref_both = true, g_pref_hints = false;

static void set_err(struct sc_gpu *g, const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(g->err, sizeof(g->err), fmt, ap);
	va_end(ap);
}

static bool cu_ok(struct sc_gpu *g, CUresult r, const char *what)
{
	if (r == CUDA_SUCCESS)
		return true;
	const char *s = NULL;
	if (g->cu.cuGetErrorString)
		g->cu.cuGetErrorString(r, &s);
	set_err(g, "CUDA %s failed: %d %s", what, (int)r, s ? s : "");
	return false;
}

static bool of_ok(struct sc_gpu *g, NV_OF_STATUS st, const char *what)
{
	if (st == NV_OF_SUCCESS)
		return true;
	char msg[160] = {0};
	uint32_t sz = sizeof(msg);
	if (g->hof && g->of.nvOFGetLastError)
		g->of.nvOFGetLastError(g->hof, msg, &sz);
	set_err(g, "Optical flow %s failed: status %d %s", what, (int)st, msg);
	return false;
}

#define SC_VENDOR_NVIDIA 0x10DE

/* Vendor of the adapter OBS renders on; fills name (UTF-8). 0 if unknown. */
static unsigned adapter_vendor(ID3D11Device *dev, char *name, size_t name_len)
{
	IDXGIDevice *dxgi = NULL;
	IDXGIAdapter *adapter = NULL;
	DXGI_ADAPTER_DESC desc;
	unsigned vendor = 0;
	if (name_len)
		name[0] = 0;
	if (FAILED(ID3D11Device_QueryInterface(dev, &IID_IDXGIDevice, (void **)&dxgi)))
		return 0;
	if (SUCCEEDED(IDXGIDevice_GetAdapter(dxgi, &adapter)) && SUCCEEDED(IDXGIAdapter_GetDesc(adapter, &desc))) {
		vendor = desc.VendorId;
		if (name_len)
			WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, (int)name_len, NULL, NULL);
	}
	if (adapter)
		IDXGIAdapter_Release(adapter);
	IDXGIDevice_Release(dxgi);
	return vendor;
}

static bool load_libs(struct sc_gpu *g)
{
	g->cuda_dll = LoadLibraryW(L"nvcuda.dll");
	if (!g->cuda_dll) {
		set_err(g, "nvcuda.dll not found (NVIDIA driver with CUDA support required)");
		return false;
	}
	for (size_t i = 0; i < sizeof(cuda_syms) / sizeof(cuda_syms[0]); i++) {
		FARPROC p = GetProcAddress(g->cuda_dll, cuda_syms[i].name);
		if (!p) {
			set_err(g, "nvcuda.dll is missing %s (update the NVIDIA driver)", cuda_syms[i].name);
			return false;
		}
		memcpy((uint8_t *)&g->cu + cuda_syms[i].offset, &p, sizeof(p));
	}

	g->cuStreamQuery = (tcuStreamQuery *)(void *)GetProcAddress(g->cuda_dll, "cuStreamQuery");
	g->cuEventCreate = (tcuEventCreate *)(void *)GetProcAddress(g->cuda_dll, "cuEventCreate");
	g->cuEventDestroy = (tcuEventDestroy_v2 *)(void *)GetProcAddress(g->cuda_dll, "cuEventDestroy_v2");
	g->cuEventSynchronize = (tcuEventSynchronize *)(void *)GetProcAddress(g->cuda_dll, "cuEventSynchronize");
	g->cuEventQuery = (tcuEventQuery *)(void *)GetProcAddress(g->cuda_dll, "cuEventQuery");
	g->cuEventRecord = (tcuEventRecord *)(void *)GetProcAddress(g->cuda_dll, "cuEventRecord");
	g->cuEventElapsedTime = (tcuEventElapsedTime_t *)(void *)GetProcAddress(g->cuda_dll, "cuEventElapsedTime");
	g->flush = true;

	g->nvof_dll = LoadLibraryW(L"nvofapi64.dll");
	if (!g->nvof_dll) {
		set_err(g, "nvofapi64.dll not found (NVIDIA driver with Optical Flow support required)");
		return false;
	}
	PFN_NvOFAPICreateInstanceCuda create =
		(PFN_NvOFAPICreateInstanceCuda)(void *)GetProcAddress(g->nvof_dll, "NvOFAPICreateInstanceCuda");
	if (!create) {
		set_err(g, "nvofapi64.dll is missing NvOFAPICreateInstanceCuda");
		return false;
	}
	/* Newest API first. 5.0 only adds fields at the end of the 2.0 structures, so a driver
	 * that only knows 2.0 is asked for 2.0 and never looks at the new fields. */
	memset(&g->of, 0, sizeof(g->of));
	g->api5 = create(NV_OF_API_VERSION, &g->of) == NV_OF_SUCCESS;
	if (g->api5)
		return true;
	memset(&g->of, 0, sizeof(g->of));
	return of_ok(g, create((uint32_t)((2 << 4) | 0), &g->of), "API instance");
}

static bool create_context(struct sc_gpu *g, ID3D11Device *dev)
{
	IDXGIDevice *dxgi = NULL;
	IDXGIAdapter *adapter = NULL;
	CUdevice cudev;
	bool ok = false;

	if (!cu_ok(g, g->cu.cuInit(0), "init"))
		return false;
	if (FAILED(ID3D11Device_QueryInterface(dev, &IID_IDXGIDevice, (void **)&dxgi))) {
		set_err(g, "could not get the DXGI device from OBS's Direct3D 11 device");
		return false;
	}
	if (FAILED(IDXGIDevice_GetAdapter(dxgi, &adapter))) {
		set_err(g, "could not get OBS's graphics adapter");
		goto done;
	}
	if (g->cu.cuD3D11GetDevice(&cudev, adapter) != CUDA_SUCCESS) {
		set_err(g, "OBS is not running on an NVIDIA GPU (Settings > Advanced > Renderer / adapter)");
		goto done;
	}
	if (!cu_ok(g, g->cu.cuCtxCreate(&g->ctx, CU_CTX_SCHED_BLOCKING_SYNC, cudev), "context create"))
		goto done;
	/* cuCtxCreate makes it current; we push/pop around every use instead */
	CUcontext dummy;
	g->cu.cuCtxPopCurrent(&dummy);
	ok = true;
done:
	if (adapter)
		IDXGIAdapter_Release(adapter);
	if (dxgi)
		IDXGIDevice_Release(dxgi);
	return ok;
}

/* Two-stage caps query (size with NULL first, then values); 0 if unavailable. */
static uint32_t cap_scalar(struct sc_gpu *g, NV_OF_CAPS which)
{
	uint32_t size = 0, vals[8] = {0};
	if (g->of.nvOFGetCaps(g->hof, which, NULL, &size) != NV_OF_SUCCESS || size == 0 || size > 8)
		return 0;
	if (g->of.nvOFGetCaps(g->hof, which, vals, &size) != NV_OF_SUCCESS)
		return 0;
	return vals[0];
}

static void unregister_flow_targets(struct sc_gpu *g);

/* Undo a failed init_flow (session and its buffers), so it can be tried again. */
static void free_flow(struct sc_gpu *g)
{
	if (!g->hof)
		return;
	if (g->out_fwd)
		g->of.nvOFDestroyGPUBufferCuda(g->out_fwd);
	if (g->out_bwd)
		g->of.nvOFDestroyGPUBufferCuda(g->out_bwd);
	if (g->cost_fwd)
		g->of.nvOFDestroyGPUBufferCuda(g->cost_fwd);
	if (g->cost_bwd)
		g->of.nvOFDestroyGPUBufferCuda(g->cost_bwd);
	g->cost_fwd = g->cost_bwd = NULL;
	g->cost = false;
	for (int i = 0; i < 2; i++)
		if (g->in[i])
			g->of.nvOFDestroyGPUBufferCuda(g->in[i]);
	g->of.nvOFDestroy(g->hof);
	g->hof = NULL;
	g->out_fwd = g->out_bwd = NULL;
	g->in[0] = g->in[1] = NULL;
}

static bool init_flow(struct sc_gpu *g, enum sc_gpu_quality q)
{
	if (!of_ok(g, g->of.nvCreateOpticalFlowCuda(g->ctx, &g->hof), "session create"))
		return false;
	if (!of_ok(g, g->of.nvOFSetIOCudaStreams(g->hof, g->stream, g->stream), "set streams"))
		return false;

	/* capabilities: grid sizes and our resolution. 4x4 works on every optical flow GPU;
	 * 2x2 and 1x1 need Ampere or newer. If the list can't be read, use 4x4. */
	uint32_t caps[8] = {0}, size = 0;
	bool has[5] = {false, false, false, false, false};
	if (g->of.nvOFGetCaps(g->hof, NV_OF_CAPS_SUPPORTED_OUTPUT_GRID_SIZES, NULL, &size) == NV_OF_SUCCESS &&
	    size > 0 && size <= 8 &&
	    g->of.nvOFGetCaps(g->hof, NV_OF_CAPS_SUPPORTED_OUTPUT_GRID_SIZES, caps, &size) == NV_OF_SUCCESS) {
		for (uint32_t i = 0; i < size; i++)
			if (caps[i] == 1 || caps[i] == 2 || caps[i] == 4)
				has[caps[i]] = true;
		if (!has[4]) {
			set_err(g, "this GPU's optical flow engine does not support 4x4 output");
			return false;
		}
	} else {
		has[4] = true;
	}
	if (g->grid != 4 && !has[g->grid]) {
		g->grid = 4;
		g->grid_fallback = true;
	}
	uint32_t wmin = cap_scalar(g, NV_OF_CAPS_WIDTH_MIN), hmin = cap_scalar(g, NV_OF_CAPS_HEIGHT_MIN);
	uint32_t wmax = cap_scalar(g, NV_OF_CAPS_WIDTH_MAX), hmax = cap_scalar(g, NV_OF_CAPS_HEIGHT_MAX);
	if ((wmin && g->fw < wmin) || (hmin && g->fh < hmin) || (wmax && g->fw > wmax) || (hmax && g->fh > hmax)) {
		set_err(g, "flow size %ux%u outside supported %ux%u..%ux%u", g->fw, g->fh, wmin, hmin, wmax, hmax);
		return false;
	}

	NV_OF_INIT_PARAMS ip;
	memset(&ip, 0, sizeof(ip));
	ip.width = g->fw;
	ip.height = g->fh;
	ip.outGridSize = g->grid == 1 ? NV_OF_OUTPUT_VECTOR_GRID_SIZE_1
				      : (g->grid == 2 ? NV_OF_OUTPUT_VECTOR_GRID_SIZE_2 : NV_OF_OUTPUT_VECTOR_GRID_SIZE_4);
	ip.hintGridSize = NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED;
	ip.mode = NV_OF_MODE_OPTICALFLOW;
	ip.perfLevel = q == SC_GPU_FAST ? NV_OF_PERF_LEVEL_FAST
					: (q == SC_GPU_SLOW ? NV_OF_PERF_LEVEL_SLOW : NV_OF_PERF_LEVEL_MEDIUM);
	ip.enableExternalHints = NV_OF_FALSE;
	ip.enableOutputCost = g->want_cost ? NV_OF_TRUE : NV_OF_FALSE;
	ip.hPrivData = NULL;
	ip.disparityRange = NV_OF_STEREO_DISPARITY_RANGE_UNDEFINED;
	ip.enableRoi = NV_OF_FALSE;
	if (g->api5) {
		ip.predDirection = g->both ? NV_OF_PRED_DIRECTION_BOTH : NV_OF_PRED_DIRECTION_FORWARD;
		ip.enableGlobalFlow = NV_OF_FALSE;
		ip.inputBufferFormat = NV_OF_BUFFER_FORMAT_GRAYSCALE8;
	}
	if (!of_ok(g, g->of.nvOFInit(g->hof, &ip), "init"))
		return false;

	NV_OF_BUFFER_DESCRIPTOR d;
	memset(&d, 0, sizeof(d));
	d.width = g->fw;
	d.height = g->fh;
	d.bufferUsage = NV_OF_BUFFER_USAGE_INPUT;
	d.bufferFormat = NV_OF_BUFFER_FORMAT_GRAYSCALE8;
	for (int i = 0; i < 2; i++)
		if (!of_ok(g, g->of.nvOFCreateGPUBufferCuda(g->hof, &d, NV_OF_CUDA_BUFFER_TYPE_CUARRAY, &g->in[i]),
			   "input buffer"))
			return false;

	g->ow = (g->fw + g->grid - 1) / g->grid;
	g->oh = (g->fh + g->grid - 1) / g->grid;
	d.width = g->ow;
	d.height = g->oh;
	d.bufferUsage = NV_OF_BUFFER_USAGE_OUTPUT;
	d.bufferFormat = NV_OF_BUFFER_FORMAT_SHORT2;
	if (!of_ok(g, g->of.nvOFCreateGPUBufferCuda(g->hof, &d, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &g->out_fwd),
		   "output buffer") ||
	    !of_ok(g, g->of.nvOFCreateGPUBufferCuda(g->hof, &d, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &g->out_bwd),
		   "output buffer"))
		return false;
	if (!of_ok(g, g->of.nvOFGPUBufferGetStrideInfo(g->out_fwd, &g->out_stride), "stride info"))
		return false;
	if (g->out_stride.strideInfo[0].strideXInBytes < g->ow * 4) {
		set_err(g, "unexpected flow buffer pitch %u", g->out_stride.strideInfo[0].strideXInBytes);
		return false;
	}
	if (g->want_cost) {
		NV_OF_CUDA_BUFFER_STRIDE_INFO cs;
		d.bufferUsage = NV_OF_BUFFER_USAGE_COST;
		d.bufferFormat = NV_OF_BUFFER_FORMAT_UINT8;
		if (!of_ok(g, g->of.nvOFCreateGPUBufferCuda(g->hof, &d, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &g->cost_fwd),
			   "cost buffer") ||
		    !of_ok(g, g->of.nvOFCreateGPUBufferCuda(g->hof, &d, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &g->cost_bwd),
			   "cost buffer") ||
		    !of_ok(g, g->of.nvOFGPUBufferGetStrideInfo(g->cost_fwd, &cs), "cost stride info"))
			return false;
		g->cost_stride = cs.strideInfo[0].strideXInBytes;
		if (g->cost_stride < g->ow) {
			set_err(g, "unexpected cost buffer pitch %u", g->cost_stride);
			return false;
		}
		g->cost = true;
	}
	return true;
}

static bool alloc_host(struct sc_gpu *g)
{
	size_t flow = (size_t)g->ow * 4 * g->oh, gray = (size_t)g->fw * g->fh;
	void *p;
	for (int j = 0; j < SC_GPU_MAX_DEPTH; j++) {
		struct sc_gpu_job *jb = &g->job[j];
		if (!cu_ok(g, g->cu.cuMemHostAlloc(&p, SC_THUMB_W * SC_THUMB_H, 0), "host alloc"))
			return false;
		jb->h_thumb = p;
		if (g->cost) {
			if (!cu_ok(g, g->cu.cuMemHostAlloc(&p, (size_t)g->ow * g->oh, 0), "host alloc"))
				return false;
			jb->h_cost = p;
		}
		if (!cu_ok(g, g->cu.cuMemHostAlloc(&p, flow, 0), "host alloc"))
			return false;
		jb->h_fwd = p;
		if (!cu_ok(g, g->cu.cuMemHostAlloc(&p, flow, 0), "host alloc"))
			return false;
		jb->h_bwd = p;
		for (int i = 0; i < 2; i++) {
			if (!cu_ok(g, g->cu.cuMemHostAlloc(&p, gray, 0), "host alloc"))
				return false;
			jb->h_gray[i] = p;
		}
		/* events are optional: without them depth stays 1 and collect waits for the stream */
		if (g->cuEventCreate && g->cuEventDestroy && g->cuEventSynchronize && g->cuEventRecord &&
		    g->cuEventCreate(&jb->ev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
			jb->ev = NULL;
		/* timing events, for the per-step GPU times in the log (optional) */
		if (jb->ev && g->cuEventElapsedTime) {
			for (int e = 0; e < T_EVENTS; e++)
				if (g->cuEventCreate(&jb->t_ev[e], CU_EVENT_DEFAULT) != CUDA_SUCCESS)
					jb->t_ev[e] = NULL;
		}
	}
	return true;
}

struct sc_gpu *sc_gpu_create(void *d3d11_device, void *gray_tex, void *thumb_tex, uint32_t flow_w, uint32_t flow_h,
			     uint32_t grid, enum sc_gpu_quality q, char *err, size_t err_len, enum sc_gpu_fail *why)
{
	enum sc_gpu_fail fail = SC_GPU_FAIL_OTHER;
	if (why)
		*why = SC_GPU_FAIL_OTHER;

	char adapter_name[128];
	unsigned vendor = adapter_vendor((ID3D11Device *)d3d11_device, adapter_name, sizeof(adapter_name));
	if (vendor && vendor != SC_VENDOR_NVIDIA) {
		snprintf(err, err_len, "%s", adapter_name[0] ? adapter_name : "a non-NVIDIA GPU");
		if (why)
			*why = SC_GPU_FAIL_NOT_NVIDIA;
		return NULL;
	}

	struct sc_gpu *g = calloc(1, sizeof(*g));
	bool ok = false, pushed = false;
	if (!g) {
		snprintf(err, err_len, "out of memory");
		return NULL;
	}
	g->fw = flow_w;
	g->fh = flow_h;
	g->grid = (grid == 1 || grid == 2) ? grid : 4;
	g->ref = -1;
	g->depth = 1;
	g->last_cur = -1;

	if (!load_libs(g)) {
		/* nvcuda.dll / nvofapi64.dll missing or too old on an NVIDIA GPU: driver problem */
		fail = SC_GPU_FAIL_NO_OF;
		goto done;
	}
	if (!create_context(g, (ID3D11Device *)d3d11_device))
		goto done;
	if (!cu_ok(g, g->cu.cuCtxPushCurrent(g->ctx), "push context"))
		goto done;
	pushed = true;
	if (!cu_ok(g, g->cu.cuStreamCreate(&g->stream, CU_STREAM_NON_BLOCKING), "stream create"))
		goto done;
	if (!cu_ok(g, g->cu.cuGraphicsD3D11RegisterResource(&g->res[0], gray_tex, CU_GRAPHICS_REGISTER_FLAGS_NONE),
		   "register gray texture") ||
	    !cu_ok(g, g->cu.cuGraphicsD3D11RegisterResource(&g->res[1], thumb_tex, CU_GRAPHICS_REGISTER_FLAGS_NONE),
		   "register thumbnail texture"))
		goto done;
#ifdef FG_COLLECT_COST
	/* NVIDIA's matching cost, for study only. Measured on an RTX 4070 Ti while streaming: it
	 * made the GPU work late more often (ready on time 72% -> 53% of frames) and its map did
	 * not single out the broken spots (fire, shields), so it is not used. */
	g->want_cost = true;
#endif
	g->both = g->api5 && g_pref_both;
	g->hints = g->both && g_pref_hints;
	bool flow_ok = init_flow(g, q);
	if (!flow_ok && g->both) {
		/* this GPU or driver won't do both directions in one call: two calls, as before */
		free_flow(g);
		g->err[0] = 0;
		g->both = g->hints = false;
		flow_ok = init_flow(g, q);
	}
	if (!flow_ok && g->want_cost) {
		/* this GPU or driver has no 8-bit cost output: carry on without it */
		free_flow(g);
		g->err[0] = 0;
		g->want_cost = false;
		flow_ok = init_flow(g, q);
	}
	if (!flow_ok && g->grid != 4) {
		/* the driver listed the finer grid but refused it: fall back to 4x4 */
		free_flow(g);
		g->err[0] = 0;
		g->grid = 4;
		g->grid_fallback = true;
		flow_ok = init_flow(g, q);
	}
	if (!flow_ok) {
		/* the optical flow session itself could not be set up: no OF engine (pre-Turing) or old driver */
		fail = SC_GPU_FAIL_NO_OF;
		goto done;
	}
	if (!alloc_host(g))
		goto done;
	ok = true;
done:
	if (pushed) {
		CUcontext dummy;
		g->cu.cuCtxPopCurrent(&dummy);
	}
	if (!ok) {
		snprintf(err, err_len, "%s", g->err[0] ? g->err : "unknown error");
		if (why)
			*why = fail;
		sc_gpu_destroy(g);
		return NULL;
	}
	return g;
}

/* ---------------- motion checks on the GPU ---------------- */

/* Needs the context current. Safe on a partly set up state. */
static void free_checks(struct sc_gpu *g)
{
	g->checks = false;
	if (!g->ck.cuMemFree)
		return;
	for (int i = 0; i < 2; i++) {
		if (g->d_gray[i])
			g->ck.cuMemFree(g->d_gray[i]);
		if (g->d_ared[i])
			g->ck.cuMemFree(g->d_ared[i]);
		g->d_gray[i] = g->d_ared[i] = 0;
		for (int j = 0; j < SC_GPU_MAX_DEPTH; j++) {
			if (g->job[j].h_ared[i])
				g->cu.cuMemFreeHost(g->job[j].h_ared[i]);
			g->job[j].h_ared[i] = NULL;
		}
	}
	if (g->d_count)
		g->ck.cuMemFree(g->d_count);
	for (int j = 0; j < SC_GPU_MAX_DEPTH; j++) {
		if (g->job[j].h_count)
			g->cu.cuMemFreeHost(g->job[j].h_count);
		g->job[j].h_count = NULL;
	}
	if (g->mod)
		g->ck.cuModuleUnload(g->mod);
	g->d_count = 0;
	g->mod = NULL;
	g->f_reduce = g->f_changed = NULL;
}

static bool launch_changed(struct sc_gpu *g, struct sc_gpu_job *jb, CUdeviceptr a, CUdeviceptr b)
{
	unsigned long long pitch = g->fw;
	unsigned w = g->fw, h = g->fh;
	int md = g->min_delta;
	CUdeviceptr cnt = g->d_count;
	void *args[] = {&a, &b, &pitch, &w, &h, &md, &cnt};
	const unsigned segs = (w + 31) / 32; /* SCK_SEG pixels per thread */
	return cu_ok(g, g->ck.cuMemsetD32Async(g->d_count, 0, 1, g->stream), "clear change count") &&
	       cu_ok(g,
		     g->ck.cuLaunchKernel(g->f_changed, (segs + 31) / 32, (h + 7) / 8, 1, 32, 8, 1, 0, g->stream, args,
					  NULL),
		     "change count kernel") &&
	       cu_ok(g, g->ck.cuMemcpyDtoHAsync(jb->h_count, g->d_count, 4, g->stream), "copy change count");
}

/* src: ow x oh raw flow with the given pitch, averaged k x k into d_ared[i] (owa x oha) */
static bool launch_reduce(struct sc_gpu *g, struct sc_gpu_job *jb, CUdeviceptr src, unsigned long long pitch,
			  unsigned ow, unsigned oh, unsigned k, int i)
{
	unsigned owa = g->owa, oha = g->oha;
	CUdeviceptr dst = g->d_ared[i];
	void *args[] = {&src, &pitch, &ow, &oh, &k, &dst, &owa, &oha};
	return cu_ok(g,
		     g->ck.cuLaunchKernel(g->f_reduce, (owa + 15) / 16, (oha + 15) / 16, 1, 16, 16, 1, 0, g->stream,
					  args, NULL),
		     "flow average kernel") &&
	       cu_ok(g, g->ck.cuMemcpyDtoHAsync(jb->h_ared[i], dst, (size_t)owa * oha * 4, g->stream),
		     "copy averaged flow");
}

bool sc_gpu_enable_checks(struct sc_gpu *g, uint32_t k, uint32_t owa, uint32_t oha, int min_delta)
{
	CUcontext dummy;
	void *p = NULL;
	bool ok = false;
	if (!g || g->checks)
		return g && g->checks;
	for (size_t i = 0; i < sizeof(cuda_ksyms) / sizeof(cuda_ksyms[0]); i++) {
		FARPROC f = GetProcAddress(g->cuda_dll, cuda_ksyms[i].name);
		if (!f) {
			set_err(g, "nvcuda.dll is missing %s", cuda_ksyms[i].name);
			memset(&g->ck, 0, sizeof(g->ck));
			return false;
		}
		memcpy((uint8_t *)&g->ck + cuda_ksyms[i].offset, &f, sizeof(f));
	}
	if (!cu_ok(g, g->cu.cuCtxPushCurrent(g->ctx), "push context"))
		return false;
	g->ak = k ? k : 1;
	g->owa = owa;
	g->oha = oha;
	g->min_delta = min_delta;
	const size_t gray = (size_t)g->fw * g->fh, ared = (size_t)owa * oha * 4;
	/* the driver compiles the embedded PTX for this GPU here */
	if (!cu_ok(g, g->ck.cuModuleLoadData(&g->mod, sc_kernels_ptx), "load kernels") ||
	    !cu_ok(g, g->ck.cuModuleGetFunction(&g->f_reduce, g->mod, "sc_flow_reduce"), "find kernel") ||
	    !cu_ok(g, g->ck.cuModuleGetFunction(&g->f_changed, g->mod, "sc_gray_changed"), "find kernel") ||
	    !cu_ok(g, g->ck.cuMemAlloc(&g->d_gray[0], gray), "alloc") ||
	    !cu_ok(g, g->ck.cuMemAlloc(&g->d_gray[1], gray), "alloc") ||
	    !cu_ok(g, g->ck.cuMemAlloc(&g->d_count, 4), "alloc"))
		goto done;
	for (int j = 0; j < SC_GPU_MAX_DEPTH; j++) {
		if (!cu_ok(g, g->cu.cuMemHostAlloc(&p, 4, 0), "host alloc"))
			goto done;
		g->job[j].h_count = p;
	}
	if (g->ak > 1) {
		for (int i = 0; i < 2; i++) {
			if (!cu_ok(g, g->ck.cuMemAlloc(&g->d_ared[i], ared), "alloc"))
				goto done;
			for (int j = 0; j < SC_GPU_MAX_DEPTH; j++) {
				if (!cu_ok(g, g->cu.cuMemHostAlloc(&p, ared, 0), "host alloc"))
					goto done;
				g->job[j].h_ared[i] = p;
			}
		}
	}
	struct sc_gpu_job *tj = &g->job[0]; /* the self-test's results land in job 0 */

	/* self-test on this GPU: two gray images that differ everywhere must count every
	 * pixel, and averaging flow that is 257 everywhere must give 257. If not, stay on the CPU. */
	*tj->h_count = 0;
	if (g->ak > 1)
		memset(tj->h_ared[0], 0x55, ared);
	if (!cu_ok(g, g->ck.cuMemsetD8Async(g->d_gray[0], 10, gray, g->stream), "self-test") ||
	    !cu_ok(g, g->ck.cuMemsetD8Async(g->d_gray[1], 10 + (unsigned char)(min_delta > 0 ? min_delta : 1), gray,
					     g->stream),
		   "self-test") ||
	    !launch_changed(g, tj, g->d_gray[1], g->d_gray[0]))
		goto done;
	if (g->ak > 1) {
		/* stand-in flow: every byte 0x01, so every int16 is 257; the output starts at 0 */
		if (!cu_ok(g, g->ck.cuMemsetD8Async(g->d_ared[1], 1, ared, g->stream), "self-test") ||
		    !cu_ok(g, g->ck.cuMemsetD8Async(g->d_ared[0], 0, ared, g->stream), "self-test"))
			goto done;
		if (!launch_reduce(g, tj, g->d_ared[1], (unsigned long long)owa * 4, owa, oha, 1, 0))
			goto done;
	}
	if (!cu_ok(g, g->cu.cuStreamSynchronize(g->stream), "self-test"))
		goto done;
	if (*tj->h_count != (uint32_t)gray) {
		set_err(g, "GPU check self-test counted %u of %u pixels", *tj->h_count, (unsigned)gray);
		goto done;
	}
	if (g->ak > 1) {
		for (size_t i = 0; i < ared; i++)
			if (tj->h_ared[0][i] != 1) {
				set_err(g, "GPU check self-test: flow average wrong");
				goto done;
			}
	}
	g->dg = 0;
	g->dg_prev = false;
	g->checks = true;
	ok = true;
done:
	if (!ok)
		free_checks(g);
	g->cu.cuCtxPopCurrent(&dummy);
	return ok;
}

bool sc_gpu_checks_on(const struct sc_gpu *g)
{
	return g && g->checks;
}

void sc_gpu_destroy(struct sc_gpu *g)
{
	if (!g)
		return;
	if (g->ctx && g->cu.cuCtxPushCurrent && g->cu.cuCtxPushCurrent(g->ctx) == CUDA_SUCCESS) {
		if (g->stream)
			g->cu.cuStreamSynchronize(g->stream);
		free_checks(g);
		if (g->hof) {
			if (g->out_fwd)
				g->of.nvOFDestroyGPUBufferCuda(g->out_fwd);
			if (g->out_bwd)
				g->of.nvOFDestroyGPUBufferCuda(g->out_bwd);
			if (g->cost_fwd)
				g->of.nvOFDestroyGPUBufferCuda(g->cost_fwd);
			if (g->cost_bwd)
				g->of.nvOFDestroyGPUBufferCuda(g->cost_bwd);
			for (int i = 0; i < 2; i++)
				if (g->in[i])
					g->of.nvOFDestroyGPUBufferCuda(g->in[i]);
			g->of.nvOFDestroy(g->hof);
		}
		for (int i = 0; i < 2; i++)
			if (g->res[i])
				g->cu.cuGraphicsUnregisterResource(g->res[i]);
		unregister_flow_targets(g);
		for (int j = 0; j < SC_GPU_MAX_DEPTH; j++) {
			struct sc_gpu_job *jb = &g->job[j];
			if (jb->h_thumb)
				g->cu.cuMemFreeHost(jb->h_thumb);
			if (jb->h_cost)
				g->cu.cuMemFreeHost(jb->h_cost);
			if (jb->h_fwd)
				g->cu.cuMemFreeHost(jb->h_fwd);
			if (jb->h_bwd)
				g->cu.cuMemFreeHost(jb->h_bwd);
			for (int i = 0; i < 2; i++)
				if (jb->h_gray[i])
					g->cu.cuMemFreeHost(jb->h_gray[i]);
			if (jb->ev)
				g->cuEventDestroy(jb->ev);
			for (int e = 0; e < T_EVENTS; e++)
				if (jb->t_ev[e])
					g->cuEventDestroy(jb->t_ev[e]);
		}
		if (g->stream)
			g->cu.cuStreamDestroy(g->stream);
		CUcontext dummy;
		g->cu.cuCtxPopCurrent(&dummy);
		g->cu.cuCtxDestroy(g->ctx);
	}
	if (g->nvof_dll)
		FreeLibrary(g->nvof_dll);
	if (g->cuda_dll)
		FreeLibrary(g->cuda_dll);
	free(g);
}

static bool copy2d(struct sc_gpu *g, CUDA_MEMCPY2D *c, const char *what)
{
	return cu_ok(g, g->cu.cuMemcpy2DAsync(c, g->stream), what);
}

static void unregister_flow_targets(struct sc_gpu *g)
{
	for (int i = 0; i < g->n_flow_targets; i++)
		for (int j = 0; j < 2; j++)
			if (g->flow_res[i][j]) {
				g->cu.cuGraphicsUnregisterResource(g->flow_res[i][j]);
				g->flow_res[i][j] = NULL;
			}
	g->n_flow_targets = 0;
}

bool sc_gpu_set_flow_targets(struct sc_gpu *g, void *const *tex01, void *const *tex10, int n)
{
	CUcontext dummy;
	if (n > SC_MAX_FLOW_TARGETS) {
		set_err(g, "too many flow targets (%d)", n);
		return false;
	}
	if (!cu_ok(g, g->cu.cuCtxPushCurrent(g->ctx), "push context"))
		return false;
	bool ok = true;
	for (int i = 0; i < n && ok; i++) {
		g->n_flow_targets = i + 1;
		ok = cu_ok(g, g->cu.cuGraphicsD3D11RegisterResource(&g->flow_res[i][0], tex01[i],
								     CU_GRAPHICS_REGISTER_FLAGS_NONE),
			   "register flow texture") &&
		     cu_ok(g, g->cu.cuGraphicsD3D11RegisterResource(&g->flow_res[i][1], tex10[i],
								     CU_GRAPHICS_REGISTER_FLAGS_NONE),
			   "register flow texture");
	}
	if (!ok)
		unregister_flow_targets(g);
	g->cu.cuCtxPopCurrent(&dummy);
	return ok;
}

static void mark(struct sc_gpu *g, struct sc_gpu_job *jb, int e)
{
	if (jb->timed && (!jb->t_ev[e] || g->cuEventRecord(jb->t_ev[e], g->stream) != CUDA_SUCCESS))
		jb->timed = false;
}

bool sc_gpu_submit(struct sc_gpu *g, bool want_gray, int flow_target)
{
	CUcontext dummy;
	CUarray gray_arr = NULL, thumb_arr = NULL;
	bool ok = false, mapped = false;

	if (g->inflight >= g->depth) {
		set_err(g, "internal: %d jobs already queued", g->inflight);
		return false;
	}
	struct sc_gpu_job *jb = &g->job[g->wj];
	jb->submitted = false;
	/* depth 2: the previous frame isn't collected yet, so whether it was new isn't known.
	 * Compare with it anyway: a repeat differs from the last new frame in fewer than a
	 * handful of pixels, so the flow comes out the same. Write the other input slot. */
	if (g->depth > 1) {
		g->ref = g->last_cur;
		g->cur = g->last_cur >= 0 ? 1 - g->last_cur : 0;
	}
	if (!cu_ok(g, g->cu.cuCtxPushCurrent(g->ctx), "push context"))
		return false;
	jb->timed = g->cuEventElapsedTime != NULL;
	mark(g, jb, T_START);

	/* waits on the GPU (not the CPU) for OBS's rendering into the two targets */
	if (!cu_ok(g, g->cu.cuGraphicsMapResources(2, g->res, g->stream), "map"))
		goto done;
	mapped = true;
	if (!cu_ok(g, g->cu.cuGraphicsSubResourceGetMappedArray(&gray_arr, g->res[0], 0, 0), "get gray array") ||
	    !cu_ok(g, g->cu.cuGraphicsSubResourceGetMappedArray(&thumb_arr, g->res[1], 0, 0), "get thumb array"))
		goto done;

	CUDA_MEMCPY2D c;
	memset(&c, 0, sizeof(c));
	c.srcMemoryType = CU_MEMORYTYPE_ARRAY;
	c.srcArray = gray_arr;
	c.dstMemoryType = CU_MEMORYTYPE_ARRAY;
	c.dstArray = g->of.nvOFGPUBufferGetCUarray(g->in[g->cur]);
	c.WidthInBytes = g->fw;
	c.Height = g->fh;
	if (!copy2d(g, &c, "copy gray"))
		goto done;

	memset(&c, 0, sizeof(c));
	c.srcMemoryType = CU_MEMORYTYPE_ARRAY;
	c.srcArray = thumb_arr;
	c.dstMemoryType = CU_MEMORYTYPE_HOST;
	c.dstHost = jb->h_thumb;
	c.dstPitch = SC_THUMB_W;
	c.WidthInBytes = SC_THUMB_W;
	c.Height = SC_THUMB_H;
	if (!copy2d(g, &c, "copy thumbnail"))
		goto done;

	if (!cu_ok(g, g->cu.cuGraphicsUnmapResources(2, g->res, g->stream), "unmap"))
		goto done;
	mapped = false;

	jb->sub_flow = g->ref >= 0;
	jb->sub_gray = want_gray && jb->sub_flow;
	jb->sub_counted = jb->sub_reduced = jb->sub_full_flow = false;

	/* repeat detection: count the pixels that changed since the last frame. On the GPU
	 * when the checks are on (only a 4-byte count comes back), else on the CPU. */
	if (g->checks) {
		memset(&c, 0, sizeof(c));
		c.srcMemoryType = CU_MEMORYTYPE_ARRAY;
		c.srcArray = g->of.nvOFGPUBufferGetCUarray(g->in[g->cur]);
		c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
		c.dstDevice = g->d_gray[g->dg];
		c.dstPitch = g->fw;
		c.WidthInBytes = g->fw;
		c.Height = g->fh;
		if (!copy2d(g, &c, "copy gray on the GPU"))
			goto done;
		if (g->dg_prev) {
			if (!launch_changed(g, jb, g->d_gray[g->dg], g->d_gray[1 - g->dg]))
				goto done;
			jb->sub_counted = true;
		}
		g->dg = 1 - g->dg;
		g->dg_prev = true;
	}
	/* calibration compares gray images on the CPU, so it still needs them */
	jb->sub_gray_host = !g->checks || jb->sub_gray;
	if (jb->sub_gray_host) {
		memset(&c, 0, sizeof(c));
		c.srcMemoryType = CU_MEMORYTYPE_ARRAY;
		c.srcArray = g->of.nvOFGPUBufferGetCUarray(g->in[g->cur]);
		c.dstMemoryType = CU_MEMORYTYPE_HOST;
		c.dstHost = jb->h_gray[1];
		c.dstPitch = g->fw;
		c.WidthInBytes = g->fw;
		c.Height = g->fh;
		if (!copy2d(g, &c, "copy gray to host"))
			goto done;
	}
	jb->sub_cur = g->cur;
	jb->sub_ref = g->ref;

	if (jb->sub_flow) {
		NV_OF_EXECUTE_INPUT_PARAMS in;
		NV_OF_EXECUTE_OUTPUT_PARAMS out;
		memset(&in, 0, sizeof(in));
		memset(&out, 0, sizeof(out));
		/* pairs alternate direction, so the driver's temporal hints would mislead it */
		in.disableTemporalHints = NV_OF_TRUE;

		in.inputFrame = g->in[g->ref];
		in.referenceFrame = g->in[g->cur];
		mark(g, jb, T_PRE);
		out.outputBuffer = g->out_fwd;
		out.outputCostBuffer = g->cost ? g->cost_fwd : NULL;
		if (g->both) {
			/* one call, both directions. Consecutive calls now follow the video, so the
			 * engine may start from the previous pair's motion, unless that pair was a
			 * repeated frame (no motion: a misleading hint) or there was none. */
			in.disableTemporalHints = g->hints && g->last_new && g->depth == 1 ? NV_OF_FALSE : NV_OF_TRUE;
			out.bwdOutputBuffer = g->out_bwd;
			out.bwdOutputCostBuffer = g->cost ? g->cost_bwd : NULL;
			if (!of_ok(g, g->of.nvOFExecute(g->hof, &in, &out), "execute (both directions)"))
				goto done;
		} else {
			if (!of_ok(g, g->of.nvOFExecute(g->hof, &in, &out), "execute (forward)"))
				goto done;
			in.inputFrame = g->in[g->cur];
			in.referenceFrame = g->in[g->ref];
			out.outputBuffer = g->out_bwd;
			out.outputCostBuffer = g->cost ? g->cost_bwd : NULL;
			if (!of_ok(g, g->of.nvOFExecute(g->hof, &in, &out), "execute (backward)"))
				goto done;
		}

		mark(g, jb, T_ENGINE);

		/* straight into the filter's raw flow textures, staying on the GPU */
		if (flow_target >= 0 && flow_target < g->n_flow_targets) {
			CUgraphicsResource *fr = g->flow_res[flow_target];
			if (!cu_ok(g, g->cu.cuGraphicsMapResources(2, fr, g->stream), "map flow textures"))
				goto done;
			CUarray arr[2] = {NULL, NULL};
			bool fok = cu_ok(g, g->cu.cuGraphicsSubResourceGetMappedArray(&arr[0], fr[0], 0, 0),
					 "get flow array") &&
				   cu_ok(g, g->cu.cuGraphicsSubResourceGetMappedArray(&arr[1], fr[1], 0, 0),
					 "get flow array");
			NvOFGPUBufferHandle src[2] = {g->out_fwd, g->out_bwd};
			for (int i = 0; i < 2 && fok; i++) {
				memset(&c, 0, sizeof(c));
				c.srcMemoryType = CU_MEMORYTYPE_DEVICE;
				c.srcDevice = g->of.nvOFGPUBufferGetCUdeviceptr(src[i]);
				c.srcPitch = g->out_stride.strideInfo[0].strideXInBytes;
				c.dstMemoryType = CU_MEMORYTYPE_ARRAY;
				c.dstArray = arr[i];
				c.WidthInBytes = (size_t)g->ow * 4;
				c.Height = g->oh;
				fok = copy2d(g, &c, "copy flow to texture");
			}
			/* unmap orders the copies before OBS's next use of the textures */
			bool uok = cu_ok(g, g->cu.cuGraphicsUnmapResources(2, fr, g->stream), "unmap flow textures");
			if (!fok || !uok)
				goto done;
		}

		if (g->cost && jb->h_cost) {
			memset(&c, 0, sizeof(c));
			c.srcMemoryType = CU_MEMORYTYPE_DEVICE;
			c.srcDevice = g->of.nvOFGPUBufferGetCUdeviceptr(g->cost_fwd);
			c.srcPitch = g->cost_stride;
			c.dstMemoryType = CU_MEMORYTYPE_HOST;
			c.dstHost = jb->h_cost;
			c.dstPitch = g->ow;
			c.WidthInBytes = g->ow;
			c.Height = g->oh;
			if (!copy2d(g, &c, "copy cost"))
				goto done;
		}
		const size_t pitch = g->out_stride.strideInfo[0].strideXInBytes;
		NvOFGPUBufferHandle outs[2] = {g->out_fwd, g->out_bwd};
		/* the motion checks only need the flow averaged to their grid: do that on the GPU
		 * and bring back just the small result */
		jb->sub_reduced = g->checks && g->ak > 1;
		if (jb->sub_reduced)
			for (int i = 0; i < 2; i++)
				if (!launch_reduce(g, jb, g->of.nvOFGPUBufferGetCUdeviceptr(outs[i]), pitch, g->ow,
						   g->oh, g->ak, i))
					goto done;
		/* the full flow comes to the CPU only if it is used there: the analysis needs it
		 * as is (no averaging), or the filter uploads it (no GPU sharing) */
		jb->sub_full_flow = !jb->sub_reduced || flow_target < 0;
		uint8_t *dsts[2] = {jb->h_fwd, jb->h_bwd};
		for (int i = 0; i < 2 && jb->sub_full_flow; i++) {
			memset(&c, 0, sizeof(c));
			c.srcMemoryType = CU_MEMORYTYPE_DEVICE;
			c.srcDevice = g->of.nvOFGPUBufferGetCUdeviceptr(outs[i]);
			c.srcPitch = pitch;
			c.dstMemoryType = CU_MEMORYTYPE_HOST;
			c.dstHost = dsts[i];
			c.dstPitch = (size_t)g->ow * 4;
			c.WidthInBytes = (size_t)g->ow * 4;
			c.Height = g->oh;
			if (!copy2d(g, &c, "copy flow"))
				goto done;
		}
		if (jb->sub_gray) { /* calibration also needs the reference frame's gray */
			memset(&c, 0, sizeof(c));
			c.srcMemoryType = CU_MEMORYTYPE_ARRAY;
			c.srcArray = g->of.nvOFGPUBufferGetCUarray(g->in[g->ref]);
			c.dstMemoryType = CU_MEMORYTYPE_HOST;
			c.dstHost = jb->h_gray[0];
			c.dstPitch = g->fw;
			c.WidthInBytes = g->fw;
			c.Height = g->fh;
			if (!copy2d(g, &c, "copy reference gray to host"))
				goto done;
		}
	}
	/* On Windows the CUDA driver collects queued work in a batch and may hold it back until
	 * the next call that waits for it. A stream query hands the batch to the GPU now, so the
	 * work runs while OBS finishes this frame instead of when the next frame asks for it. */
	if (jb->sub_flow)
		mark(g, jb, T_END);
	else
		jb->timed = false;
	if (jb->ev && !cu_ok(g, g->cuEventRecord(jb->ev, g->stream), "record event"))
		goto done;
	if (g->flush && g->cuStreamQuery)
		g->cuStreamQuery(g->stream);
	jb->submitted = true;
	g->last_cur = g->cur;
	g->wj = (g->wj + 1) % SC_GPU_MAX_DEPTH;
	g->inflight++;
	ok = true;
done:
	if (mapped)
		g->cu.cuGraphicsUnmapResources(2, g->res, g->stream);
	g->cu.cuCtxPopCurrent(&dummy);
	return ok;
}

bool sc_gpu_collect(struct sc_gpu *g, struct sc_gpu_result *r)
{
	CUcontext dummy;
	LARGE_INTEGER f, t0, t1;
	memset(r, 0, sizeof(*r));
	if (g->inflight <= 0)
		return false;
	struct sc_gpu_job *jb = &g->job[g->rj];
	g->rj = (g->rj + 1) % SC_GPU_MAX_DEPTH;
	g->inflight--;
	if (!jb->submitted)
		return false;
	jb->submitted = false;
	QueryPerformanceFrequency(&f);
	QueryPerformanceCounter(&t0);
	if (!cu_ok(g, g->cu.cuCtxPushCurrent(g->ctx), "push context"))
		return false;
	bool was_ready, ok;
	if (jb->ev) {
		/* wait only for this job; a newer one may still be running */
		was_ready = g->cuEventQuery && g->cuEventQuery(jb->ev) == CUDA_SUCCESS;
		ok = cu_ok(g, g->cuEventSynchronize(jb->ev), "synchronize");
	} else {
		was_ready = g->cuStreamQuery && g->cuStreamQuery(g->stream) == CUDA_SUCCESS;
		ok = cu_ok(g, g->cu.cuStreamSynchronize(g->stream), "synchronize");
	}
	g->cu.cuCtxPopCurrent(&dummy);
	QueryPerformanceCounter(&t1);
	g->sub_cur = jb->sub_cur;
	g->sub_flow = jb->sub_flow;
	if (!ok)
		return false;

	r->wait_ms = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)f.QuadPart;
	r->was_ready = was_ready;
	r->cost = jb->sub_flow && g->cost ? jb->h_cost : NULL;
	r->thumb = jb->h_thumb;
	r->has_flow = jb->sub_flow;
	r->fwd = jb->sub_flow && jb->sub_full_flow ? jb->h_fwd : NULL;
	r->bwd = jb->sub_flow && jb->sub_full_flow ? jb->h_bwd : NULL;
	r->flow_pitch = (size_t)g->ow * 4;
	r->ow = g->ow;
	r->oh = g->oh;
	r->has_avg = jb->sub_flow && jb->sub_reduced;
	r->avg_fwd = r->has_avg ? jb->h_ared[0] : NULL;
	r->avg_bwd = r->has_avg ? jb->h_ared[1] : NULL;
	r->has_changed = jb->sub_counted;
	r->changed = jb->sub_counted ? *jb->h_count : 0;
	r->has_gray = jb->sub_gray;
	r->gray_prev = jb->h_gray[0];
	r->gray_cur = jb->sub_gray_host ? jb->h_gray[1] : NULL;
	if (jb->timed) {
		float a = 0, b = 0, c = 0;
		CUcontext d2;
		if (cu_ok(g, g->cu.cuCtxPushCurrent(g->ctx), "push context")) {
			bool tok = g->cuEventElapsedTime(&a, jb->t_ev[T_START], jb->t_ev[T_PRE]) == CUDA_SUCCESS &&
				   g->cuEventElapsedTime(&b, jb->t_ev[T_PRE], jb->t_ev[T_ENGINE]) == CUDA_SUCCESS &&
				   g->cuEventElapsedTime(&c, jb->t_ev[T_ENGINE], jb->t_ev[T_END]) == CUDA_SUCCESS;
			g->cu.cuCtxPopCurrent(&d2);
			if (tok) {
				r->has_times = true;
				r->t_pre_ms = a;
				r->t_engine_ms = b;
				r->t_post_ms = c;
			}
		}
	}
	return true;
}

void sc_gpu_commit(struct sc_gpu *g, bool was_new)
{
	g->last_new = was_new && g->sub_flow;
	if (g->depth > 1)
		return; /* depth 2: every frame is compared with the one before it (see submit) */
	if (was_new) {
		/* the frame just collected becomes the reference; write the other slot next */
		g->ref = g->sub_cur;
		g->cur = 1 - g->sub_cur;
	} else {
		/* repeated frame: keep the reference, overwrite the same slot next time */
		g->cur = g->sub_cur;
	}
}

void sc_gpu_drop_reference(struct sc_gpu *g)
{
	g->last_new = false;
	g->ref = -1;
	g->cur = 0;
	g->last_cur = -1;
}

int sc_gpu_set_depth(struct sc_gpu *g, int depth)
{
	if (!g || g->inflight)
		return g ? g->depth : 1;
	bool events = true;
	for (int j = 0; j < SC_GPU_MAX_DEPTH; j++)
		if (!g->job[j].ev)
			events = false;
	g->depth = depth >= 2 && events ? 2 : 1;
	g->wj = g->rj = 0;
	sc_gpu_drop_reference(g);
	return g->depth;
}

int sc_gpu_depth(const struct sc_gpu *g)
{
	return g ? g->depth : 1;
}

int sc_gpu_inflight(const struct sc_gpu *g)
{
	return g ? g->inflight : 0;
}

void sc_gpu_prefer(bool both, bool hints)
{
	g_pref_both = both;
	g_pref_hints = hints;
}

const char *sc_gpu_flow_mode(const struct sc_gpu *g)
{
	if (!g->both)
		return g->api5 ? "two calls per frame" : "two calls per frame (driver has the older optical flow API)";
	return g->hints ? "one call for both directions, temporal hints on" : "one call for both directions";
}

void sc_gpu_set_flush(struct sc_gpu *g, bool on)
{
	g->flush = on;
}

const char *sc_gpu_error(const struct sc_gpu *g)
{
	return g->err;
}

uint32_t sc_gpu_grid(const struct sc_gpu *g)
{
	return g->grid;
}

bool sc_gpu_grid_fallback(const struct sc_gpu *g)
{
	return g->grid_fallback;
}

#endif /* _WIN32 */
