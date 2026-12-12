/*
 * Grouwdi-OBS-OptiFlowFG - Motion Smoother filter (Windows, NVIDIA).
 *
 * Re-times camera motion so it advances evenly, and builds the in-between
 * frames with GPU optical flow. Fixes repeated frames, short steps and long
 * steps (game fps vs. capture rate) and OBS re-shows, before encoding.
 *
 * Per OBS tick (rendered once, reused for every view/canvas):
 *   1. collect last tick's GPU results: repeat check, flow, camera motion
 *   2. capture the source into a history texture, downscale to gray + thumbnail,
 *      queue optical flow on the GPU (results next tick, so nothing waits)
 *   3. retiming engine (sc-timing.c) decides the output for tick k = newest - lookahead
 *   4. draw that frame, or warp two frames together with the flow
 *
 * Render structure follows OBS's own gpu-delay filter (plugins/obs-filters).
 *
 * Copyright (C) 2026 Grouwdi
 * Created by Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#if defined(_WIN32) || defined(SC_TEST_HARNESS)

#include <obs-module.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include <util/dstr.h>
#include <util/platform.h>
#include <util/threading.h>

#include "plugin-support.h"
#include "sc-flowmath.h"
#include "sc-gpu.h"
#include "sc-live.h"
#include "sc-png.h"
#include "sc-timing.h"

#define S_DELAY "delay_frames"
#define S_QUALITY "flow_quality"
#define S_FLOW_W "flow_width"
#define S_FLOW_GRID "flow_detail"
#define S_CLEAN "flow_cleanup"
#define S_OCCL "occlusion_blend"
#define S_FALLBACK "motion_fallback"
#define S_STATUS "status"
#define S_GHOST "ghost_vs_smooth"
#define S_FILL_MAX "fill_max_repeats"
#define S_TRACE "record_trace"
#define S_RECALIB "recalibrate"
#define S_SAMPLES "save_samples"
#define S_GPU_AHEAD "gpu_frames_ahead"
#define S_ON_DEMAND "motion_on_demand"
/* Dev tool (builds with FG_DEV_TOOLS only): one press saves SAMPLE_SETS sets, one per
 * SAMPLE_WINDOW_NS, each the generated frame with the most motion in its window. */
#define SAMPLE_SETS 10
#define SAMPLE_WINDOW_NS 1000000000ULL
#define SAMPLE_MAX_RUN_NS 30000000000ULL
#define CALIB_FILE "calibration.json"
#define TRACE_TICKS 3600 /* 60 s at 60 fps */
/* finer motion detail costs CPU time and upload bandwidth per vector: keep the count at or
 * below Finest at 1280x720 (a few ms per frame), so a high width plus a fine grid can't
 * make OBS drop frames */
#define MAX_FLOW_VECTORS (1280 * 720)
#define FLOW_W_MAX 2560 /* widest optical flow resolution offered */
/* Whole-frame fallback: a pair whose forward/backward agreement drops well below the
 * recent normal (fast camera swings beyond what the flow engine can track) is shown as a
 * blend. Relative to recent frames, so it adapts to each game. */
#define RELIABILITY_HIST 31
/* Whole-frame blend: only for fast camera motion whose flow agrees poorly with the recent
 * normal. Tuned on 60 sample sets (Star Wars Jedi: Survivor): torn fast swings sat at
 * 68..89% of normal with motion 64..113; combat effects also dip to 75..90% but with little
 * motion and look fine, so they are left alone. */
#define RELIABILITY_FULL 0.78  /* at or below 78% of normal: blend the whole frame */
#define RELIABILITY_NONE 0.90  /* at or above 90% of normal: no change */
#define FAST_MOTION_NONE 45.0  /* average motion (flow px at 1280 wide) below this: no blend */
#define FAST_MOTION_FULL 60.0  /* at or above this: full blend allowed */

#define NSLOTS 16
/* Repeat detection on the full flow-resolution gray image. A true repeat (card or
 * OBS) is pixel-identical, so only a handful of changed pixels is needed to call
 * a frame new: small motion like hands or a mouth changes thousands. */
/* Motion checks as CUDA kernels (1.1g). Off: on the OBS PC they made OBS wait ~12 ms per
 * frame for the GPU and drop to ~55 FPS, because CUDA compute work has to share the GPU's
 * time slices with OBS's own Direct3D rendering (copies and the optical flow engine don't).
 * The CPU checks cost ~2 ms of CPU per new frame and keep OBS at a steady 60. */
#ifndef FG_GPU_CHECKS
#define FG_GPU_CHECKS 0
#endif

#define OVERLOAD_WAIT_MS 8.0 /* average wait per frame that means OBS is dropping frames */
#ifndef OVERLOAD_W
#define OVERLOAD_W 1280 /* width the overload guard falls back to (the default width) */
#endif

#define DUP_MIN_DELTA 2
#define DUP_MIN_PIXELS 8
#define STATS_SECONDS 10

struct slot {
	gs_texrender_t *tr;
#ifdef FG_DEV_TOOLS
	uint8_t *dev_cost; /* NVIDIA's matching cost for this pair (ow x oh), for sample sets */
#endif
	gs_texture_t *r01, *r10; /* raw NVIDIA flow (RG16), from the GPU directly or uploaded */
	gs_texture_t *f01, *f10; /* flow from the previous new frame to this one (UV units, cleaned) */
	int64_t id;              /* tick it first appeared */
	bool used;
	bool has_flow;
	bool prep_pending; /* raw flow is in r01/r10; prepare it only if a frame is built from it */
	float motion;      /* mean motion of its flow in flow pixels (only while sampling) */
	float cons;        /* forward/backward agreement of its flow (0..1) */
	float frame_bad;   /* 0..1: its flow is unreliable overall compared with recent frames */
};

/* one row of a diagnostic trace: what the engine was given, and what it decided */
struct trace_row {
	int64_t tick;
	bool is_new, conf, cut;
	double gx, gy;
	uint32_t changed;
	struct sct_decision d;
	bool has_d;
};

struct msm {
	obs_source_t *context;

	/* diagnostic trace (button in the filter properties) */
	volatile bool trace_request;
	volatile bool recalib_request;
	bool tracing;
	struct trace_row *trace;
	int trace_n;
	uint32_t last_changed;

	/* settings (UI thread) -> applied on the graphics thread */
	volatile bool reinit;
	int delay_frames;
	int quality;
	bool fill_only; /* Fill missing frames only */
	int fill_setting; /* longest run of repeats to fill, as set */
	int fill_repeats; /* as used: limited by what the delay can see */
	double snap; /* show a real frame when the in-between point is this close to it */
	int flow_w_setting;
	int overload_windows; /* log windows in a row in which OBS mostly waited for the optical flow */
	bool overload_limit;  /* flow width held at 1280 because the full width was too slow here */
	bool clean_on; /* 3x3 vector median on the flow */
	bool occl_on;  /* visibility-weighted blend at occlusions */
	bool fallback_on; /* cross-fade where the motion fails its round trip */
	int grid_setting; /* motion detail: pixels per flow vector asked for (4, 2 or 1) */

	/* state (graphics thread) */
	bool ready, failed, active, processed;
	uint32_t cx, cy, fw, fh, ow, oh;
	uint32_t grid;     /* pixels per flow vector in use */
	bool gpu_direct;   /* flow goes straight from NVIDIA's engine into the textures */
	bool gpu_checks;   /* repeat detection and flow averaging run on the GPU */
	uint32_t ana_k;    /* flow vectors per motion-analysis cell, per axis (1 = use as is) */
	uint32_t owa, oha; /* motion-analysis grid: about 320 cells wide at any flow setting */
	uint8_t *rawa_fwd, *rawa_bwd; /* flow averaged to the analysis grid (only when ana_k > 1) */
	struct sc_gpu *gpu;
	gs_effect_t *effect;
	struct {
		gs_eparam_t *alpha, *clean_on, *flow01, *flow10, *flow_px, *flow_scale, *image, *image0, *image1, *occl_on, *raw_texel, *rawflow, *src_texel, *fallback_on, *src_px, *frame_bad;
	} p; /* shader parameters, looked up once */
	gs_texture_t *gray, *thumb;
	gs_texrender_t *out;
	struct slot slots[NSLOTS];

	int64_t tick, last_render_tick;
	/* GPU jobs submitted and not collected yet, oldest first (up to the GPU depth) */
	int pq_n;
#define PQ_MAX (SC_GPU_MAX_DEPTH + 2)
	int pq_slot[PQ_MAX];
	int64_t pq_tick[PQ_MAX];
	/* on-demand motion: each queued frame's copy job and decision */
	int pq_copy[PQ_MAX];
	bool pq_decided[PQ_MAX], pq_new[PQ_MAX], pq_flow[PQ_MAX];
	double pq_copy_ms[PQ_MAX];
	bool od_setting;      /* "measure motion only when needed" asked for */
	bool od;              /* in use (Fill missing frames only, and the GPU can do it) */
	int lag;              /* ticks from a frame's capture to its results: depth, +1 on demand */
	bool od_after_repeat; /* the last decided frame was a repeat */
	uint32_t n_od_flows;  /* optical flow runs this stats window (on demand) */
	int depth_setting; /* frames the GPU may work ahead: 1 or 2 */
	int depth;         /* as in use (2 needs CUDA events from the driver) */
	uint8_t *prev_gray; /* fw x fh */
	bool have_prev_gray;
	bool have_output;
	bool have_pushed;
	int64_t last_pushed; /* newest tick given to the engine */

	struct sct_engine eng;
	struct sfm_calib calib;
	struct sfm_cut cut;
	float rel_hist[RELIABILITY_HIST]; /* recent agreement values, for "normal" in this game */
	int rel_n, rel_pos;
	float *scratch;

	/* stats */
	uint64_t stats_start;
	uint32_t n_ticks, n_new, n_repeat, n_interp, n_pass;
	uint32_t n_pan, n_cad, n_fill, n_cuts, n_snapped;
	uint32_t n_frame_bad; /* generated frames shown as a blend because the motion was unreliable */
	double wait_sum, wait_max;
	/* per-step GPU time of frames with optical flow (CUDA timestamps) */
	unsigned n_times;
	double t_pre_sum, t_pre_max, t_eng_sum, t_eng_max, t_post_sum, t_post_max, t_tot_max;
	/* where each frame's time goes on OBS's render thread (dev builds log it) */
	double submit_sum, submit_max; /* queueing the GPU work */
	double render_sum, render_max; /* the whole filter, per frame */
	uint32_t n_ready, n_collect;   /* how often the GPU work was already done when asked for */
	bool flush_on;                 /* dev builds alternate this per log window to compare */
	double cons_sum;               /* motion agreement of new frames, for the dev timing line */
	uint32_t cons_n;
	int ab_window, ab_mode;        /* FG_AB_FLOW: cycles the optical flow call mode to compare */
#ifdef FG_DEV_TOOLS
	uint64_t cost_hist[256]; /* NVIDIA matching cost, every 4th vector, per log window */
	uint8_t *sample_cost;    /* cost map of the staged sample */
	bool sample_has_cost;
#endif
	uint32_t run_total[6], run_filled[6]; /* repeat frames by run length 1..4, 5+ (index 5) */
	double flowcpu_sum, flowcpu_max; /* ms of CPU work on each frame's results (motion checks) */
	uint32_t flowcpu_n;

	/* "Save sample frames": real before / generated / real after, SAMPLE_SETS times */
	volatile bool sample_request;
	bool sample_active;       /* a run is in progress (presses are ignored) */
	int sample_set;           /* sets saved so far in this run */
	bool sample_staged;       /* the best candidate of this window is copied to stage[] */
	float sample_best;        /* its motion score */
	uint64_t sample_window_ns, sample_run_ns;
	gs_stagesurf_t *stage[3];
	double sample_alpha;
	float sample_cons, sample_normal, sample_frame_bad;
	int sample_mode;
	char sample_stamp[32];

	pthread_mutex_t status_mutex;
	struct dstr status;
};

static void set_status(struct msm *s, const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	pthread_mutex_lock(&s->status_mutex);
	dstr_vprintf(&s->status, fmt, ap);
	pthread_mutex_unlock(&s->status_mutex);
	va_end(ap);
	/* The settings window is not refreshed from here: a refresh rebuilds the whole panel,
	 * which happened every 10 seconds with the statistics line and got in the way of using
	 * it. The status shows the latest text whenever the window is opened or a setting or
	 * button is used; the log has every line. */
}

/* ---------------- resources (graphics thread) ---------------- */

/* collect and drop every queued GPU job (resets and teardown) */
static void drain_pending(struct msm *s)
{
	for (int q = 0; q < s->pq_n && s->gpu; q++) {
		struct sc_gpu_result r;
		/* normal: every frame is a job; on demand: only frames whose motion was queued */
		if (!s->od || s->pq_flow[q])
			sc_gpu_collect(s->gpu, &r);
	}
	if (s->od && s->gpu)
		sc_gpu_od_reset(s->gpu);
	s->pq_n = 0;
	s->od_after_repeat = false;
}

static void free_gpu(struct msm *s)
{
	drain_pending(s);
	sc_gpu_destroy(s->gpu);
	s->gpu = NULL;
	gs_texture_destroy(s->gray);
	gs_texture_destroy(s->thumb);
	s->gray = s->thumb = NULL;
	gs_texrender_destroy(s->out);
	s->out = NULL;
	for (int i = 0; i < NSLOTS; i++) {
		gs_texrender_destroy(s->slots[i].tr);
		gs_texture_destroy(s->slots[i].f01);
		gs_texture_destroy(s->slots[i].f10);
		gs_texture_destroy(s->slots[i].r01);
		gs_texture_destroy(s->slots[i].r10);
		memset(&s->slots[i], 0, sizeof(s->slots[i]));
	}
	bfree(s->scratch);
	bfree(s->prev_gray);
#ifdef FG_DEV_TOOLS
	for (int i = 0; i < NSLOTS; i++) {
		bfree(s->slots[i].dev_cost);
		s->slots[i].dev_cost = NULL;
	}
	bfree(s->sample_cost);
	s->sample_cost = NULL;
	s->sample_has_cost = false;
#endif
	bfree(s->rawa_fwd);
	bfree(s->rawa_bwd);
	for (int i = 0; i < 3; i++) {
		gs_stagesurface_destroy(s->stage[i]);
		s->stage[i] = NULL;
	}
	s->sample_staged = false;
	s->rawa_fwd = s->rawa_bwd = NULL;
	s->scratch = NULL;
	s->prev_gray = NULL;
	s->ready = false;
}

static void reset_pipeline(struct msm *s)
{
	drain_pending(s);
	if (s->gpu)
		sc_gpu_drop_reference(s->gpu);
	for (int i = 0; i < NSLOTS; i++) {
		s->slots[i].used = false;
		s->slots[i].has_flow = false;
		s->slots[i].prep_pending = false;
	}
	s->have_prev_gray = false;
	s->have_output = false;
	s->have_pushed = false;
	memset(&s->cut, 0, sizeof(s->cut));
	s->rel_n = s->rel_pos = 0;
	sct_init(&s->eng, s->delay_frames - (s->lag > 1 ? s->lag : 1));
	s->eng.fill_only = s->fill_only;
	s->eng.fill_repeats = s->fill_repeats;
}

/* ---------------- saved calibration ----------------
 * The flow direction sign is a property of NVIDIA's optical flow output on this PC,
 * not of the game, so it is saved once and reused (all filters, all scenes). */

static void save_sign(int sign);

/* The plugin was called Grouwdi-OBS-FrameGen up to 1.0, so its settings folder had that
 * name. A calibration saved there is picked up once and saved under the new name. */
#define OLD_CONFIG_DIR "/Grouwdi-OBS-FrameGen/"

static int read_sign(const char *path)
{
	int sign = 0;
	obs_data_t *d = path ? obs_data_create_from_json_file(path) : NULL;
	if (d) {
		long long v = obs_data_get_int(d, "flow_sign");
		sign = (v == 1 || v == -1) ? (int)v : 0;
		obs_data_release(d);
	}
	return sign;
}

static int load_saved_sign(void)
{
	char *path = obs_module_config_path(CALIB_FILE);
	int sign = read_sign(path);
	if (!sign && path) {
		/* the settings folder is named after the plugin (its DLL) */
		struct dstr cur = {0}, old = {0};
		dstr_printf(&cur, "/%s/", PLUGIN_NAME);
		dstr_copy(&old, path);
		dstr_replace(&old, cur.array, OLD_CONFIG_DIR);
		dstr_free(&cur);
		if (old.array && strcmp(old.array, path) != 0) {
			sign = read_sign(old.array);
			if (sign) {
				obs_log(LOG_INFO, "flow direction calibration carried over from Grouwdi-OBS-FrameGen");
				save_sign(sign);
			}
		}
		dstr_free(&old);
	}
	bfree(path);
	return sign;
}

static void save_sign(int sign)
{
	char *dir = obs_module_config_path("");
	char *path = obs_module_config_path(CALIB_FILE);
	if (dir && path) {
		os_mkdirs(dir);
		obs_data_t *d = obs_data_create();
		obs_data_set_int(d, "flow_sign", sign);
		if (!obs_data_save_json_safe(d, path, "tmp", "bak"))
			obs_log(LOG_WARNING, "could not save calibration to %s", path);
		obs_data_release(d);
	}
	bfree(path);
	bfree(dir);
}

static void gpu_fail_status(struct msm *s, enum sc_gpu_fail why, const char *err)
{
	const char *name = obs_source_get_name(s->context);
	switch (why) {
	case SC_GPU_FAIL_NOT_NVIDIA:
		set_status(s,
			   "Motion Smoother needs an NVIDIA GPU, but OBS is running on %s. The video passes through "
			   "unchanged. Capture Smoother still works on any GPU.",
			   err);
		obs_log(LOG_WARNING, "[%s] needs an NVIDIA GPU; OBS renders on %s. Passing video through.", name,
			err);
		break;
	case SC_GPU_FAIL_NO_OF:
		set_status(s,
			   "Motion Smoother needs an NVIDIA GPU with an optical flow engine (Turing generation or newer, "
			   "for example GeForce RTX 20-series and later) and a current NVIDIA driver. The video passes "
			   "through unchanged. Details: %s",
			   err);
		obs_log(LOG_WARNING, "[%s] NVIDIA optical flow unavailable (%s). Passing video through.", name, err);
		break;
	default:
		set_status(s, "GPU optical flow unavailable: %s. The video passes through unchanged.", err);
		obs_log(LOG_WARNING, "[%s] %s", name, err);
		break;
	}
}

static bool create_flow_textures(struct msm *s);
static int cmp_float(const void *a, const void *b);
static void prep_flow(struct msm *s, gs_texture_t *raw, gs_texture_t *dst);

static bool od_has_room(const struct msm *s, int depth);

static bool init_gpu(struct msm *s)
{
	char err[256] = {0};

	if (gs_get_device_type() != GS_DEVICE_DIRECT3D_11) {
		set_status(s, "Needs OBS's Direct3D 11 renderer (Settings > Advanced > Renderer).");
		return false;
	}
	if (!s->effect) {
		set_status(s, "Shader file motion-smoother.effect failed to load. Reinstall the plugin.");
		return false;
	}

	uint32_t asked_w = (uint32_t)s->flow_w_setting;
	if (asked_w > s->cx)
		asked_w = s->cx;
	if (s->overload_limit && asked_w > OVERLOAD_W)
		asked_w = OVERLOAD_W;
	uint32_t fw = sfm_flow_width(asked_w, s->cx, s->cy, (uint32_t)s->grid_setting,
				     MAX_FLOW_VECTORS);
	uint32_t fh = (uint32_t)((double)s->cy * fw / s->cx + 0.5) & ~1u;
	if (fw < 64 || fh < 64) {
		set_status(s, "Source is too small (%ux%u).", s->cx, s->cy);
		return false;
	}
	s->fw = fw;
	s->fh = fh;

	s->gray = gs_texture_create(fw, fh, GS_R8, 1, NULL, GS_RENDER_TARGET);
	s->thumb = gs_texture_create(SC_THUMB_W, SC_THUMB_H, GS_R8, 1, NULL, GS_RENDER_TARGET);
	s->out = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
	if (!s->gray || !s->thumb || !s->out) {
		set_status(s, "Could not create GPU textures.");
		return false;
	}
	for (int i = 0; i < NSLOTS; i++) {
		s->slots[i].tr = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
		if (!s->slots[i].tr) {
			set_status(s, "Could not create GPU textures.");
			return false;
		}
	}
	s->prev_gray = bmalloc((size_t)fw * fh);

	enum sc_gpu_fail why = SC_GPU_FAIL_OTHER;
	s->gpu = sc_gpu_create(gs_get_device_obj(), gs_texture_get_obj(s->gray), gs_texture_get_obj(s->thumb), fw, fh,
			       (uint32_t)s->grid_setting, (enum sc_gpu_quality)s->quality, err, sizeof(err), &why);
	if (!s->gpu) {
		gpu_fail_status(s, why, err);
		return false;
	}

	/* flow textures: one texel per flow vector, at the grid the GPU actually uses */
	s->grid = sc_gpu_grid(s->gpu);
	s->ow = (fw + s->grid - 1) / s->grid;
	s->oh = (fh + s->grid - 1) / s->grid;
	/* motion analysis (pans, scene cuts, calibration) is tuned for 4x4-pixel cells at 1280
	 * wide (320 cells). Keep it near that size at any width and motion detail, so its cost
	 * stays flat; at the default (1280, 4x4) the flow is used as is. */
	uint32_t cell_px = 4 * ((fw + 640) / 1280 > 1 ? (fw + 640) / 1280 : 1);
	s->ana_k = cell_px / s->grid;
	s->owa = (s->ow + s->ana_k - 1) / s->ana_k;
	s->oha = (s->oh + s->ana_k - 1) / s->ana_k;
	if (!create_flow_textures(s)) {
		set_status(s, "Could not create GPU textures.");
		return false;
	}
#if FG_GPU_CHECKS
	s->gpu_checks = sc_gpu_enable_checks(s->gpu, s->ana_k, s->owa, s->oha, DUP_MIN_DELTA);
	if (!s->gpu_checks)
		obs_log(LOG_WARNING, "[%s] Motion checks stay on the CPU (%s).", obs_source_get_name(s->context),
			sc_gpu_error(s->gpu));
#else
	s->gpu_checks = false;
#endif
	s->scratch = bmalloc(sizeof(float) * s->owa * s->oha);
	if (s->ana_k > 1) {
		s->rawa_fwd = bmalloc((size_t)s->owa * 4 * s->oha);
		s->rawa_bwd = bmalloc((size_t)s->owa * 4 * s->oha);
	}

	memset(&s->calib, 0, sizeof(s->calib));
	s->calib.sign = load_saved_sign();
	s->depth = sc_gpu_set_depth(s->gpu, s->depth_setting);
	if (s->depth < s->depth_setting)
		obs_log(LOG_WARNING, "[%s] This NVIDIA driver can't queue GPU work 2 frames ahead; using 1.",
			obs_source_get_name(s->context));
	/* motion only when needed: Fill missing frames only never uses the motion of a new
	 * frame that follows another new frame. It takes one more frame of delay, so it's only
	 * used when the delay has room for it: 'Fill up to' never fills less because of it. */
	const bool od_room = od_has_room(s, s->depth);
	s->od = s->od_setting && s->fill_only && od_room && sc_gpu_od_enable(s->gpu, true);
	if (s->od_setting && s->fill_only && !od_room)
		obs_log(LOG_INFO,
			"[%s] Measuring motion on every frame: measuring it only when needed takes one more frame of "
			"video delay. Raise the delay to %d to use it.",
			obs_source_get_name(s->context), s->fill_setting + s->depth + 1);
	else if (s->od_setting && s->fill_only && !s->od)
		obs_log(LOG_WARNING, "[%s] This NVIDIA driver can't measure motion only when needed; measuring every frame.",
			obs_source_get_name(s->context));
	s->lag = s->depth + (s->od ? 1 : 0);
	s->fill_repeats = s->fill_setting < s->delay_frames - s->lag ? s->fill_setting : s->delay_frames - s->lag;
	if (s->fill_repeats < 1)
		s->fill_repeats = 1;
	reset_pipeline(s);
	s->stats_start = os_gettime_ns();
	s->n_ticks = s->n_new = s->n_repeat = s->n_interp = s->n_pass = 0;
	s->n_pan = s->n_cad = s->n_fill = s->n_cuts = s->n_snapped = 0;
	s->n_frame_bad = 0;
	s->wait_sum = s->wait_max = 0;
	s->flowcpu_sum = s->flowcpu_max = 0;
	s->flowcpu_n = 0;
	s->n_times = 0;
	s->n_od_flows = 0;
	s->t_pre_sum = s->t_pre_max = s->t_eng_sum = s->t_eng_max = s->t_post_sum = s->t_post_max = 0;
	s->t_tot_max = 0;
	s->submit_sum = s->submit_max = s->render_sum = s->render_max = 0;
	s->n_ready = s->n_collect = 0;
	s->cons_sum = 0;
	s->cons_n = 0;
	s->flush_on = true;
	memset(s->run_total, 0, sizeof(s->run_total));
	memset(s->run_filled, 0, sizeof(s->run_filled));

	obs_log(LOG_INFO,
		"[%s] GPU optical flow ready: source %ux%u, flow %ux%u, motion detail %ux%u, delay %d frames, fill up "
		"to %d repeats, GPU works %d frame%s ahead, motion measured %s",
		obs_source_get_name(s->context), s->cx, s->cy, fw, fh, s->grid, s->grid, s->delay_frames,
		s->fill_repeats, s->depth, s->depth > 1 ? "s" : "", s->od ? "only when needed" : "on every frame");
	obs_log(LOG_INFO,
		"[%s] Flow path: %s. Motion checks: %s. Vector cleanup %s, motion fallback %s, occlusion blend %s.",
		obs_source_get_name(s->context),
		s->gpu_direct ? "stays on the GPU" : "CPU copy (GPU sharing unavailable)",
		s->gpu_checks ? "on the GPU" : "on the CPU", s->clean_on ? "on" : "off",
		s->fallback_on ? "on" : "off", s->occl_on ? "on" : "off");
	obs_log(LOG_INFO, "[%s] Optical flow: %s.", obs_source_get_name(s->context), sc_gpu_flow_mode(s->gpu));
	/* every warning goes to the log; the status line shows the first one */
	bool warned = false;
	if (sc_gpu_grid_fallback(s->gpu)) {
		obs_log(LOG_WARNING,
			"[%s] Motion detail %dx%d is not available on this GPU or driver (needs RTX 30 series or newer); "
			"using 4x4.",
			obs_source_get_name(s->context), s->grid_setting, s->grid_setting);
		set_status(s, "Running. The selected motion detail needs an RTX 30 series or newer GPU, so 4x4 "
			      "(Standard) is used.");
		warned = true;
	}
	if (fw < (asked_w & ~1u)) {
		obs_log(LOG_INFO,
			"[%s] Flow width lowered from %u to %u for motion detail %dx%d, to keep the work per "
			"frame safe for OBS.",
			obs_source_get_name(s->context), asked_w, fw, s->grid_setting, s->grid_setting);
		if (!warned)
			set_status(s, "Running. Flow width was lowered to %u for this motion detail (keeps OBS from "
				      "dropping frames).",
				   fw);
		warned = true;
	}
	if (s->fill_repeats < s->fill_setting) {
		obs_log(LOG_WARNING,
			"[%s] 'Fill up to' is set to %d repeats, but delay %d frames only allows %d (results arrive %d "
			"frames later). Raise the video delay to %d to fill %d.",
			obs_source_get_name(s->context), s->fill_setting, s->delay_frames, s->fill_repeats, s->lag,
			s->fill_setting + s->lag, s->fill_setting);
		if (!warned)
			set_status(s, "Running, but the video delay is too low for the 'Fill up to' setting: raise the "
				      "delay (repeats + 1, + 1 more for each extra frame of GPU queue or for measuring motion only when needed) or lower the setting. "
				      "Filling fewer repeats until then.");
		warned = true;
	}
	if (!warned && s->calib.sign)
		set_status(s, "Running. Using the saved flow direction calibration.");
	else if (!warned)
		set_status(s, "Running. Calibrating flow direction (one time only): pan the camera for a few "
			      "seconds.");
	obs_log(LOG_INFO, "[%s] flow direction: %s", obs_source_get_name(s->context),
		s->calib.sign ? "loaded from saved calibration" : "not calibrated yet, waiting for camera motion");
	return true;
}

/* ---------------- slots ---------------- */

static int find_slot(struct msm *s, int64_t id)
{
	for (int i = 0; i < NSLOTS; i++)
		if (s->slots[i].used && s->slots[i].id == id)
			return i;
	return -1;
}

/* measuring motion only when needed adds a frame of delay: only when 'Fill up to' still fits */
static bool od_has_room(const struct msm *s, int depth)
{
	return s->delay_frames - (depth + 1) >= s->fill_setting;
}

static void pq_pop(struct msm *s)
{
	for (int q = 1; q < s->pq_n; q++) {
		s->pq_slot[q - 1] = s->pq_slot[q];
		s->pq_tick[q - 1] = s->pq_tick[q];
		s->pq_copy[q - 1] = s->pq_copy[q];
		s->pq_decided[q - 1] = s->pq_decided[q];
		s->pq_new[q - 1] = s->pq_new[q];
		s->pq_flow[q - 1] = s->pq_flow[q];
		s->pq_copy_ms[q - 1] = s->pq_copy_ms[q];
	}
	if (s->pq_n > 0)
		s->pq_n--;
}

static bool slot_pending(const struct msm *s, int i)
{
	for (int q = 0; q < s->pq_n; q++)
		if (s->pq_slot[q] == i)
			return true;
	return false;
}

static int alloc_slot(struct msm *s)
{
	for (int i = 0; i < NSLOTS; i++)
		if (!s->slots[i].used && !slot_pending(s, i))
			return i;
	return -1;
}

static void free_old_slots(struct msm *s, int64_t k)
{
	int64_t keep = INT64_MIN;
	for (int i = 0; i < NSLOTS; i++)
		if (s->slots[i].used && s->slots[i].id <= k && s->slots[i].id > keep)
			keep = s->slots[i].id;
	for (int i = 0; i < NSLOTS; i++)
		if (s->slots[i].used && s->slots[i].id < k - (SCT_MAX_BRACKET_DIST + 2) && s->slots[i].id != keep)
			s->slots[i].used = false;
}

/* ---------------- drawing helpers ---------------- */

static void capture_source(struct msm *s, obs_source_t *target, obs_source_t *parent, gs_texrender_t *tr)
{
	gs_texrender_reset(tr);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	if (gs_texrender_begin_with_color_space(tr, s->cx, s->cy, GS_CS_SRGB)) {
		uint32_t flags = obs_source_get_output_flags(target);
		bool custom_draw = (flags & OBS_SOURCE_CUSTOM_DRAW) != 0;
		bool async = (flags & OBS_SOURCE_ASYNC) != 0;
		struct vec4 clear;
		vec4_zero(&clear);
		gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
		gs_ortho(0.0f, (float)s->cx, 0.0f, (float)s->cy, -100.0f, 100.0f);
		if (target == parent && !custom_draw && !async)
			obs_source_default_render(target);
		else
			obs_source_video_render(target);
		gs_texrender_end(tr);
	}
	gs_blend_state_pop();
}

static void draw_gray(struct msm *s, gs_texture_t *src, gs_texture_t *dst, uint32_t w, uint32_t h)
{
	gs_texture_t *prev_rt = gs_get_render_target();
	gs_zstencil_t *prev_zs = gs_get_zstencil_target();
	gs_viewport_push();
	gs_projection_push();
	gs_matrix_push();
	gs_matrix_identity();
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	const bool prev_srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(false);

	gs_set_render_target(dst, NULL);
	gs_set_viewport(0, 0, (int)w, (int)h);
	gs_ortho(0.0f, (float)s->cx, 0.0f, (float)s->cy, -100.0f, 100.0f);

	struct vec2 texel;
	vec2_set(&texel, 1.0f / (float)s->cx, 1.0f / (float)s->cy);
	gs_effect_set_texture(s->p.image, src);
	gs_effect_set_vec2(s->p.src_texel, &texel);
	while (gs_effect_loop(s->effect, "Gray"))
		gs_draw_sprite(src, 0, s->cx, s->cy);

	gs_enable_framebuffer_srgb(prev_srgb);
	gs_blend_state_pop();
	gs_set_render_target(prev_rt, prev_zs);
	gs_matrix_pop();
	gs_projection_pop();
	gs_viewport_pop();
}

/* Raw RG16 textures (GPU copy target, or CPU upload if CUDA can't share them) and the
 * cleaned RG32F flow the interpolation samples. */
static bool create_flow_textures(struct msm *s)
{
	void *t01[NSLOTS], *t10[NSLOTS];
	for (int i = 0; i < NSLOTS; i++) {
		s->slots[i].f01 = gs_texture_create(s->ow, s->oh, GS_RG32F, 1, NULL, GS_RENDER_TARGET);
		s->slots[i].f10 = gs_texture_create(s->ow, s->oh, GS_RG32F, 1, NULL, GS_RENDER_TARGET);
		s->slots[i].r01 = gs_texture_create(s->ow, s->oh, GS_RG16, 1, NULL, 0);
		s->slots[i].r10 = gs_texture_create(s->ow, s->oh, GS_RG16, 1, NULL, 0);
		if (!s->slots[i].f01 || !s->slots[i].f10 || !s->slots[i].r01 || !s->slots[i].r10)
			return false;
		t01[i] = gs_texture_get_obj(s->slots[i].r01);
		t10[i] = gs_texture_get_obj(s->slots[i].r10);
	}
	s->gpu_direct = sc_gpu_set_flow_targets(s->gpu, t01, t10, NSLOTS);
	if (!s->gpu_direct) {
		obs_log(LOG_WARNING, "[%s] Keeping flow on the GPU is not available here (%s); using the CPU copy instead.",
			obs_source_get_name(s->context), sc_gpu_error(s->gpu));
		for (int i = 0; i < NSLOTS; i++) {
			gs_texture_destroy(s->slots[i].r01);
			gs_texture_destroy(s->slots[i].r10);
			s->slots[i].r01 = gs_texture_create(s->ow, s->oh, GS_RG16, 1, NULL, GS_DYNAMIC);
			s->slots[i].r10 = gs_texture_create(s->ow, s->oh, GS_RG16, 1, NULL, GS_DYNAMIC);
			if (!s->slots[i].r01 || !s->slots[i].r10)
				return false;
		}
	}
	return true;
}

/* ---------------- sample frames (dev builds only) ---------------- */

#ifdef FG_DEV_TOOLS

/* sample files being written in the background; the filter waits for them before it is
 * destroyed, so OBS can't unload the plugin in the middle of a write */
static volatile long g_sample_jobs;

static void sample_jobs_add(long d)
{
#ifdef _WIN32
	InterlockedExchangeAdd(&g_sample_jobs, d);
#else
	__sync_fetch_and_add(&g_sample_jobs, d);
#endif
}

struct sample_job {
	uint8_t *cost; /* optional: gray cost map as RGBA, cost_w x cost_h */
	uint32_t cost_w, cost_h;
	char *cost_path;
	uint8_t *img[3];
	uint32_t w, h;
	size_t linesize;
	char *path[3];
	char *info_path;
	struct dstr info;
};

static void sample_job_run(struct sample_job *j)
{
	bool ok = true;
	for (int i = 0; i < 3; i++)
		ok = sc_png_write_rgb(j->path[i], j->img[i], j->w, j->h, j->linesize) && ok;
	if (j->cost && j->cost_path)
		ok = sc_png_write_rgb(j->cost_path, j->cost, j->cost_w, j->cost_h, (size_t)j->cost_w * 4) && ok;
	bfree(j->cost);
	bfree(j->cost_path);
	ok = os_quick_write_utf8_file(j->info_path, j->info.array, j->info.len, false) && ok;
	if (!ok)
		obs_log(LOG_WARNING, "could not write sample frames to %s", j->info_path);
	for (int i = 0; i < 3; i++) {
		bfree(j->img[i]);
		bfree(j->path[i]);
	}
	bfree(j->info_path);
	dstr_free(&j->info);
	bfree(j);
	sample_jobs_add(-1);
}

#ifdef _WIN32
static DWORD WINAPI sample_thread(LPVOID p)
{
	sample_job_run(p);
	return 0;
}
#endif

/* next tick after staging: copy the three frames off the GPU and write them in the background */
static void finish_sample(struct msm *s)
{
	s->sample_staged = false;
	struct sample_job *j = bzalloc(sizeof(*j));
	j->w = s->cx;
	j->h = s->cy;
	j->linesize = (size_t)s->cx * 4;
	bool ok = true;
	for (int i = 0; i < 3 && ok; i++) {
		uint8_t *data;
		uint32_t ls;
		ok = gs_stagesurface_map(s->stage[i], &data, &ls);
		if (!ok)
			break;
		j->img[i] = bmalloc(j->linesize * j->h);
		for (uint32_t y = 0; y < j->h; y++)
			memcpy(j->img[i] + y * j->linesize, data + (size_t)y * ls, j->linesize);
		gs_stagesurface_unmap(s->stage[i]);
	}
	if (!ok) {
		for (int i = 0; i < 3; i++)
			bfree(j->img[i]);
		bfree(j);
		obs_log(LOG_WARNING, "[%s] could not read a sample frame back from the GPU",
			obs_source_get_name(s->context));
		return;
	}

	static const char *names[3] = {"1-real-before", "2-generated", "3-real-after"};
	static const char *modes[] = {"none", "pan", "timing", "fill", "as-is"};
	struct dstr name = {0};
	dstr_printf(&name, "samples/%s", s->sample_stamp);
	char *dir = obs_module_config_path(name.array);
	if (dir)
		os_mkdirs(dir);
	for (int i = 0; i < 3; i++) {
		dstr_printf(&name, "samples/%s/set%02d_%s.png", s->sample_stamp, s->sample_set, names[i]);
		j->path[i] = obs_module_config_path(name.array);
	}
#ifdef FG_DEV_TOOLS
	if (s->sample_has_cost && s->sample_cost) { /* brighter = NVIDIA found a worse match there */
		const size_t n = (size_t)s->ow * s->oh;
		j->cost = bmalloc(n * 4);
		for (size_t i = 0; i < n; i++) {
			const uint8_t v = s->sample_cost[i];
			j->cost[i * 4] = j->cost[i * 4 + 1] = j->cost[i * 4 + 2] = v;
			j->cost[i * 4 + 3] = 255;
		}
		j->cost_w = s->ow;
		j->cost_h = s->oh;
		dstr_printf(&name, "samples/%s/set%02d_4-cost.png", s->sample_stamp, s->sample_set);
		j->cost_path = obs_module_config_path(name.array);
	}
#endif
	dstr_printf(&name, "samples/%s/set%02d_info.txt", s->sample_stamp, s->sample_set);
	j->info_path = obs_module_config_path(name.array);
	dstr_free(&name);
	dstr_printf(&j->info,
		    "Grouwdi-OBS-OptiFlowFG %s sample set %d\n"
		    "generated frame position between the two real frames: %.3f, motion score %.1f\n"
		    "motion agreement %.2f (recent normal %.2f), whole-frame blend %.2f\n"
		    "rule: %s\n"
		    "source %ux%u, flow %ux%u, motion detail %ux%u, flow path: %s, motion checks: %s\n"
		    "vector cleanup: %s, motion fallback: %s, occlusion blend: %s, optical flow quality: %d (0 fast, 1 "
		    "medium, 2 slow)\n"
		    "delay %d frames, fill up to %d repeats, smoothness setting snap %.2f, fill only: %s\n",
		    PLUGIN_VERSION, s->sample_set, s->sample_alpha, s->sample_best, s->sample_cons, s->sample_normal,
		    s->sample_frame_bad,
		    s->sample_mode >= 0 && s->sample_mode <= 4 ? modes[s->sample_mode] : "?", s->cx, s->cy, s->fw,
		    s->fh, s->grid, s->grid, s->gpu_direct ? "GPU" : "CPU copy", s->gpu_checks ? "GPU" : "CPU", s->clean_on ? "on" : "off",
		    s->fallback_on ? "on" : "off", s->occl_on ? "on" : "off", s->quality, s->delay_frames, s->fill_repeats, s->snap,
		    s->fill_only ? "yes" : "no");

	bool all_ok = j->path[0] && j->path[1] && j->path[2] && j->info_path;
	if (all_ok) {
		obs_log(LOG_INFO, "[%s] sample set %d of %d: %s", obs_source_get_name(s->context), s->sample_set,
			SAMPLE_SETS, j->info_path);
		set_status(s, "Saving samples: set %d of %d (keep moving in the game)... %s", s->sample_set,
			   SAMPLE_SETS, dir ? dir : "");
		sample_jobs_add(1);
#ifdef _WIN32
		HANDLE th = CreateThread(NULL, 0, sample_thread, j, 0, NULL);
		if (th)
			CloseHandle(th);
		else
			sample_job_run(j);
#else
		sample_job_run(j);
#endif
	} else {
		for (int i = 0; i < 3; i++) {
			bfree(j->img[i]);
			bfree(j->path[i]);
		}
		bfree(j->info_path);
		dstr_free(&j->info);
		bfree(j);
	}
	bfree(dir);
}

/* Per tick, before drawing: start a requested run, and close the current 1-second window
 * by saving its best candidate (staged at least one tick earlier, so mapping won't stall). */
static void sample_tick(struct msm *s)
{
	uint64_t now = os_gettime_ns();
	if (s->sample_request && !s->sample_active) {
		s->sample_active = true;
		s->sample_set = 0;
		s->sample_staged = false;
		s->sample_best = -1.0f;
		s->sample_window_ns = now;
		s->sample_run_ns = now;
		time_t t = time(NULL);
		struct tm tmv;
#ifdef _WIN32
		localtime_s(&tmv, &t);
#else
		localtime_r(&t, &tmv);
#endif
		strftime(s->sample_stamp, sizeof(s->sample_stamp), "%Y-%m-%d_%H-%M-%S", &tmv);
	}
	s->sample_request = false;
	if (!s->sample_active)
		return;
	if (now - s->sample_window_ns >= SAMPLE_WINDOW_NS && s->sample_staged) {
		s->sample_set++;
		finish_sample(s);
		s->sample_best = -1.0f;
		s->sample_window_ns = now;
	}
	if (s->sample_set >= SAMPLE_SETS || now - s->sample_run_ns >= SAMPLE_MAX_RUN_NS) {
		s->sample_active = false;
		s->sample_staged = false;
		set_status(s, "Sample run done: %d sets saved.", s->sample_set);
		obs_log(LOG_INFO, "[%s] sample run %s done: %d sets", obs_source_get_name(s->context),
			s->sample_stamp, s->sample_set);
	}
}

/* right after a generated frame is drawn: if it has more motion than this window's best so
 * far, copy it and its two real frames (a GPU copy; nothing is read back yet) */
static void maybe_stage_sample(struct msm *s, gs_texture_t *t0, gs_texture_t *t1, double alpha, int mode,
			       float motion, float cons, float frame_bad, const uint8_t *cost)
{
	if (!s->sample_active || alpha < 0.25 || alpha > 0.75 || motion <= s->sample_best)
		return;
	gs_texture_t *out = gs_texrender_get_texture(s->out);
	gs_texture_t *src[3] = {t0, out, t1};
	for (int i = 0; i < 3; i++) {
		if (!s->stage[i])
			s->stage[i] = gs_stagesurface_create(s->cx, s->cy, GS_RGBA);
		if (!s->stage[i] || !src[i])
			return;
	}
	for (int i = 0; i < 3; i++)
		gs_stage_texture(s->stage[i], src[i]);
#ifdef FG_DEV_TOOLS
	s->sample_has_cost = cost != NULL;
	if (cost) {
		if (!s->sample_cost)
			s->sample_cost = bmalloc((size_t)s->ow * s->oh);
		memcpy(s->sample_cost, cost, (size_t)s->ow * s->oh);
	}
#else
	UNUSED_PARAMETER(cost);
#endif
	s->sample_staged = true;
	s->sample_best = motion;
	s->sample_cons = cons;
	s->sample_frame_bad = frame_bad;
	s->sample_normal = 0.0f;
	if (s->rel_n > 0) {
		float tmp[RELIABILITY_HIST];
		memcpy(tmp, s->rel_hist, sizeof(float) * (size_t)s->rel_n);
		qsort(tmp, (size_t)s->rel_n, sizeof(float), cmp_float);
		s->sample_normal = tmp[s->rel_n / 2];
	}
	s->sample_alpha = alpha;
	s->sample_mode = mode;
}
#endif /* FG_DEV_TOOLS: sample frames */

/* raw NVIDIA flow -> UV-unit flow (calibrated sign), with the optional vector median */
static void prep_flow(struct msm *s, gs_texture_t *raw, gs_texture_t *dst)
{
	gs_texture_t *prev_rt = gs_get_render_target();
	gs_zstencil_t *prev_zs = gs_get_zstencil_target();
	gs_viewport_push();
	gs_projection_push();
	gs_matrix_push();
	gs_matrix_identity();
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	const bool prev_srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(false);

	gs_set_render_target(dst, NULL);
	gs_set_viewport(0, 0, (int)s->ow, (int)s->oh);
	gs_ortho(0.0f, (float)s->ow, 0.0f, (float)s->oh, -100.0f, 100.0f);

	struct vec2 scale, texel;
	vec2_set(&scale, (float)s->calib.sign / 32.0f / (float)s->fw, (float)s->calib.sign / 32.0f / (float)s->fh);
	vec2_set(&texel, 1.0f / (float)s->ow, 1.0f / (float)s->oh);
	gs_effect_set_texture(s->p.rawflow, raw);
	gs_effect_set_vec2(s->p.flow_scale, &scale);
	gs_effect_set_vec2(s->p.raw_texel, &texel);
	gs_effect_set_float(s->p.clean_on, s->clean_on ? 1.0f : 0.0f);
	while (gs_effect_loop(s->effect, "FlowPrep"))
		gs_draw_sprite(raw, 0, s->ow, s->oh);

	gs_enable_framebuffer_srgb(prev_srgb);
	gs_blend_state_pop();
	gs_set_render_target(prev_rt, prev_zs);
	gs_matrix_pop();
	gs_projection_pop();
	gs_viewport_pop();
}

static int cmp_float(const void *a, const void *b)
{
	float x = *(const float *)a, y = *(const float *)b;
	return (x > y) - (x < y);
}

static void render_output(struct msm *s, const struct sct_decision *d, gs_texture_t *fallback)
{
#ifdef FG_DEV_TOOLS
	sample_tick(s);
#endif
	gs_texture_t *t0 = NULL, *t1 = NULL;
	struct slot *sb = NULL;
	bool interp = false;
	float alpha = 0.0f;

	if (d->kind == SCT_INTERP) {
		int a = find_slot(s, d->a), b = find_slot(s, d->b);
		if (a >= 0 && b >= 0 && d->mode != SCT_MODE_PAN && (d->alpha < s->snap || d->alpha > 1.0 - s->snap)) {
			/* close enough to a real frame: show it instead of generating one. Not in
			 * pan mode: there the frames are a tick apart and barely ghost. */
			t0 = gs_texrender_get_texture(s->slots[d->alpha < 0.5 ? a : b].tr);
			s->n_snapped++;
		} else if (a >= 0 && b >= 0) {
			t0 = gs_texrender_get_texture(s->slots[a].tr);
			t1 = gs_texrender_get_texture(s->slots[b].tr);
			sb = &s->slots[b];
			alpha = (float)d->alpha;
			interp = s->calib.sign != 0 && sb->has_flow;
			if (!interp) /* no flow yet: show the nearer frame */
				t0 = alpha < 0.5f ? t0 : t1;
			else if (sb->prep_pending) {
				prep_flow(s, sb->r01, sb->f01);
				prep_flow(s, sb->r10, sb->f10);
				sb->prep_pending = false;
			}
		}
	} else if (d->kind == SCT_PASS) {
		int a = find_slot(s, d->a);
		if (a >= 0)
			t0 = gs_texrender_get_texture(s->slots[a].tr);
	}
	if (!t0)
		t0 = fallback;
	if (!t0)
		return;

	gs_texrender_reset(s->out);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	if (gs_texrender_begin_with_color_space(s->out, s->cx, s->cy, GS_CS_SRGB)) {
		struct vec4 clear;
		vec4_zero(&clear);
		gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
		gs_ortho(0.0f, (float)s->cx, 0.0f, (float)s->cy, -100.0f, 100.0f);
		const bool prev_srgb = gs_framebuffer_srgb_enabled();
		gs_enable_framebuffer_srgb(true);
		if (interp) {
			gs_effect_set_texture_srgb(s->p.image0, t0);
			gs_effect_set_texture_srgb(s->p.image1, t1);
			gs_effect_set_texture(s->p.flow01, sb->f01);
			gs_effect_set_texture(s->p.flow10, sb->f10);
			gs_effect_set_float(s->p.alpha, alpha);
			gs_effect_set_float(s->p.occl_on, s->occl_on ? 1.0f : 0.0f);
			struct vec2 fpx;
			vec2_set(&fpx, (float)s->fw, (float)s->fh);
			gs_effect_set_vec2(s->p.flow_px, &fpx);
			gs_effect_set_float(s->p.fallback_on, s->fallback_on ? 1.0f : 0.0f);
			struct vec2 spx;
			vec2_set(&spx, (float)s->cx, (float)s->cy);
			gs_effect_set_vec2(s->p.src_px, &spx);
			gs_effect_set_float(s->p.frame_bad, s->fallback_on ? sb->frame_bad : 0.0f);
			if (s->fallback_on && sb->frame_bad > 0.5f)
				s->n_frame_bad++;
			while (gs_effect_loop(s->effect, "Interp"))
				gs_draw_sprite(t0, 0, s->cx, s->cy);
			s->n_interp++;
			sc_live_generated(s, os_gettime_ns());
			if (d->mode == SCT_MODE_PAN)
				s->n_pan++;
			else if (d->mode == SCT_MODE_CADENCE)
				s->n_cad++;
			else if (d->mode == SCT_MODE_FILL)
				s->n_fill++;
		} else {
			gs_effect_t *def = obs_get_base_effect(OBS_EFFECT_DEFAULT);
			gs_effect_set_texture_srgb(gs_effect_get_param_by_name(def, "image"), t0);
			gs_effect_set_float(gs_effect_get_param_by_name(def, "multiplier"), 1.0f);
			while (gs_effect_loop(def, "Draw"))
				gs_draw_sprite(t0, 0, s->cx, s->cy);
			s->n_pass++;
		}
		gs_enable_framebuffer_srgb(prev_srgb);
		gs_texrender_end(s->out);
		s->have_output = true;
#ifdef FG_DEV_TOOLS
		if (interp)
			maybe_stage_sample(s, t0, t1, alpha, (int)d->mode, sb->motion, sb->cons,
					   s->fallback_on ? sb->frame_bad : 0.0f, sb->dev_cost);
#endif
	}
	gs_blend_state_pop();
}

/* same color handling as OBS gpu-delay draw_frame(), for an SRGB frame */
static void draw_out(struct msm *s)
{
	gs_texture_t *tex = gs_texrender_get_texture(s->out);
	if (!tex)
		return;
	const enum gs_color_space current_space = gs_get_color_space();
	const char *tech = "Draw";
	float multiplier = 1.0f;
	if (current_space == GS_CS_709_SCRGB) {
		tech = "DrawMultiply";
		multiplier = obs_get_video_sdr_white_level() / 80.0f;
	}
	gs_effect_t *effect = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	const bool previous = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(true);
	gs_effect_set_texture_srgb(gs_effect_get_param_by_name(effect, "image"), tex);
	gs_effect_set_float(gs_effect_get_param_by_name(effect, "multiplier"), multiplier);
	while (gs_effect_loop(effect, tech))
		gs_draw_sprite(tex, 0, s->cx, s->cy);
	gs_enable_framebuffer_srgb(previous);
}

/* ---------------- per tick ---------------- */

static void log_stats(struct msm *s, uint64_t now)
{
	double secs = (double)(now - s->stats_start) / 1e9;
	double avg_wait = s->n_new + s->n_repeat ? s->wait_sum / (double)(s->n_new + s->n_repeat) : 0.0;
	/* Overload guard: a wait this long on every frame means the optical flow can't keep up
	 * at these settings and OBS is losing frames. Two windows in a row: drop the motion
	 * analysis width to 1280 (the default) and say so. */
	if (avg_wait > OVERLOAD_WAIT_MS && s->fw > OVERLOAD_W && !s->overload_limit) {
		if (++s->overload_windows >= 2) {
			s->overload_limit = true;
			s->reinit = true;
			obs_log(LOG_WARNING,
				"[%s] The optical flow can't keep up at optical flow width %u (OBS waited %.1f ms per "
				"frame and was losing frames). Using width %d instead. To avoid this, set Optical "
				"flow resolution (width) to 1280, or use a coarser Motion detail or a faster Optical flow quality.",
				obs_source_get_name(s->context), s->fw, avg_wait, OVERLOAD_W);
		}
	} else {
		s->overload_windows = 0;
	}
	double avg_flowcpu = s->flowcpu_n ? s->flowcpu_sum / (double)s->flowcpu_n : 0.0;
	const char *cal = s->calib.sign ? "done" : "waiting for camera motion";
	struct dstr msg = {0};
	dstr_printf(&msg,
		    "Last %.0f s: %u new frames, %u repeated, %u smoothed (pan %u, timing %u, fill %u), "
		    "%u shown as-is (%u of them real frames chosen to avoid ghosting), %u scene cuts, "
		    "%u blended because the motion was unreliable. "
		    "GPU wait avg %.2f ms, max %.2f ms. CPU work per frame avg %.2f ms, max %.2f ms. "
		    "Flow direction calibration: %s.",
		    secs, s->n_new, s->n_repeat, s->n_interp, s->n_pan, s->n_cad, s->n_fill, s->n_pass, s->n_snapped,
		    s->n_cuts, s->n_frame_bad, avg_wait, s->wait_max, avg_flowcpu, s->flowcpu_max, cal);
	obs_log(LOG_INFO, "[%s] %s", obs_source_get_name(s->context), msg.array);
	set_status(s, "%s", msg.array);
	obs_log(LOG_INFO,
		"[%s] Repeated frames by run length (1 / 2 / 3 / 4 / 5+ in a row): filled %u/%u/%u/%u/%u of "
		"%u/%u/%u/%u/%u.",
		obs_source_get_name(s->context), s->run_filled[1], s->run_filled[2], s->run_filled[3], s->run_filled[4],
		s->run_filled[5], s->run_total[1], s->run_total[2], s->run_total[3], s->run_total[4], s->run_total[5]);
	memset(s->run_total, 0, sizeof(s->run_total));
	memset(s->run_filled, 0, sizeof(s->run_filled));
	if (s->od)
		obs_log(LOG_INFO, "[%s] Motion measured only when needed: optical flow ran for %u of %u frames.",
			obs_source_get_name(s->context), s->n_od_flows, s->n_new + s->n_repeat);
	if (s->n_times) {
		/* where each frame's GPU time goes: a frame every 16.7 ms needs the total under that */
		double n = (double)s->n_times;
		obs_log(LOG_INFO,
			"[%s] GPU time per frame (%u frames with optical flow): before the optical flow avg %.2f ms "
			"(max %.2f), optical flow engine avg %.2f ms (max %.2f), after it avg %.2f ms (max %.2f). "
			"Total avg %.2f ms, max %.2f ms.",
			obs_source_get_name(s->context), s->n_times, s->t_pre_sum / n, s->t_pre_max, s->t_eng_sum / n,
			s->t_eng_max, s->t_post_sum / n, s->t_post_max, (s->t_pre_sum + s->t_eng_sum + s->t_post_sum) / n,
			s->t_tot_max);
	}
	dstr_free(&msg);
#ifdef FG_DEV_TOOLS
	/* development builds: where the render thread's time went */
	obs_log(LOG_INFO,
		"[%s] Timing (%s): whole filter avg %.2f ms, max %.2f ms. Queueing GPU work avg %.2f ms, max %.2f ms. "
		"GPU work already done when needed: %u of %u frames. Optical flow: %s. Motion agreement avg %.3f.",
		obs_source_get_name(s->context), s->flush_on ? "early start on" : "early start off",
		s->n_ticks ? s->render_sum / (double)s->n_ticks : 0.0, s->render_max,
		s->n_ticks ? s->submit_sum / (double)s->n_ticks : 0.0, s->submit_max, s->n_ready, s->n_collect,
		s->gpu ? sc_gpu_flow_mode(s->gpu) : "-", s->cons_n ? s->cons_sum / (double)s->cons_n : 0.0);
#ifdef FG_AB_FLOW
	/* comparison build: every 2 windows switch between two calls, one call, one call + hints */
	if (++s->ab_window % 2 == 0) {
		static const bool modes[3][2] = {{false, false}, {true, false}, {true, true}};
		s->ab_mode = (s->ab_mode + 1) % 3;
		sc_gpu_prefer(modes[s->ab_mode][0], modes[s->ab_mode][1]);
		s->reinit = true;
	}
#endif
	{
		uint64_t total = 0, acc = 0, sum = 0;
		int p50 = -1, p90 = -1, p99 = -1;
		for (int i = 0; i < 256; i++) {
			total += s->cost_hist[i];
			sum += s->cost_hist[i] * (uint64_t)i;
		}
		for (int i = 0; i < 256 && total; i++) {
			acc += s->cost_hist[i];
			if (p50 < 0 && acc * 2 >= total)
				p50 = i;
			if (p90 < 0 && acc * 10 >= total * 9)
				p90 = i;
			if (p99 < 0 && acc * 100 >= total * 99)
				p99 = i;
		}
		if (total)
			obs_log(LOG_INFO,
				"[%s] NVIDIA matching cost (0-255, lower = better): average %.1f, half below %d, 90%% below %d, "
				"99%% below %d.",
				obs_source_get_name(s->context), (double)sum / (double)total, p50, p90, p99);
		else
			obs_log(LOG_INFO, "[%s] NVIDIA matching cost: not available on this GPU/driver.",
				obs_source_get_name(s->context));
		memset(s->cost_hist, 0, sizeof(s->cost_hist));
	}
#endif
	s->submit_sum = s->submit_max = s->render_sum = s->render_max = 0;
	s->n_ready = s->n_collect = 0;
	s->cons_sum = 0;
	s->cons_n = 0;
	s->stats_start = now;
	s->n_ticks = s->n_new = s->n_repeat = s->n_interp = s->n_pass = 0;
	s->n_pan = s->n_cad = s->n_fill = s->n_cuts = s->n_snapped = 0;
	s->n_frame_bad = 0;
	s->wait_sum = s->wait_max = 0;
	s->flowcpu_sum = s->flowcpu_max = 0;
	s->flowcpu_n = 0;
	s->n_times = 0;
	s->n_od_flows = 0;
	s->t_pre_sum = s->t_pre_max = s->t_eng_sum = s->t_eng_max = s->t_post_sum = s->t_post_max = 0;
	s->t_tot_max = 0;
}

/* Whether a frame is new (not a repeat of the last one), from the GPU's changed-pixel
 * count or the frame's gray image; keeps the gray image for the next frame's check. */
static bool frame_is_new(struct msm *s, bool has_changed, uint32_t gpu_changed, const uint8_t *gray_cur)
{
	/* repeat detection: the GPU counts the changed pixels when it can (gpu_checks) */
	size_t changed = (size_t)s->fw * s->fh; /* nothing to compare with: treat as new */
	if (s->have_prev_gray) {
		if (has_changed)
			changed = gpu_changed;
		else if (gray_cur && !s->gpu_checks)
			/* the exact count is only needed for the diagnostic trace */
			changed = sfm_count_changed_limit(gray_cur, s->prev_gray, s->fw, s->fw, s->fh, DUP_MIN_DELTA,
							  s->tracing ? (size_t)-1 : DUP_MIN_PIXELS);
	}
	s->last_changed = (uint32_t)changed;
	bool is_new = changed >= DUP_MIN_PIXELS;
	if (!s->gpu_checks && gray_cur)
		memcpy(s->prev_gray, gray_cur, (size_t)s->fw * s->fh);
	s->have_prev_gray = true;
	return is_new;
}

static void add_gpu_stats(struct msm *s, const struct sc_gpu_result *r, double copy_ms)
{
	s->wait_sum += r->wait_ms;
	if (r->wait_ms > s->wait_max)
		s->wait_max = r->wait_ms;
	if (r->has_times) {
		double pre = r->t_pre_ms + copy_ms;
		double tot = pre + r->t_engine_ms + r->t_post_ms;
		s->n_times++;
		s->t_pre_sum += pre;
		s->t_eng_sum += r->t_engine_ms;
		s->t_post_sum += r->t_post_ms;
		if (pre > s->t_pre_max)
			s->t_pre_max = pre;
		if (r->t_engine_ms > s->t_eng_max)
			s->t_eng_max = r->t_engine_ms;
		if (r->t_post_ms > s->t_post_max)
			s->t_post_max = r->t_post_ms;
		if (tot > s->t_tot_max)
			s->t_tot_max = tot;
	}
	s->n_collect++;
	if (r->was_ready)
		s->n_ready++;
}

/* Motion analysis of a frame (r: its optical flow results, or NULL when none was made)
 * and handing it to the timing engine. */
static void analyze_push(struct msm *s, int pending_slot, int64_t pending_tick, bool is_new,
			 const struct sc_gpu_result *rp)
{
	struct sc_gpu_result none;
	if (!rp) {
		memset(&none, 0, sizeof(none));
		rp = &none;
	}
	const struct sc_gpu_result r = *rp;
	uint64_t cpu_t0 = os_gettime_ns();
	double gx = 0, gy = 0;
	bool conf = true, cut = false;
	struct slot *sl = &s->slots[pending_slot];
	sl->has_flow = false;
	sl->prep_pending = false;
	sl->motion = 0.0f;
	sl->cons = 1.0f;
	sl->frame_bad = 0.0f;

#ifdef FG_DEV_TOOLS
	if (is_new && r.has_flow && r.cost) {
		const size_t n = (size_t)r.ow * r.oh;
		if (!sl->dev_cost)
			sl->dev_cost = bmalloc(n);
		memcpy(sl->dev_cost, r.cost, n);
		for (size_t i = 0; i < n; i += 4)
			s->cost_hist[r.cost[i]]++;
	}
#endif
	if (is_new && r.has_flow) {
		/* motion analysis runs on its own fixed-size grid (see init_gpu); the full-detail
		 * flow is only used for building the frames */
		const uint8_t *a_fwd = r.fwd, *a_bwd = r.bwd;
		size_t a_pitch = r.flow_pitch;
		uint32_t a_ow = r.ow, a_oh = r.oh;
		if (r.has_avg) { /* already averaged on the GPU */
			a_fwd = r.avg_fwd;
			a_bwd = r.avg_bwd;
			a_pitch = (size_t)s->owa * 4;
			a_ow = s->owa;
			a_oh = s->oha;
		} else if (s->ana_k > 1) {
			sfm_downsample_raw(r.fwd, r.flow_pitch, r.ow, r.oh, s->ana_k, s->rawa_fwd, s->owa, s->oha);
			sfm_downsample_raw(r.bwd, r.flow_pitch, r.ow, r.oh, s->ana_k, s->rawa_bwd, s->owa, s->oha);
			a_fwd = s->rawa_fwd;
			a_bwd = s->rawa_bwd;
			a_pitch = (size_t)s->owa * 4;
			a_ow = s->owa;
			a_oh = s->oha;
		}
		/* how much is moving: gates the whole-frame blend and picks sample frames */
		if (s->fallback_on || s->sample_active)
			sl->motion = (float)sfm_mean_motion(a_fwd, a_pitch, a_ow, a_oh);
		float sign = s->calib.sign ? (float)s->calib.sign : 1.0f;
		double tol = 1.0 * (double)s->fw / SFM_ENGINE_WIDTH;
		struct sfm_motion m = sfm_global_motion(a_fwd, a_pitch, a_ow, a_oh, sign, tol, s->scratch);
		double scale = SFM_ENGINE_WIDTH / (double)s->fw;
		gx = m.x * scale;
		gy = m.y * scale;
		conf = m.confidence > 0.5;

		if (!s->calib.sign && r.has_gray) {
			struct sfm_motion mb =
				sfm_global_motion(a_bwd, a_pitch, a_ow, a_oh, 1.0f, tol, s->scratch);
			/* the vote itself requires one direction to match clearly better, so
			 * mostly-uniform motion is enough (depth-heavy games rarely reach 50%) */
			if (mb.confidence > 0.3) {
				sfm_calib_add(&s->calib,
					      sfm_sign_vote(r.gray_prev, r.gray_cur, s->fw, s->fw, s->fh, mb.x, mb.y));
				if (s->calib.sign) {
					obs_log(LOG_INFO, "[%s] flow direction calibrated (%+d after %d/%d votes), saved",
						obs_source_get_name(s->context), s->calib.sign, s->calib.plus,
						s->calib.minus);
					save_sign(s->calib.sign);
				}
			}
		}
		if (s->calib.sign) {
			double cons =
				sfm_fb_consistency(a_fwd, a_bwd, a_pitch, a_ow, a_oh, (float)s->calib.sign, tol,
						   (double)(s->grid * s->ana_k));
			cut = sfm_cut_check(&s->cut, cons);
			if (cut)
				s->n_cuts++;
			sl->cons = (float)cons;
			s->cons_sum += cons;
			s->cons_n++;
			/* Almost nothing agrees (a scene cut, or motion too chaotic to track): if this
			 * pair is still filled (Fill only does that), show a plain blend, never frames
			 * warped along meaningless motion. */
			sl->frame_bad = cut ? 1.0f : 0.0f;
			if (!cut) {
				if (s->rel_n >= 5) { /* compare with the recent normal (median) */
					float tmp[RELIABILITY_HIST];
					memcpy(tmp, s->rel_hist, sizeof(float) * (size_t)s->rel_n);
					qsort(tmp, (size_t)s->rel_n, sizeof(float), cmp_float);
					float normal = tmp[s->rel_n / 2];
					if (normal > 0.05f) {
						double rel = cons / normal;
						double t = (RELIABILITY_NONE - rel) / (RELIABILITY_NONE - RELIABILITY_FULL);
						t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
						double m = (double)sl->motion * 1280.0 / (double)s->fw;
						double g = (m - FAST_MOTION_NONE) / (FAST_MOTION_FULL - FAST_MOTION_NONE);
						g = g < 0.0 ? 0.0 : (g > 1.0 ? 1.0 : g);
						sl->frame_bad = (float)(t * t * (3.0 - 2.0 * t) * g * g * (3.0 - 2.0 * g));
					}
				}
				s->rel_hist[s->rel_pos] = (float)cons;
				s->rel_pos = (s->rel_pos + 1) % RELIABILITY_HIST;
				if (s->rel_n < RELIABILITY_HIST)
					s->rel_n++;
			}
			if (!s->gpu_direct) { /* fallback: upload the CPU copy as is (no conversion on the CPU) */
				gs_texture_set_image(sl->r01, r.fwd, (uint32_t)r.flow_pitch, false);
				gs_texture_set_image(sl->r10, r.bwd, (uint32_t)r.flow_pitch, false);
			}
			sl->prep_pending = true; /* most frames are never interpolated from (Fill only) */
			sl->has_flow = true;
		}
	}
	double cpu_ms = (double)(os_gettime_ns() - cpu_t0) / 1e6;
	s->flowcpu_sum += cpu_ms;
	s->flowcpu_n++;
	if (cpu_ms > s->flowcpu_max)
		s->flowcpu_max = cpu_ms;

	if (is_new) {
		sl->used = true;
		sl->id = pending_tick;
		s->n_new++;
	} else {
		s->n_repeat++;
	}
	sc_live_frame(s, is_new, os_gettime_ns());
	sct_push(&s->eng, pending_tick, is_new, gx, gy, conf, cut);
	if (s->tracing && s->trace_n < TRACE_TICKS) {
		struct trace_row *row = &s->trace[s->trace_n++];
		memset(row, 0, sizeof(*row));
		row->tick = pending_tick;
		row->is_new = is_new;
		row->conf = conf;
		row->cut = cut;
		row->gx = gx;
		row->gy = gy;
		row->changed = s->last_changed;
	}
	s->have_pushed = true;
	s->last_pushed = pending_tick;
}


static bool collect_pending(struct msm *s)
{
	struct sc_gpu_result r;
	if (s->pq_n <= 0)
		return true;
	const int pending_slot = s->pq_slot[0];
	const int64_t pending_tick = s->pq_tick[0];
	pq_pop(s);
	if (!sc_gpu_collect(s->gpu, &r))
		return false;
	add_gpu_stats(s, &r, 0.0);
	bool is_new = frame_is_new(s, r.has_changed, r.changed, r.gray_cur);
	sc_gpu_commit(s->gpu, is_new);
	analyze_push(s, pending_slot, pending_tick, is_new, &r);
	return true;
}

/* ---- on-demand motion (Fill missing frames only): see sc_gpu_od_* ---- */

/* the oldest frame is done: collect its optical flow if it had any, analyze, push */
static bool od_finish(struct msm *s)
{
	struct sc_gpu_result r;
	const int slot = s->pq_slot[0];
	const int64_t tick = s->pq_tick[0];
	const bool is_new = s->pq_new[0], had_flow = s->pq_flow[0];
	const double copy_ms = s->pq_copy_ms[0];
	pq_pop(s);
	if (had_flow) {
		if (!sc_gpu_collect(s->gpu, &r))
			return false;
		add_gpu_stats(s, &r, copy_ms);
		analyze_push(s, slot, tick, is_new, &r);
	} else {
		analyze_push(s, slot, tick, is_new, NULL);
	}
	return true;
}

/* last tick's frame: is it new, and does it need motion (a new frame right after repeats)? */
static bool od_decide(struct msm *s)
{
	int q = s->pq_n - 1; /* the newest entry: the frame copied last tick */
	if (q < 0 || s->pq_decided[q])
		return true;
	struct sc_gpu_copy_result c;
	if (!sc_gpu_od_copy_collect(s->gpu, s->pq_copy[q], &c))
		return false;
	s->wait_sum += c.wait_ms;
	if (c.wait_ms > s->wait_max)
		s->wait_max = c.wait_ms;
	bool is_new = frame_is_new(s, c.has_changed, c.changed, c.gray_cur);
	/* until the flow direction is calibrated, every new frame helps calibrate it */
	bool need = is_new && (s->od_after_repeat || s->calib.sign == 0);
	int queued = sc_gpu_od_decide(s->gpu, s->pq_copy[q], is_new, need, s->calib.sign == 0,
				      s->gpu_direct ? s->pq_slot[q] : -1);
	if (queued < 0)
		return false;
	s->od_after_repeat = !is_new;
	s->pq_decided[q] = true;
	s->pq_new[q] = is_new;
	s->pq_flow[q] = queued == 1;
	s->pq_copy_ms[q] = c.has_times ? c.t_copy_ms : 0.0;
	if (queued == 1)
		s->n_od_flows++;
	return true;
}

static void write_trace(struct msm *s)
{
	struct dstr csv = {0};
	char name[64];
#ifdef _WIN32
	SYSTEMTIME lt; /* KERNEL32, always present */
	GetLocalTime(&lt);
	snprintf(name, sizeof(name), "trace-%04u%02u%02u-%02u%02u%02u.csv", lt.wYear, lt.wMonth, lt.wDay, lt.wHour,
		 lt.wMinute, lt.wSecond);
#else
	time_t now = time(NULL);
	struct tm lt;
	localtime_r(&now, &lt);
	strftime(name, sizeof(name), "trace-%Y%m%d-%H%M%S.csv", &lt);
#endif

	dstr_printf(&csv, "# Grouwdi-OBS-OptiFlowFG %s trace: source %ux%u, flow %ux%u, delay %d frames, lookahead %d\n",
		    PLUGIN_VERSION, s->cx, s->cy, s->fw, s->fh, s->delay_frames, s->eng.lookahead);
	dstr_cat(&csv, "tick,new,gx,gy,conf,cut,kind,a,b,alpha,mode,changed_pixels\n");
	for (int i = 0; i < s->trace_n; i++) {
		const struct trace_row *r = &s->trace[i];
		dstr_catf(&csv, "%lld,%d,%.9g,%.9g,%d,%d,%d,%lld,%lld,%.9g,%d,%u\n", (long long)r->tick, r->is_new,
			  r->gx, r->gy, r->conf, r->cut, r->has_d ? (int)r->d.kind : 0,
			  r->has_d ? (long long)r->d.a : 0LL, r->has_d ? (long long)r->d.b : 0LL,
			  r->has_d ? r->d.alpha : 0.0, r->has_d ? (int)r->d.mode : 0, r->changed);
	}

	char *dir = obs_module_config_path("");
	char *path = obs_module_config_path(name);
	bool ok = false;
	if (dir && path) {
		os_mkdirs(dir);
		ok = os_quick_write_utf8_file(path, csv.array, csv.len, false);
	}
	if (ok) {
		obs_log(LOG_INFO, "[%s] diagnostic trace saved: %s", obs_source_get_name(s->context), path);
		set_status(s, "Diagnostic trace saved: %s", path);
	} else {
		obs_log(LOG_WARNING, "[%s] could not save diagnostic trace to %s", obs_source_get_name(s->context),
			path ? path : "(no path)");
		set_status(s, "Could not save the diagnostic trace (see the OBS log).");
	}
	bfree(dir);
	bfree(path);
	dstr_free(&csv);
	s->tracing = false;
	s->trace_n = 0;
}

static void msm_render(void *data, gs_effect_t *unused)
{
	UNUSED_PARAMETER(unused);
	struct msm *s = data;
	obs_source_t *target = obs_filter_get_target(s->context);
	obs_source_t *parent = obs_filter_get_parent(s->context);

	s->active = false;
	if (!target || !parent || !s->cx || !s->cy || s->failed) {
		obs_source_skip_video_filter(s->context);
		return;
	}
	const enum gs_color_space pref[] = {GS_CS_SRGB};
	if (obs_source_get_color_space(target, 1, pref) != GS_CS_SRGB) {
		set_status(s, "Paused: the source is HDR. Only SDR sources are supported.");
		obs_source_skip_video_filter(s->context);
		return;
	}
	if (s->processed) {
		if (s->have_output) {
			s->active = true;
			draw_out(s);
		} else {
			obs_source_skip_video_filter(s->context);
		}
		return;
	}
	s->processed = true;
	const uint64_t render_t0 = os_gettime_ns();

	if (!s->ready) {
		if (!init_gpu(s)) {
			free_gpu(s);
			s->failed = true;
			obs_source_skip_video_filter(s->context);
			return;
		}
		s->ready = true;
		s->last_render_tick = s->tick - 1;
	}
	if (s->tick != s->last_render_tick + 1) /* source was hidden for a while */
		reset_pipeline(s);
	s->last_render_tick = s->tick;

	if (s->trace_request && !s->tracing) {
		s->trace_request = false;
		if (!s->trace)
			s->trace = bmalloc(sizeof(struct trace_row) * TRACE_TICKS);
		s->trace_n = 0;
		s->tracing = true;
		set_status(s, "Recording a 60-second diagnostic trace... keep playing normally.");
		obs_log(LOG_INFO, "[%s] diagnostic trace started", obs_source_get_name(s->context));
	}
	if (s->tracing && s->trace_n >= TRACE_TICKS)
		write_trace(s);

	if (s->recalib_request) {
		s->recalib_request = false;
		save_sign(0);
		memset(&s->calib, 0, sizeof(s->calib));
		set_status(s, "Recalibrating flow direction: pan the camera for a few seconds.");
		obs_log(LOG_INFO, "[%s] recalibration requested, waiting for camera motion",
			obs_source_get_name(s->context));
	}

	/* 1. results from last tick (two ticks ago when the GPU works 2 frames ahead; on demand,
	 * one more: a frame is decided a tick after its copy, then its motion gets 'depth' ticks) */
	bool gpu_ok = true;
	if (s->od) {
		if (s->pq_n >= s->lag)
			gpu_ok = od_finish(s);
		gpu_ok = gpu_ok && od_decide(s);
	} else if (s->pq_n >= s->depth) {
		gpu_ok = collect_pending(s);
	}
	if (!gpu_ok) {
		set_status(s, "GPU error: %s", sc_gpu_error(s->gpu));
		obs_log(LOG_ERROR, "[%s] %s", obs_source_get_name(s->context), sc_gpu_error(s->gpu));
		free_gpu(s);
		s->failed = true;
		obs_source_skip_video_filter(s->context);
		return;
	}

	/* 2. capture this tick and queue its GPU work */
	int slot = alloc_slot(s);
	if (slot < 0) { /* should not happen; start over rather than drop frames silently */
		reset_pipeline(s);
		slot = alloc_slot(s);
	}
	capture_source(s, target, parent, s->slots[slot].tr);
	gs_texture_t *cur_tex = gs_texrender_get_texture(s->slots[slot].tr);
	if (cur_tex) {
		draw_gray(s, cur_tex, s->gray, s->fw, s->fh);
		draw_gray(s, cur_tex, s->thumb, SC_THUMB_W, SC_THUMB_H);
		gs_flush();
		const uint64_t submit_t0 = os_gettime_ns();
		int copy_id = -1;
		bool submitted;
		if (s->od) {
			copy_id = sc_gpu_od_copy(s->gpu, s->calib.sign == 0);
			submitted = copy_id >= 0;
		} else {
			submitted = sc_gpu_submit(s->gpu, s->calib.sign == 0, s->gpu_direct ? slot : -1);
		}
		const double submit_ms = (double)(os_gettime_ns() - submit_t0) / 1e6;
		s->submit_sum += submit_ms;
		if (submit_ms > s->submit_max)
			s->submit_max = submit_ms;
		if (!submitted) {
			set_status(s, "GPU error: %s", sc_gpu_error(s->gpu));
			obs_log(LOG_ERROR, "[%s] %s", obs_source_get_name(s->context), sc_gpu_error(s->gpu));
			free_gpu(s);
			s->failed = true;
			obs_source_skip_video_filter(s->context);
			return;
		}
		s->pq_slot[s->pq_n] = slot;
		s->pq_tick[s->pq_n] = s->tick;
		s->pq_copy[s->pq_n] = copy_id;
		s->pq_decided[s->pq_n] = !s->od;
		s->pq_new[s->pq_n] = false;
		s->pq_flow[s->pq_n] = false;
		s->pq_copy_ms[s->pq_n] = 0.0;
		s->pq_n++;
	}

	/* 3. decide and 4. draw */
	struct sct_decision d = {SCT_NONE, 0, 0, 0.0};
	if (s->have_pushed) {
		int64_t newest = s->last_pushed;
		int64_t k = newest - s->eng.lookahead;
		d = sct_decide(&s->eng, k, newest);
		free_old_slots(s, k);
		if (s->tracing && s->trace_n > 0 && s->trace[s->trace_n - 1].tick == newest) {
			s->trace[s->trace_n - 1].d = d;
			s->trace[s->trace_n - 1].has_d = true;
		}
	}
	uint32_t interp_before = s->n_interp;
	render_output(s, &d, cur_tex);
	if (s->have_pushed) {
		int run = sct_run_length(&s->eng, s->last_pushed - s->eng.lookahead, s->last_pushed);
		if (run > 0) {
			int b = run > 5 ? 5 : run;
			s->run_total[b]++;
			if (s->n_interp != interp_before)
				s->run_filled[b]++;
		}
	}

	s->n_ticks++;
	uint64_t now = os_gettime_ns();
	const double render_ms = (double)(now - render_t0) / 1e6;
	s->render_sum += render_ms;
	if (render_ms > s->render_max)
		s->render_max = render_ms;
	if (now - s->stats_start >= (uint64_t)STATS_SECONDS * 1000000000ULL)
		log_stats(s, now);

	if (s->have_output) {
		s->active = true;
		draw_out(s);
	} else {
		obs_source_skip_video_filter(s->context);
	}
}

static void msm_tick(void *data, float seconds)
{
	UNUSED_PARAMETER(seconds);
	struct msm *s = data;
	obs_source_t *target = obs_filter_get_target(s->context);

	s->processed = false;
	s->tick++;

	uint32_t cx = target ? obs_source_get_base_width(target) : 0;
	uint32_t cy = target ? obs_source_get_base_height(target) : 0;
	bool resized = cx != s->cx || cy != s->cy;
	if (resized || s->reinit) {
		s->reinit = false;
		s->cx = cx;
		s->cy = cy;
		obs_enter_graphics();
		free_gpu(s);
		obs_leave_graphics();
		s->failed = false;
	}
}

static enum gs_color_space msm_color_space(void *data, size_t count, const enum gs_color_space *preferred)
{
	struct msm *s = data;
	if (!s->active)
		return count > 0 ? preferred[0] : GS_CS_SRGB;
	enum gs_color_space space = GS_CS_SRGB;
	for (size_t i = 0; i < count; ++i) {
		space = preferred[i];
		if (space == GS_CS_SRGB)
			break;
	}
	return space;
}

/* ---------------- OBS boilerplate ---------------- */

static const char *msm_name(void *unused)
{
	UNUSED_PARAMETER(unused);
	return obs_module_text("MotionSmoother");
}

static void msm_update(void *data, obs_data_t *settings)
{
	struct msm *s = data;
	s->delay_frames = (int)obs_data_get_int(settings, S_DELAY);
	if (s->delay_frames < 3)
		s->delay_frames = 3;
	if (s->delay_frames > SCT_MAX_LOOKAHEAD + 1)
		s->delay_frames = SCT_MAX_LOOKAHEAD + 1;
	s->quality = (int)obs_data_get_int(settings, S_QUALITY);
	s->flow_w_setting = (int)obs_data_get_int(settings, S_FLOW_W);
	if (s->flow_w_setting > FLOW_W_MAX) {
		/* not offered: fall back to the default */
		s->flow_w_setting = 1280;
		obs_data_set_int(settings, S_FLOW_W, 1280);
	}
	s->overload_limit = false; /* new settings get a fresh chance */
	s->overload_windows = 0;
	s->clean_on = obs_data_get_bool(settings, S_CLEAN);
	s->occl_on = obs_data_get_bool(settings, S_OCCL);
	s->fallback_on = obs_data_get_bool(settings, S_FALLBACK);
	long long gd = obs_data_get_int(settings, S_FLOW_GRID);
	s->grid_setting = (gd == 1 || gd == 2) ? (int)gd : 4;
	long long g = obs_data_get_int(settings, S_GHOST);
	s->snap = g == 0 ? 0.03 : (g == 2 ? 0.20 : 0.10);
	s->fill_only = g == 3;
	s->fill_setting = (int)obs_data_get_int(settings, S_FILL_MAX);
	if (s->fill_setting < SCT_FILL_REPEATS_DEFAULT)
		s->fill_setting = SCT_FILL_REPEATS_DEFAULT;
	if (s->fill_setting > SCT_FILL_REPEATS_MAX)
		s->fill_setting = SCT_FILL_REPEATS_MAX;
	s->depth_setting = obs_data_get_int(settings, S_GPU_AHEAD) >= 2 ? 2 : 1;
	s->od_setting = obs_data_get_bool(settings, S_ON_DEMAND);
	/* the engine sees delay - depth ticks ahead (results arrive depth ticks late), so it can
	 * bridge a gap of at most that; init_gpu repeats this once the depth in use is known */
	{
		int lag = s->depth_setting + (s->od_setting && s->fill_only && od_has_room(s, s->depth_setting) ? 1 : 0);
		s->fill_repeats = s->fill_setting < s->delay_frames - lag ? s->fill_setting : s->delay_frames - lag;
	}
	if (s->fill_repeats < 1)
		s->fill_repeats = 1;
	s->reinit = true;
}

static void *msm_create(obs_data_t *settings, obs_source_t *context)
{
	struct msm *s = bzalloc(sizeof(*s));
	s->context = context;
	pthread_mutex_init(&s->status_mutex, NULL);
	dstr_copy(&s->status, obs_module_text("MotionSmoother.Starting"));

	char *path = obs_module_file("motion-smoother.effect");
	obs_enter_graphics();
	s->effect = path ? gs_effect_create_from_file(path, NULL) : NULL;
	obs_leave_graphics();
	if (!s->effect)
		obs_log(LOG_ERROR, "could not load %s", path ? path : "motion-smoother.effect");
	else {
		s->p.alpha = gs_effect_get_param_by_name(s->effect, "alpha");
		s->p.clean_on = gs_effect_get_param_by_name(s->effect, "clean_on");
		s->p.flow01 = gs_effect_get_param_by_name(s->effect, "flow01");
		s->p.flow10 = gs_effect_get_param_by_name(s->effect, "flow10");
		s->p.flow_px = gs_effect_get_param_by_name(s->effect, "flow_px");
		s->p.flow_scale = gs_effect_get_param_by_name(s->effect, "flow_scale");
		s->p.image = gs_effect_get_param_by_name(s->effect, "image");
		s->p.image0 = gs_effect_get_param_by_name(s->effect, "image0");
		s->p.image1 = gs_effect_get_param_by_name(s->effect, "image1");
		s->p.occl_on = gs_effect_get_param_by_name(s->effect, "occl_on");
		s->p.raw_texel = gs_effect_get_param_by_name(s->effect, "raw_texel");
		s->p.rawflow = gs_effect_get_param_by_name(s->effect, "rawflow");
		s->p.src_texel = gs_effect_get_param_by_name(s->effect, "src_texel");
		s->p.fallback_on = gs_effect_get_param_by_name(s->effect, "fallback_on");
		s->p.src_px = gs_effect_get_param_by_name(s->effect, "src_px");
		s->p.frame_bad = gs_effect_get_param_by_name(s->effect, "frame_bad");
	}
	bfree(path);

	msm_update(s, settings);
	return s;
}

static void msm_destroy(void *data)
{
	struct msm *s = data;
	sc_live_release(s);
#ifdef FG_DEV_TOOLS
	/* let any sample frames still being written finish (a fraction of a second; at most 5 s) */
	for (int i = 0; i < 500 && g_sample_jobs > 0; i++)
		os_sleep_ms(10);
#endif
	obs_enter_graphics();
	free_gpu(s);
	gs_effect_destroy(s->effect);
	obs_leave_graphics();
	bfree(s->trace);
	pthread_mutex_destroy(&s->status_mutex);
	dstr_free(&s->status);
	bfree(s);
}

static void msm_defaults(obs_data_t *settings)
{
	obs_data_set_default_int(settings, S_DELAY, 3);
	obs_data_set_default_int(settings, S_QUALITY, SC_GPU_MEDIUM);
	obs_data_set_default_int(settings, S_FLOW_W, 1280);
	obs_data_set_default_int(settings, S_FLOW_GRID, 4);
	obs_data_set_default_bool(settings, S_CLEAN, true);
	obs_data_set_default_bool(settings, S_OCCL, false);
	obs_data_set_default_bool(settings, S_FALLBACK, true);
	obs_data_set_default_int(settings, S_GHOST, 3);
	obs_data_set_default_int(settings, S_FILL_MAX, SCT_FILL_REPEATS_DEFAULT);
	obs_data_set_default_int(settings, S_GPU_AHEAD, 1);
	obs_data_set_default_bool(settings, S_ON_DEMAND, true);
}

static bool msm_trace_clicked(obs_properties_t *props, obs_property_t *property, void *data)
{
	UNUSED_PARAMETER(props);
	UNUSED_PARAMETER(property);
	struct msm *s = data;
	s->trace_request = true;
	set_status(s, "Diagnostic trace requested: recording starts with the next frame (60 s).");
	return false;
}

#ifdef FG_DEV_TOOLS
static bool msm_samples_clicked(obs_properties_t *props, obs_property_t *property, void *data)
{
	UNUSED_PARAMETER(props);
	UNUSED_PARAMETER(property);
	struct msm *s = data;
	if (s->sample_active) /* one run at a time: extra presses are ignored */
		return false;
	s->sample_request = true;
	set_status(s, "Saving %d sample sets, about 1 per second: keep moving in the game...", SAMPLE_SETS);
	return false;
}
#endif

static bool msm_recalib_clicked(obs_properties_t *props, obs_property_t *property, void *data)
{
	UNUSED_PARAMETER(props);
	UNUSED_PARAMETER(property);
	struct msm *s = data;
	s->recalib_request = true;
	set_status(s, "Recalibration requested: pan the camera for a few seconds.");
	return false;
}

static obs_properties_t *msm_properties(void *data)
{
	struct msm *s = data;
	obs_properties_t *props = obs_properties_create();
	obs_property_t *p;

	p = obs_properties_add_int_slider(props, S_DELAY, obs_module_text("MotionSmoother.Delay"), 3,
					  SCT_MAX_LOOKAHEAD + 1, 1);
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.Delay.Tooltip"));

	p = obs_properties_add_list(props, S_QUALITY, obs_module_text("MotionSmoother.Quality"), OBS_COMBO_TYPE_LIST,
				    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Quality.Fast"), SC_GPU_FAST);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Quality.Medium"), SC_GPU_MEDIUM);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Quality.Slow"), SC_GPU_SLOW);

	p = obs_properties_add_list(props, S_GHOST, obs_module_text("MotionSmoother.Ghost"), OBS_COMBO_TYPE_LIST,
				    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Ghost.Smooth"), 0);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Ghost.Balanced"), 1);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Ghost.Sharp"), 2);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Ghost.FillOnly"), 3);
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.Ghost.Tooltip"));

	p = obs_properties_add_list(props, S_FILL_MAX, obs_module_text("MotionSmoother.FillMax"), OBS_COMBO_TYPE_LIST,
				    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.FillMax.2"), 2);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.FillMax.3"), 3);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.FillMax.4"), 4);
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.FillMax.Tooltip"));

	p = obs_properties_add_list(props, S_GPU_AHEAD, obs_module_text("MotionSmoother.GpuAhead"),
				    OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.GpuAhead.1"), 1);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.GpuAhead.2"), 2);
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.GpuAhead.Tooltip"));
	p = obs_properties_add_bool(props, S_ON_DEMAND, obs_module_text("MotionSmoother.OnDemand"));
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.OnDemand.Tooltip"));

	p = obs_properties_add_list(props, S_FLOW_W, obs_module_text("MotionSmoother.FlowWidth"), OBS_COMBO_TYPE_LIST,
				    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, "640", 640);
	obs_property_list_add_int(p, "960", 960);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.FlowWidth.Default"), 1280);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.FlowWidth.High"), 1920);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.FlowWidth.Full"), 2560);
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.FlowWidth.Tooltip"));

	p = obs_properties_add_list(props, S_FLOW_GRID, obs_module_text("MotionSmoother.Detail"), OBS_COMBO_TYPE_LIST,
				    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Detail.4"), 4);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Detail.2"), 2);
	obs_property_list_add_int(p, obs_module_text("MotionSmoother.Detail.1"), 1);
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.Detail.Tooltip"));

	p = obs_properties_add_bool(props, S_CLEAN, obs_module_text("MotionSmoother.Clean"));
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.Clean.Tooltip"));
	p = obs_properties_add_bool(props, S_FALLBACK, obs_module_text("MotionSmoother.Fallback"));
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.Fallback.Tooltip"));
	p = obs_properties_add_bool(props, S_OCCL, obs_module_text("MotionSmoother.Occl"));
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.Occl.Tooltip"));

	obs_properties_add_button(props, S_TRACE, obs_module_text("MotionSmoother.RecordTrace"), msm_trace_clicked);
#ifdef FG_DEV_TOOLS
	p = obs_properties_add_button(props, S_SAMPLES, obs_module_text("MotionSmoother.Samples"), msm_samples_clicked);
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.Samples.Tooltip"));
#endif
	p = obs_properties_add_button(props, S_RECALIB, obs_module_text("MotionSmoother.Recalibrate"),
				      msm_recalib_clicked);
	obs_property_set_long_description(p, obs_module_text("MotionSmoother.Recalibrate.Tooltip"));

	if (s) {
		pthread_mutex_lock(&s->status_mutex);
		p = obs_properties_add_text(props, S_STATUS, s->status.array, OBS_TEXT_INFO);
		pthread_mutex_unlock(&s->status_mutex);
		obs_property_text_set_info_word_wrap(p, true);
	}
	return props;
}

struct obs_source_info motion_smoother_filter = {
	.id = "capture_motion_smoother_filter",
	.type = OBS_SOURCE_TYPE_FILTER,
	.output_flags = OBS_SOURCE_VIDEO,
	.get_name = msm_name,
	.create = msm_create,
	.destroy = msm_destroy,
	.update = msm_update,
	.get_defaults = msm_defaults,
	.get_properties = msm_properties,
	.video_tick = msm_tick,
	.video_render = msm_render,
	.video_get_color_space = msm_color_space,
};

#endif /* _WIN32 || SC_TEST_HARNESS */
