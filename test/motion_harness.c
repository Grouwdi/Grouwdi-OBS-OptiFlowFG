/* Copyright (C) 2026 Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 * Part of Grouwdi-OBS-OptiFlowFG. GPL-2.0-or-later, see LICENSE. */
/*
 * Runs the real motion-smoother-filter.c against a simulated capture source.
 * OBS graphics calls and the NVIDIA GPU layer (sc-gpu) are replaced with mocks
 * that model a camera panning over a scene, so the filter's orchestration
 * (slots, calibration, decisions, what reaches the shader) can be checked.
 */
#include <obs-module.h>
#include <graphics/vec2.h>
#include <graphics/vec4.h>
#include <util/dstr.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sc-flowmath.h"
#include "sc-kernels-body.h" /* the GPU check math, run on the CPU like the real kernels */
#include "sc-gpu.h"
#include "sc-timing.h"

/* ================= simulated world ================= */
#define CX 1280
#define CY 720
static double g_world_pos; /* true camera position of the frame on the "card" now */
static int g_world_content; /* id of that frame (same id = identical image) */
static int g_nvidia_sign = 1; /* which flow convention the mock driver uses */
#define MAXT 20000
#define MAXT_DECL MAXT
static bool g_parallax; /* top half of the picture moves 3x faster (depth) */
static int g_cut_content = -1; /* content id where a scene cut happens */
static int g_cross_cut; /* interpolations that blended across the cut */
static bool g_talking; /* still picture, only a small patch changes per frame (hands, mouth) */
static int g_shown_content[MAXT_DECL];
static uint64_t g_now_ns;

/* ================= mock textures ================= */
struct gs_texture {
	int content;
	double pos;
	bool is_flow;
	float flow_uv_x; /* center vector, after upload (RG32F) or the prep pass */
	int uploads;
	bool rg16;  /* raw NVIDIA flow texture */
	int raw_x;  /* its center vector, raw units */
};
struct gs_texture_render {
	struct gs_texture tex;
};
struct gs_effect {
	int dummy;
};
struct gs_effect_param {
	const char *name;
};
struct obs_source {
	int dummy;
};

static struct obs_source g_target, g_filter;
static struct gs_effect g_effect, g_default_effect;
static struct gs_texture_render *g_cur_tr; /* texrender being rendered into */
static int g_skips, g_submits, g_out_draws;

/* what the output render bound */
static struct gs_texture *g_b_image, *g_b_image0, *g_b_image1, *g_b_flow01;
static float g_b_alpha;
static const char *g_tech;
static bool g_in_out_render;

/* recorded output: position shown per tick */
static double g_shown[MAXT];
static double g_truth_at[MAXT]; /* input position seen by OBS at each tick */
static int g_nshown;
static int g_interp_draws, g_interp_bad_flow;

/* ================= OBS / graphics stubs ================= */
const char *PLUGIN_NAME = "Grouwdi-OBS-OptiFlowFG";
const char *PLUGIN_VERSION = "test";
static char g_last_log[2048];
static char g_all_log[1 << 16]; /* every log line since the last reset */
void obs_log(int level, const char *fmt, ...)
{
	va_list a;
	va_start(a, fmt);
	vsnprintf(g_last_log, sizeof(g_last_log), fmt, a);
	va_end(a);
	size_t used = strlen(g_all_log);
	if (used + strlen(g_last_log) + 2 < sizeof(g_all_log)) {
		strcat(g_all_log, g_last_log);
		strcat(g_all_log, "\n");
	}
	(void)level;
}
void blogva(int l, const char *f, va_list a) { (void)l; (void)f; (void)a; }
void blog(int l, const char *f, ...) { (void)l; (void)f; }
uint64_t os_gettime_ns(void) { return g_now_ns; }
const char *obs_module_text(const char *k) { return k; }
obs_module_t *obs_current_module(void) { return NULL; }
char *obs_find_module_file(obs_module_t *m, const char *f) { (void)m; return bstrdup(f); }
void obs_enter_graphics(void) {}
void obs_leave_graphics(void) {}
gs_effect_t *gs_effect_create_from_file(const char *f, char **e) { (void)f; (void)e; return &g_effect; }
void gs_effect_destroy(gs_effect_t *e) { (void)e; }
obs_source_t *obs_filter_get_target(const obs_source_t *f) { (void)f; return &g_target; }
obs_source_t *obs_filter_get_parent(const obs_source_t *f) { (void)f; return &g_target; }
uint32_t obs_source_get_base_width(obs_source_t *s) { (void)s; return CX; }
uint32_t obs_source_get_base_height(obs_source_t *s) { (void)s; return CY; }
const char *obs_source_get_name(const obs_source_t *s) { (void)s; return "Capture Card"; }
uint32_t obs_source_get_output_flags(const obs_source_t *s) { (void)s; return OBS_SOURCE_ASYNC_VIDEO; }
enum gs_color_space obs_source_get_color_space(obs_source_t *s, size_t n, const enum gs_color_space *p)
{ (void)s; (void)n; (void)p; return GS_CS_SRGB; }
void obs_source_skip_video_filter(obs_source_t *f) { (void)f; g_skips++; }
void obs_source_default_render(obs_source_t *s) { (void)s; }
void obs_source_video_render(obs_source_t *s)
{
	(void)s;
	if (g_cur_tr) {
		g_cur_tr->tex.content = g_world_content;
		g_cur_tr->tex.pos = g_world_pos;
	}
}
int gs_get_device_type(void) { return GS_DEVICE_DIRECT3D_11; }
void *gs_get_device_obj(void) { return (void *)0x1234; }
gs_texrender_t *gs_texrender_create(enum gs_color_format f, enum gs_zstencil_format z)
{ (void)f; (void)z; return calloc(1, sizeof(struct gs_texture_render)); }
void gs_texrender_destroy(gs_texrender_t *t) { free(t); }
void gs_texrender_reset(gs_texrender_t *t) { (void)t; }
bool gs_texrender_begin_with_color_space(gs_texrender_t *t, uint32_t cx, uint32_t cy, enum gs_color_space sp)
{ (void)cx; (void)cy; (void)sp; g_cur_tr = t; return true; }
void gs_texrender_end(gs_texrender_t *t) { (void)t; g_cur_tr = NULL; }
gs_texture_t *gs_texrender_get_texture(const gs_texrender_t *t) { return t ? (gs_texture_t *)&t->tex : NULL; }
gs_texture_t *gs_texture_create(uint32_t w, uint32_t h, enum gs_color_format f, uint32_t l, const uint8_t **d,
				uint32_t fl)
{
	(void)w; (void)h; (void)l; (void)d; (void)fl;
	struct gs_texture *t = calloc(1, sizeof(*t));
	t->is_flow = f == GS_RG32F;
	t->rg16 = f == GS_RG16;
	return t;
}
void gs_texture_destroy(gs_texture_t *t) { free(t); }
void *gs_texture_get_obj(gs_texture_t *t) { return t; }
static uint32_t g_ow, g_oh;
void gs_texture_set_image(gs_texture_t *t, const uint8_t *data, uint32_t linesize, bool flip)
{
	(void)flip;
	if (t->rg16) { /* CPU fallback path: raw int16 pairs as NVIDIA wrote them */
		int16_t v;
		memcpy(&v, data + (size_t)(g_oh / 2) * linesize + (size_t)(g_ow / 2) * 4, 2);
		t->raw_x = v;
		t->uploads++;
		return;
	}
	const float *f = (const float *)data;
	size_t c = (size_t)(g_oh / 2) * (linesize / sizeof(float)) + (g_ow / 2) * 2;
	t->flow_uv_x = f[c];
	t->uploads++;
}
void gs_blend_state_push(void) {}
void gs_blend_state_pop(void) {}
void gs_blend_function(enum gs_blend_type a, enum gs_blend_type b) { (void)a; (void)b; }
void gs_clear(uint32_t c, const struct vec4 *col, float d, uint8_t s) { (void)c; (void)col; (void)d; (void)s; }
void gs_ortho(float l, float r, float t, float b, float n, float f) { (void)l; (void)r; (void)t; (void)b; (void)n; (void)f; }
gs_texture_t *gs_get_render_target(void) { return NULL; }
gs_zstencil_t *gs_get_zstencil_target(void) { return NULL; }
static struct gs_texture *g_rt; /* plain render target (gray, thumbnail, comparison downscales) */
void gs_set_render_target(gs_texture_t *t, gs_zstencil_t *z) { (void)z; g_rt = t; }
void gs_viewport_push(void) {}
void gs_viewport_pop(void) {}
void gs_projection_push(void) {}
void gs_projection_pop(void) {}
void gs_matrix_push(void) {}
void gs_matrix_pop(void) {}
void gs_matrix_identity(void) {}
void gs_set_viewport(int x, int y, int w, int h) { (void)x; (void)y; (void)w; (void)h; }
static bool g_srgb;
bool gs_framebuffer_srgb_enabled(void) { return g_srgb; }
void gs_enable_framebuffer_srgb(bool e) { g_srgb = e; }
void gs_flush(void) {}
enum gs_color_space gs_get_color_space(void) { return GS_CS_SRGB; }
float obs_get_video_sdr_white_level(void) { return 300.0f; }
gs_effect_t *obs_get_base_effect(enum obs_base_effect e) { (void)e; return &g_default_effect; }
static struct gs_effect_param P_image = {"image"}, P_image0 = {"image0"}, P_image1 = {"image1"},
			      P_flow01 = {"flow01"}, P_flow10 = {"flow10"}, P_alpha = {"alpha"}, P_other = {"x"},
			      P_raw = {"rawflow"}, P_scale = {"flow_scale"};
static struct gs_texture *g_b_raw;
static float g_b_scale_x;
static int g_prep_draws;
gs_eparam_t *gs_effect_get_param_by_name(const gs_effect_t *e, const char *n)
{
	(void)e;
	if (!strcmp(n, "image"))
		return &P_image;
	if (!strcmp(n, "image0"))
		return &P_image0;
	if (!strcmp(n, "image1"))
		return &P_image1;
	if (!strcmp(n, "flow01"))
		return &P_flow01;
	if (!strcmp(n, "flow10"))
		return &P_flow10;
	if (!strcmp(n, "alpha"))
		return &P_alpha;
	if (!strcmp(n, "rawflow"))
		return &P_raw;
	if (!strcmp(n, "flow_scale"))
		return &P_scale;
	return &P_other;
}
static void bind(gs_eparam_t *p, gs_texture_t *t)
{
	if (p == &P_image)
		g_b_image = t;
	else if (p == &P_image0)
		g_b_image0 = t;
	else if (p == &P_image1)
		g_b_image1 = t;
	else if (p == &P_flow01)
		g_b_flow01 = t;
	else if (p == &P_raw)
		g_b_raw = t;
}
void gs_effect_set_texture(gs_eparam_t *p, gs_texture_t *t) { bind(p, t); }
void gs_effect_set_texture_srgb(gs_eparam_t *p, gs_texture_t *t) { bind(p, t); }
void gs_effect_set_float(gs_eparam_t *p, float v)
{
	if (p == &P_alpha)
		g_b_alpha = v;
}
void gs_effect_set_vec2(gs_eparam_t *p, const struct vec2 *v)
{
	if (p == &P_scale)
		g_b_scale_x = v->x;
}
static int g_loop_state;
bool gs_effect_loop(gs_effect_t *e, const char *tech)
{
	(void)e;
	g_tech = tech;
	g_loop_state = !g_loop_state;
	return g_loop_state;
}
static struct gs_texrender *g_out_tr_seen;
void gs_draw_sprite(gs_texture_t *tex, uint32_t flip, uint32_t w, uint32_t h)
{
	(void)flip; (void)w; (void)h;
	if (!g_cur_tr && g_rt && !strcmp(g_tech, "FlowPrep")) {
		/* raw int16 (1/32 px) -> UV units with the calibrated sign */
		if (g_b_raw && g_b_raw->uploads) {
			g_rt->flow_uv_x = (float)g_b_raw->raw_x * g_b_scale_x;
			g_rt->uploads++;
		}
		g_prep_draws++;
		return;
	}
	if (!g_cur_tr) {
		/* comparison downscale: a plain copy into a render target */
		if (g_rt && !strcmp(g_tech, "Draw") && g_b_image) {
			g_rt->pos = g_b_image->pos;
			g_rt->content = g_b_image->content;
		}
		return; /* final draw to screen, or the gray/thumbnail passes */
	}
	/* drawing into a texrender that is not a history slot = the output render */
	if (!strcmp(g_tech, "Interp")) {
		double a = g_b_alpha;
		g_cur_tr->tex.pos = (1 - a) * g_b_image0->pos + a * g_b_image1->pos;
		g_cur_tr->tex.content = a < 0.5 ? g_b_image0->content : g_b_image1->content;
		g_interp_draws++;
		if (g_cut_content >= 0 && g_b_image0->content < g_cut_content && g_b_image1->content >= g_cut_content)
			g_cross_cut++;
		/* flow bound must be the upload for the pair image0 -> image1:
		   uv_x = f01 = prev - cur (scene moves), in flow px / flow_w */
		double expect = (g_b_image0->pos - g_b_image1->pos) / 1280.0; /* center row = slow layer */
		if (!g_b_flow01 || g_b_flow01->uploads == 0 || fabs(g_b_flow01->flow_uv_x - expect) > 1e-4)
			g_interp_bad_flow++;
	} else if (!strcmp(g_tech, "Draw")) {
		g_cur_tr->tex.pos = g_b_image->pos;
		g_cur_tr->tex.content = g_b_image->content;
	}
	(void)tex;
}
/* properties / settings */
static bool g_cal_exists;
static long long g_cal_sign, g_cal_pending;
static int g_cal_saves;
static long long g_old_cal_sign; /* calibration saved under the old name (Grouwdi-OBS-FrameGen) */
static bool g_reading_old;
static long long g_set_delay = 4;
static long long g_set_ghost = 1;
static long long g_set_fill = 2;
static long long g_set_grid = 4;
/* MH_GPU_AHEAD=2 runs every scenario with the GPU working 2 frames ahead; the delay is
 * raised by one so the engine sees exactly as far ahead as in the normal run */
static long long g_set_ahead = 1;
/* MH_OD=1: motion only when needed (Fill missing frames only); one more tick of delay keeps
 * the engine's view the same */
static bool g_set_od = false;
static bool g_od_raw_delay = false; /* test the delay exactly as set (no automatic +1) */
long long obs_data_get_int(obs_data_t *d, const char *n)
{
	(void)d;
	if (!strcmp(n, "ghost_vs_smooth"))
		return g_set_ghost;
	if (!strcmp(n, "delay_frames"))
		return g_set_delay + g_set_ahead - 1 + (g_set_od && g_set_ghost == 3 && !g_od_raw_delay ? 1 : 0);
	if (!strcmp(n, "gpu_frames_ahead"))
		return g_set_ahead;
	if (!strcmp(n, "fill_max_repeats"))
		return g_set_fill;
	if (!strcmp(n, "flow_detail"))
		return g_set_grid;
	if (!strcmp(n, "flow_width"))
		return 1280;
	if (!strcmp(n, "flow_sign"))
		return g_reading_old ? g_old_cal_sign : g_cal_sign;
	return SC_GPU_MEDIUM;
}
void obs_data_set_default_int(obs_data_t *d, const char *n, long long v) { (void)d; (void)n; (void)v; }
obs_properties_t *obs_properties_create(void) { return NULL; }
obs_property_t *obs_properties_add_int_slider(obs_properties_t *p, const char *a, const char *b, int c, int d, int e)
{ (void)p; (void)a; (void)b; (void)c; (void)d; (void)e; return NULL; }
void obs_property_set_long_description(obs_property_t *p, const char *s) { (void)p; (void)s; }
obs_property_t *obs_properties_add_list(obs_properties_t *p, const char *a, const char *b, enum obs_combo_type t,
					enum obs_combo_format f)
{ (void)p; (void)a; (void)b; (void)t; (void)f; return NULL; }
size_t obs_property_list_add_int(obs_property_t *p, const char *n, long long v) { (void)p; (void)n; (void)v; return 0; }
obs_property_t *obs_properties_add_text(obs_properties_t *p, const char *a, const char *b, enum obs_text_type t)
{ (void)p; (void)a; (void)b; (void)t; return NULL; }
void obs_property_text_set_info_word_wrap(obs_property_t *p, bool w) { (void)p; (void)w; }
static obs_property_clicked_t g_button_cb, g_recalib_cb, g_samples_cb;
static bool g_set_clean = true, g_set_occl = false, g_set_fallback = true;
bool obs_data_get_bool(obs_data_t *d, const char *n)
{
	(void)d;
	if (!strcmp(n, "flow_cleanup"))
		return g_set_clean;
	if (!strcmp(n, "occlusion_blend"))
		return g_set_occl;
	if (!strcmp(n, "motion_fallback"))
		return g_set_fallback;
	if (!strcmp(n, "motion_on_demand"))
		return g_set_od;
	return false;
}
void obs_data_set_default_bool(obs_data_t *d, const char *n, bool v) { (void)d; (void)n; (void)v; }
obs_property_t *obs_properties_add_bool(obs_properties_t *p, const char *n, const char *d)
{ (void)p; (void)n; (void)d; return NULL; }
obs_property_t *obs_properties_add_button(obs_properties_t *p, const char *n, const char *t, obs_property_clicked_t cb)
{
	(void)p; (void)t;
	if (!strcmp(n, "recalibrate"))
		g_recalib_cb = cb;
	else if (!strcmp(n, "save_samples"))
		g_samples_cb = cb;
	else
		g_button_cb = cb;
	return NULL;
}
/* saved calibration file (calibration.json) */
static struct { int dummy; } g_cal_data;
obs_data_t *obs_data_create(void) { return (obs_data_t *)&g_cal_data; }
obs_data_t *obs_data_create_from_json_file(const char *p)
{
	if (p && strstr(p, "/Grouwdi-OBS-FrameGen/")) {
		g_reading_old = g_old_cal_sign != 0;
		return g_reading_old ? (obs_data_t *)&g_cal_data : NULL;
	}
	return g_cal_exists ? (obs_data_t *)&g_cal_data : NULL;
}
void obs_data_release(obs_data_t *d) { (void)d; g_reading_old = false; }
void obs_data_set_int(obs_data_t *d, const char *n, long long v) { (void)d; if (!strcmp(n, "flow_sign")) g_cal_pending = v; }
bool obs_data_save_json_safe(obs_data_t *d, const char *f, const char *t, const char *b)
{
	(void)d; (void)f; (void)t; (void)b;
	g_cal_sign = g_cal_pending;
	g_cal_exists = true;
	g_cal_saves++;
	return true;
}
static const char *g_cfg_prefix = ""; /* sample frames are real files under this folder */
char *obs_module_get_config_path(obs_module_t *m, const char *f)
{
	(void)m;
	size_t n = strlen(g_cfg_prefix) + strlen(f) + 1;
	char *p = bmalloc(n);
	snprintf(p, n, "%s%s", g_cfg_prefix, f);
	return p;
}
void obs_source_update_properties(obs_source_t *s) { (void)s; }
int os_mkdirs(const char *p)
{
	if (p && !strncmp(p, "/tmp/mh_cfg/", 12)) { /* sample folders: real */
		char cmd[600];
		snprintf(cmd, sizeof(cmd), "mkdir -p '%s'", p);
		return system(cmd) == 0 ? 0 : -1;
	}
	return 0;
}
void os_sleep_ms(uint32_t ms) { (void)ms; }
static char *g_written;
static size_t g_written_len;
bool os_quick_write_utf8_file(const char *path, const char *str, size_t len, bool marker)
{
	(void)marker;
	if (path && !strncmp(path, "/tmp/mh_cfg/", 12)) { /* sample info files: real files */
		FILE *fp = fopen(path, "wb");
		if (!fp)
			return false;
		fwrite(str, 1, len, fp);
		fclose(fp);
		return true;
	}
	bfree(g_written);
	g_written = bmemdup(str, len + 1);
	g_written[len] = 0;
	g_written_len = len;
	return true;
}

/* stage surfaces: a "copy" of the texture, read back as a solid image whose red
 * channel is the frame's content id and green its position (for the sample test) */
struct gs_stage_surface {
	uint32_t w, h;
	int content;
	double pos;
	uint8_t *buf;
};
static int g_stage_maps;
gs_stagesurf_t *gs_stagesurface_create(uint32_t w, uint32_t h, enum gs_color_format f)
{
	(void)f;
	struct gs_stage_surface *st = calloc(1, sizeof(*st));
	st->w = w;
	st->h = h;
	st->buf = malloc((size_t)w * h * 4);
	return st;
}
void gs_stagesurface_destroy(gs_stagesurf_t *st)
{
	if (st)
		free(st->buf);
	free(st);
}
void gs_stage_texture(gs_stagesurf_t *st, gs_texture_t *t)
{
	st->content = t->content;
	st->pos = t->pos;
}
bool gs_stagesurface_map(gs_stagesurf_t *st, uint8_t **data, uint32_t *ls)
{
	for (size_t i = 0; i < (size_t)st->w * st->h; i++) {
		st->buf[i * 4 + 0] = (uint8_t)st->content;
		st->buf[i * 4 + 1] = (uint8_t)((long)lround(st->pos) & 255);
		st->buf[i * 4 + 2] = 7;
		st->buf[i * 4 + 3] = 255;
	}
	*data = st->buf;
	*ls = st->w * 4;
	g_stage_maps++;
	return true;
}
void gs_stagesurface_unmap(gs_stagesurf_t *st) { (void)st; }

/* ================= mock NVIDIA GPU layer ================= */
#define FW 1280
#define FH 720
#define OW ((FW + 3) / 4)
#define OH ((FH + 3) / 4)
struct mjob {
	int od_pre; /* on demand: the copy job holding this frame (-1: none) */
	bool sub_flow, sub_gray, sub_counted, sub_reduced, sub_full, sub_gray_host;
	int sub_cur;
	uint32_t count;
	uint8_t thumb[SC_THUMB_W * SC_THUMB_H];
	uint8_t fwd[FW * 4 * FH], bwd[FW * 4 * FH], afwd[FW * 4 * FH], abwd[FW * 4 * FH];
	uint8_t gray[2][FW * FH];
};
struct sc_gpu {
	int cur, ref;
	double pos[4]; /* position of the gray frame in each input slot (4 used on demand) */
	int content[4];
	bool sub_flow, sub_gray, submitted;
	int sub_cur, sub_ref;
	uint8_t thumb[SC_THUMB_W * SC_THUMB_H];
	uint8_t fwd[FW * 4 * FH], bwd[FW * 4 * FH]; /* big enough for a 1x1 grid */
	uint32_t grid;
	bool fallback;
	struct gs_texture *ft01[SC_MAX_FLOW_TARGETS], *ft10[SC_MAX_FLOW_TARGETS];
	int n_ft;
	uint8_t gray[2][FW * FH];
	/* GPU motion checks (emulated with the kernel bodies) */
	bool checks;
	uint32_t ak, owa, oha;
	int md;
	uint8_t dgray[2][FW * FH];
	int dg;
	bool dg_prev, sub_counted, sub_reduced, sub_full, sub_gray_host;
	uint32_t count;
	uint8_t afwd[FW * 4 * FH], abwd[FW * 4 * FH];
	/* queued jobs: each submit's results are copied here, collect reads the oldest */
	int depth, wj, rj, inflight, last_cur;
	struct mjob *job[SC_GPU_MAX_DEPTH];
	/* on demand: copy jobs (each frame), decided a tick later */
	bool od;
	int od_ref, pre_w;
	bool job_inflight[SC_GPU_MAX_DEPTH];
	int job_slots[SC_GPU_MAX_DEPTH][2];
	struct mpre {
		bool submitted, undecided, gray_host, counted;
		int slot;
		uint32_t count;
		uint8_t thumb[SC_THUMB_W * SC_THUMB_H];
		uint8_t gray[FW * FH];
	} pre[4];
};
static uint8_t g_tex_row[8192 * 2];
static double g_fw_scale = 1.0; /* flow width in use / FW: the engine reports motion in its own pixels */
static void fill_raw(uint8_t *raw, double px)
{
	px *= g_fw_scale;
	for (int i = 0; i < (int)(g_ow * g_oh); i++) {
		int row = i / (int)g_ow;
		double v = (g_parallax && row < (int)g_oh / 2) ? px * 3.0 : px;
		int16_t vx = (int16_t)lround(v * 32.0), vy = 0;
		memcpy(raw + i * 4, &vx, 2);
		memcpy(raw + i * 4 + 2, &vy, 2);
	}
}
static int g_noisy_small; /* noise of a few pixels: low agreement with little motion (effects) */
static void fill_noise(uint8_t *raw)
{
	for (int i = 0; i < (int)(g_ow * g_oh); i++) {
		int16_t vx = (int16_t)((rand() % 200 - 100) * 32), vy = (int16_t)((rand() % 100 - 50) * 32);
		memcpy(raw + i * 4, &vx, 2);
		memcpy(raw + i * 4 + 2, &vy, 2);
	}
}
/* small: up to +-8 px (effects with little motion); otherwise x3, like a very fast camera swing */
static void scale_noise(uint8_t *raw)
{
	for (int i = 0; i < (int)(g_ow * g_oh) * 2; i++) {
		int16_t v;
		memcpy(&v, raw + i * 2, 2);
		v = g_noisy_small ? (int16_t)(v % 256) : (int16_t)(v * 3);
		memcpy(raw + i * 2, &v, 2);
	}
}
static void fill_gray(uint8_t *g, double pos, int content)
{
	for (int y = 0; y < FH; y++) {
		/* same depth layout as fill_raw: top half moves 3x */
		double p = (g_parallax && y < FH / 2) ? pos * 3.0 : pos;
		int off = (int)(lround(p) % 8192);
		for (int x = 0; x < FW; x++)
			g[y * FW + x] = g_tex_row[(x + off + y * 7) % 8192];
	}
	if (g_talking) { /* a 24x24 patch (0.06% of the picture) changes every frame */
		for (int y = 340; y < 364; y++)
			for (int x = 620; x < 644; x++)
				g[y * FW + x] = (uint8_t)(content * 53 + x + y);
	}
}
static double g_mock_wait_ms; /* how long collect "waited" for the GPU */
static int g_gpu_fail; /* 0 ok, else the enum sc_gpu_fail value to simulate */
static int g_noisy_period, g_noisy_pairs;
static uint32_t g_mock_finest = 1; /* finest grid the mock GPU supports (4 = Turing) */
static uint32_t g_created_grid;
struct sc_gpu *sc_gpu_create(void *d, void *gt, void *tt, uint32_t fw, uint32_t fh, uint32_t grid,
			     enum sc_gpu_quality q, char *e, size_t el, enum sc_gpu_fail *why)
{
	(void)d; (void)gt; (void)tt; (void)q;
	if (g_gpu_fail) {
		*why = (enum sc_gpu_fail)g_gpu_fail;
		snprintf(e, el, "%s", g_gpu_fail == SC_GPU_FAIL_NOT_NVIDIA ? "AMD Radeon RX 7900 XTX"
									    : "Optical flow session create failed: status 2");
		return NULL;
	}
	*why = SC_GPU_FAIL_OTHER;
	struct sc_gpu *g = calloc(1, sizeof(*g));
	g->ref = -1;
	g->depth = 1;
	g->last_cur = -1;
	g->od_ref = -1;
	for (int j = 0; j < SC_GPU_MAX_DEPTH; j++)
		g->job[j] = calloc(1, sizeof(struct mjob));
	g->grid = grid;
	if (grid < g_mock_finest) {
		g->grid = 4;
		g->fallback = true;
	}
	g_created_grid = g->grid;
	g_fw_scale = (double)fw / FW;
	g_ow = (fw + g->grid - 1) / g->grid; /* like the real engine: one vector per grid cell */
	g_oh = (fh + g->grid - 1) / g->grid;
	return g;
}
static int g_max_inflight, g_overqueued;
void sc_gpu_destroy(struct sc_gpu *g)
{
	if (!g)
		return;
	for (int j = 0; j < SC_GPU_MAX_DEPTH; j++)
		free(g->job[j]);
	free(g);
}
int sc_gpu_set_depth(struct sc_gpu *g, int depth)
{
	if (g->inflight)
		return g->depth;
	g->depth = depth >= 2 ? 2 : 1;
	g->wj = g->rj = 0;
	g->ref = -1;
	g->cur = 0;
	g->last_cur = -1;
	return g->depth;
}
int sc_gpu_depth(const struct sc_gpu *g) { return g->depth; }
int sc_gpu_inflight(const struct sc_gpu *g) { return g->inflight; }
uint32_t sc_gpu_grid(const struct sc_gpu *g) { return g->grid; }
static bool g_mock_direct = true; /* CUDA accepts the flow textures */
static int g_direct_copies;
bool sc_gpu_set_flow_targets(struct sc_gpu *g, void *const *t01, void *const *t10, int n)
{
	if (!g_mock_direct)
		return false;
	for (int i = 0; i < n; i++) {
		g->ft01[i] = t01[i];
		g->ft10[i] = t10[i];
	}
	g->n_ft = n;
	return true;
}
bool sc_gpu_grid_fallback(const struct sc_gpu *g) { return g->fallback; }
static bool g_mock_checks = true; /* the GPU motion checks load and pass their self-test */
static int g_gpu_counts, g_gpu_averages;
bool sc_gpu_enable_checks(struct sc_gpu *g, uint32_t k, uint32_t owa, uint32_t oha, int min_delta)
{
	if (!g_mock_checks)
		return false;
	g->checks = true;
	g->ak = k ? k : 1;
	g->owa = owa;
	g->oha = oha;
	g->md = min_delta;
	g->dg = 0;
	g->dg_prev = false;
	return true;
}
bool sc_gpu_checks_on(const struct sc_gpu *g) { return g->checks; }
static void mock_flow(struct sc_gpu *g, int flow_target)
{
	if (g->sub_flow) {
		double pc = g->pos[g->cur], pr = g->pos[g->ref];
		/* convention H+: in(p) = ref(p + E). fwd: in=prev ref=cur -> E = prev - cur */
		bool across_cut = g_cut_content >= 0 && g->content[g->ref] < g_cut_content &&
				  g->content[g->cur] >= g_cut_content;
		if (across_cut) { /* flow is meaningless across a scene cut */
			fill_noise(g->fwd);
			fill_noise(g->bwd);
		} else {
			fill_raw(g->fwd, g_nvidia_sign * (pr - pc));
			fill_raw(g->bwd, g_nvidia_sign * (pc - pr));
			if (g_noisy_period && g->content[g->cur] % g_noisy_period == 0) {
				/* too-fast motion: the engine returns garbage for half the picture */
				size_t half = (size_t)g_ow * 4 * (g_oh / 2);
				uint8_t *tmp = malloc((size_t)g_ow * 4 * g_oh);
				fill_noise(tmp);
				scale_noise(tmp);
				memcpy(g->fwd, tmp, half);
				fill_noise(tmp);
				scale_noise(tmp);
				memcpy(g->bwd, tmp, half);
				free(tmp);
				g_noisy_pairs++;
			}
		}
		if (g->sub_gray)
			fill_gray(g->gray[0], pr, g->content[g->ref]);
		if (flow_target >= 0) { /* GPU copy straight into the slot's raw textures */
			size_t c = ((size_t)(g_oh / 2) * g_ow + g_ow / 2) * 4;
			int16_t v0, v1;
			memcpy(&v0, g->fwd + c, 2);
			memcpy(&v1, g->bwd + c, 2);
			g->ft01[flow_target]->raw_x = v0;
			g->ft01[flow_target]->uploads++;
			g->ft10[flow_target]->raw_x = v1;
			g->ft10[flow_target]->uploads++;
			g_direct_copies++;
		}
		g->sub_reduced = g->checks && g->ak > 1;
		if (g->sub_reduced) {
			for (uint32_t ya = 0; ya < g->oha; ya++)
				for (uint32_t xa = 0; xa < g->owa; xa++) {
					sck_reduce_cell(g->fwd, (size_t)g_ow * 4, g_ow, g_oh, g->ak, g->afwd, g->owa, xa, ya);
					sck_reduce_cell(g->bwd, (size_t)g_ow * 4, g_ow, g_oh, g->ak, g->abwd, g->owa, xa, ya);
				}
			g_gpu_averages++;
		}
		g->sub_full = !g->sub_reduced || flow_target < 0;
		if (!g->sub_full) { /* not copied to the CPU: poison so a stray read shows up */
			memset(g->fwd, 0xEE, sizeof(g->fwd));
			memset(g->bwd, 0xEE, sizeof(g->bwd));
		}
	}
}

static void mock_store_job(struct sc_gpu *g, int od_pre)
{
	/* the job's results, as they would land in its own host buffers */
	struct mjob *jb = g->job[g->wj];
	jb->od_pre = od_pre;
	jb->sub_flow = g->sub_flow;
	jb->sub_gray = g->sub_gray;
	jb->sub_counted = g->sub_counted;
	jb->sub_reduced = g->sub_reduced;
	jb->sub_full = g->sub_full;
	jb->sub_gray_host = g->sub_gray_host;
	jb->sub_cur = g->sub_cur;
	jb->count = g->count;
	memcpy(jb->thumb, g->thumb, sizeof(jb->thumb));
	memcpy(jb->fwd, g->fwd, sizeof(jb->fwd));
	memcpy(jb->bwd, g->bwd, sizeof(jb->bwd));
	memcpy(jb->afwd, g->afwd, sizeof(jb->afwd));
	memcpy(jb->abwd, g->abwd, sizeof(jb->abwd));
	memcpy(jb->gray, g->gray, sizeof(jb->gray));
	g->last_cur = g->cur;
	g->wj = (g->wj + 1) % SC_GPU_MAX_DEPTH;
	g->inflight++;
	if (g->inflight > g_max_inflight)
		g_max_inflight = g->inflight;
	g->submitted = true;
}


static int g_od_copies, g_od_flows, g_od_slot_clash;
bool sc_gpu_od_enable(struct sc_gpu *g, bool on)
{
	if (g->inflight)
		return g->od;
	g->od = on;
	g->od_ref = -1;
	g->pre_w = 0;
	memset(g->pre, 0, sizeof(g->pre));
	return on;
}
bool sc_gpu_od_active(const struct sc_gpu *g) { return g->od; }
static int mock_free_slot(const struct sc_gpu *g)
{
	bool busy[4] = {false};
	if (g->od_ref >= 0)
		busy[g->od_ref] = true;
	for (int p = 0; p < 4; p++)
		if (g->pre[p].undecided)
			busy[g->pre[p].slot] = true;
	for (int j = 0; j < SC_GPU_MAX_DEPTH; j++)
		if (g->job_inflight[j]) {
			busy[g->job_slots[j][0]] = true;
			busy[g->job_slots[j][1]] = true;
		}
	for (int i = 0; i < 4; i++)
		if (!busy[i])
			return i;
	return -1;
}
int sc_gpu_od_copy(struct sc_gpu *g, bool want_gray)
{
	g_submits++;
	int p = g->pre_w;
	struct mpre *pj = &g->pre[p];
	if (!g->od || pj->submitted || pj->undecided) {
		g_overqueued++;
		return -1;
	}
	int slot = mock_free_slot(g);
	if (slot < 0) {
		g_od_slot_clash++;
		return -1;
	}
	g->pos[slot] = g_world_pos;
	g->content[slot] = g_world_content;
	memset(pj->thumb, (uint8_t)(g_world_content * 37 + 11), sizeof(pj->thumb));
	pj->counted = false;
	if (g->checks) {
		fill_gray(g->dgray[g->dg], g_world_pos, g_world_content);
		if (g->dg_prev) {
			unsigned long long n = 0;
			for (uint32_t y = 0; y < FH; y++)
				for (unsigned sg = 0; sg < (FW + SCK_SEG - 1) / SCK_SEG; sg++)
					n += sck_count_segment(g->dgray[g->dg], g->dgray[1 - g->dg], FW, FW, y, sg, g->md);
			pj->count = (uint32_t)n;
			pj->counted = true;
			g_gpu_counts++;
		}
		g->dg = 1 - g->dg;
		g->dg_prev = true;
	}
	pj->gray_host = !g->checks || want_gray;
	if (pj->gray_host)
		fill_gray(pj->gray, g_world_pos, g_world_content);
	else
		memset(pj->gray, 0xEE, sizeof(pj->gray));
	pj->slot = slot;
	pj->submitted = true;
	pj->undecided = true;
	g->pre_w = (p + 1) % 4;
	g_od_copies++;
	return p;
}
bool sc_gpu_od_copy_collect(struct sc_gpu *g, int p, struct sc_gpu_copy_result *r)
{
	memset(r, 0, sizeof(*r));
	if (p < 0 || p >= 4 || !g->pre[p].submitted)
		return false;
	struct mpre *pj = &g->pre[p];
	pj->submitted = false;
	r->thumb = pj->thumb;
	r->gray_cur = pj->gray_host ? pj->gray : NULL;
	r->has_changed = pj->counted;
	r->changed = pj->count;
	r->was_ready = true;
	r->has_times = true;
	r->t_copy_ms = 1.0;
	return true;
}
int sc_gpu_od_decide(struct sc_gpu *g, int p, bool is_new, bool run_flow, bool want_gray, int flow_target)
{
	if (p < 0 || p >= 4 || !g->pre[p].undecided)
		return -1;
	int queued = 0;
	if (run_flow && g->od_ref >= 0) {
		if (g->inflight >= g->depth) {
			g_overqueued++;
			return -1;
		}
		g->ref = g->od_ref;
		g->cur = g->pre[p].slot;
		g->sub_flow = true;
		g->sub_gray = want_gray && g->pre[p].gray_host;
		g->sub_cur = g->cur;
		g->sub_ref = g->ref;
		g->sub_counted = g->sub_reduced = false;
		g->sub_full = true;
		g->sub_gray_host = false;
		g->job_inflight[g->wj] = true;
		g->job_slots[g->wj][0] = g->ref;
		g->job_slots[g->wj][1] = g->cur;
		mock_flow(g, flow_target);
		mock_store_job(g, p);
		g_od_flows++;
		queued = 1;
	}
	if (is_new)
		g->od_ref = g->pre[p].slot;
	g->pre[p].undecided = false;
	return queued;
}
void sc_gpu_od_reset(struct sc_gpu *g)
{
	for (int p = 0; p < 4; p++)
		g->pre[p].submitted = g->pre[p].undecided = false;
	g->od_ref = -1;
}
bool sc_gpu_submit(struct sc_gpu *g, bool want_gray, int flow_target)
{
	g_submits++;
	if (g->inflight >= g->depth) {
		g_overqueued++;
		return false;
	}
	if (g->depth > 1) {
		g->ref = g->last_cur;
		g->cur = g->last_cur >= 0 ? 1 - g->last_cur : 0;
	}
	g->pos[g->cur] = g_world_pos;
	g->content[g->cur] = g_world_content;
	memset(g->thumb, (uint8_t)(g_world_content * 37 + 11), sizeof(g->thumb));
	g->sub_flow = g->ref >= 0;
	g->sub_gray = want_gray && g->sub_flow;
	g->sub_cur = g->cur;
	g->sub_ref = g->ref;
	g->sub_counted = g->sub_reduced = false;
	g->sub_full = true;
	if (g->checks) {
		fill_gray(g->dgray[g->dg], g_world_pos, g_world_content);
		if (g->dg_prev) {
			unsigned long long n = 0;
			for (uint32_t y = 0; y < FH; y++)
				for (unsigned sg = 0; sg < (FW + SCK_SEG - 1) / SCK_SEG; sg++)
					n += sck_count_segment(g->dgray[g->dg], g->dgray[1 - g->dg], FW, FW, y, sg, g->md);
			g->count = (uint32_t)n;
			g->sub_counted = true;
			g_gpu_counts++;
		}
		g->dg = 1 - g->dg;
		g->dg_prev = true;
	}
	g->sub_gray_host = !g->checks || g->sub_gray;
	if (g->sub_gray_host)
		fill_gray(g->gray[1], g_world_pos, g_world_content);
	else
		memset(g->gray[1], 0xEE, sizeof(g->gray[1])); /* must not be read */
	mock_flow(g, flow_target);
	mock_store_job(g, -1);
	return true;
}
bool sc_gpu_collect(struct sc_gpu *g, struct sc_gpu_result *r)
{
	memset(r, 0, sizeof(*r));
	if (g->inflight <= 0)
		return false;
	struct mjob *jb = g->job[g->rj];
	g->job_inflight[g->rj] = false;
	g->rj = (g->rj + 1) % SC_GPU_MAX_DEPTH;
	g->inflight--;
	g->sub_cur = jb->sub_cur;
	g->sub_flow = jb->sub_flow;
	r->thumb = jb->thumb;
	r->has_flow = jb->sub_flow;
	r->fwd = jb->sub_flow && jb->sub_full ? jb->fwd : NULL;
	r->bwd = jb->sub_flow && jb->sub_full ? jb->bwd : NULL;
	r->flow_pitch = (size_t)g_ow * 4;
	r->ow = g_ow;
	r->oh = g_oh;
	r->has_avg = jb->sub_flow && jb->sub_reduced;
	r->avg_fwd = r->has_avg ? jb->afwd : NULL;
	r->avg_bwd = r->has_avg ? jb->abwd : NULL;
	r->has_changed = jb->sub_counted;
	r->changed = jb->count;
	r->was_ready = true;
	r->wait_ms = g_mock_wait_ms;
	r->has_gray = jb->sub_gray;
	r->gray_prev = jb->gray[0];
	r->gray_cur = jb->sub_gray_host ? jb->gray[1] : NULL;
	if (jb->od_pre >= 0) {
		const struct mpre *pj = &g->pre[jb->od_pre];
		r->thumb = pj->thumb;
		r->gray_cur = pj->gray_host ? pj->gray : NULL;
		r->has_gray = jb->sub_gray && r->gray_cur;
	}
	r->has_times = jb->sub_flow;
	r->t_pre_ms = 1.0;
	r->t_engine_ms = 2.0;
	r->t_post_ms = 3.0;
	return true;
}
void sc_gpu_commit(struct sc_gpu *g, bool was_new)
{
	if (g->depth > 1)
		return;
	if (was_new) {
		g->ref = g->sub_cur;
		g->cur = 1 - g->sub_cur;
	} else {
		g->cur = g->sub_cur;
	}
}
void sc_gpu_drop_reference(struct sc_gpu *g)
{
	g->ref = -1;
	g->cur = 0;
	g->last_cur = -1;
}
const char *sc_gpu_error(const struct sc_gpu *g) { (void)g; return "mock"; }
void sc_gpu_prefer(bool both, bool hints) { (void)both; (void)hints; }
const char *sc_gpu_flow_mode(const struct sc_gpu *g) { (void)g; return "mock"; }
static int g_flush_calls;
void sc_gpu_set_flush(struct sc_gpu *g, bool on) { (void)g; (void)on; g_flush_calls++; }

extern struct obs_source_info motion_smoother_filter;

/* ================= scenarios ================= */
static int g_press_samples_at = -1, g_press_again_at = -1;
static int fails;
#define CHECK(c, ...)                                     \
	do {                                              \
		printf((c) ? "  ok:   " : "  FAIL: "); \
		printf(__VA_ARGS__);                      \
		printf("\n");                             \
		if (!(c))                                 \
			fails++;                          \
	} while (0)

struct scenario {
	const char *name;
	double game_fps, card_fps;
	int seconds;
	int views; /* video_render calls per tick (preview + program + vertical canvas) */
	int hide_from, hide_to; /* ticks during which the source is not rendered */
	double speed; /* px per second */
};

static double irregularity(const double *p, int n, double *worst)
{
	/* step deviation from local average speed, like the Python reference */
	double sum = 0, mx = 0, mean_speed = 0;
	int cnt = 0;
	for (int i = 40; i + 1 < n; i++)
		mean_speed += fabs(p[i + 1] - p[i]);
	mean_speed /= (n - 41);
	for (int i = 44; i + 5 < n; i++) {
		double local = 0;
		for (int j = -4; j <= 4; j++)
			local += p[i + j + 1] - p[i + j];
		local /= 9;
		double dev = fabs((p[i + 1] - p[i]) - local);
		sum += dev;
		if (dev > mx)
			mx = dev;
		cnt++;
	}
	*worst = mx / mean_speed;
	return sum / cnt / mean_speed;
}

static void run(const struct scenario *sc, double *in_worst, double *out_worst)
{
	g_cal_exists = false; /* each scenario simulates a fresh PC (its own flow convention) */
	g_cal_sign = 0;
	g_skips = g_submits = g_interp_draws = g_interp_bad_flow = g_nshown = g_cross_cut = 0;
	g_now_ns = 1000000000ULL;
	void *f = motion_smoother_filter.create(NULL, &g_filter);
	int ticks = sc->seconds * 60;
	int last_content = -1;
	for (int t = 0; t < ticks; t++) {
		g_now_ns += 16666667ULL;
		/* what the card shows at this OBS tick */
		double t_tick = t / 60.0;
		double t_card = floor(t_tick * sc->card_fps + 1e-9) / sc->card_fps;
		double t_game = floor(t_card * sc->game_fps + 1e-9) / sc->game_fps;
		int content = (int)floor(t_card * sc->game_fps + 1e-9);
		g_world_pos = t_game * sc->speed;
		g_world_content = content;
		(void)last_content;

		if (t == g_press_again_at && g_samples_cb)
			g_samples_cb(NULL, NULL, f);
		if (t == g_press_samples_at) {
			obs_properties_t *pp = motion_smoother_filter.get_properties(f); /* registers the buttons */
			(void)pp;
			if (g_samples_cb)
				g_samples_cb(NULL, NULL, f);
		}
		motion_smoother_filter.video_tick(f, 1.0f / 60.0f);
		if (t >= sc->hide_from && t < sc->hide_to)
			continue;
		for (int v = 0; v < sc->views; v++)
			motion_smoother_filter.video_render(f, NULL);

		struct msm_peek {
			int dummy;
		};
		/* read the output texrender's content: it is the one rendered last tick (draw_out binds it) */
		if (g_b_image && g_nshown < MAXT) {
			g_shown[g_nshown] = g_b_image->pos;
			g_shown_content[g_nshown] = g_b_image->content;
			g_truth_at[g_nshown] = g_world_pos;
			g_nshown++;
		}
	}
	motion_smoother_filter.destroy(f);

	int vis_ticks = ticks - (sc->hide_to - sc->hide_from);
	double iw, ow;
	/* input reference: positions OBS received, shifted by the filter delay */
	irregularity(g_truth_at, g_nshown, &iw);
	irregularity(g_shown, g_nshown, &ow);
	*in_worst = iw;
	*out_worst = ow;
	printf("[%s] submits %d (visible ticks %d), interpolated draws %d, worst step error in %.1f%% -> out %.1f%%\n",
	       sc->name, g_submits, vis_ticks, g_interp_draws, iw * 100, ow * 100);
	CHECK(g_submits == vis_ticks, "GPU work queued exactly once per visible tick (%d)", g_submits);
	CHECK(g_overqueued == 0 && g_max_inflight <= g_set_ahead,
	      "never more GPU jobs in flight than allowed (max %d of %lld, refused %d)", g_max_inflight, g_set_ahead,
	      g_overqueued);
	g_max_inflight = g_overqueued = 0;
	CHECK(g_interp_bad_flow == 0, "every interpolation used the flow uploaded for its own frame pair (%d wrong)",
	      g_interp_bad_flow);
}

int main(void)
{
	if (getenv("MH_GPU_AHEAD"))
		g_set_ahead = atoi(getenv("MH_GPU_AHEAD")) >= 2 ? 2 : 1;
	g_set_od = getenv("MH_OD") && atoi(getenv("MH_OD")) == 1;
	printf("GPU works %lld frame(s) ahead, motion on demand %s\n", g_set_ahead, g_set_od ? "on" : "off");
	uint32_t r = 99;
	for (int i = 0; i < 8192 * 2; i++) {
		r = r * 1103515245u + 12345u;
		g_tex_row[i] = (uint8_t)(r >> 24);
	}
	for (int pass = 0; pass < 2; pass++)
		for (int i = 1; i < 8192 * 2 - 1; i++)
			g_tex_row[i] = (uint8_t)((g_tex_row[i - 1] + 2 * g_tex_row[i] + g_tex_row[i + 1]) / 4);

	double iw, ow;
	struct scenario s119 = {"game 119 -> 60, 3 views/tick", 119, 60, 30, 3, -1, -1, 600};
	run(&s119, &iw, &ow);
	CHECK(ow < iw * 0.25, "hitch reduced by at least 4x (%.1f%% -> %.1f%%)", iw * 100, ow * 100);

	struct scenario s59 = {"game 59 -> 60 (repeat each second)", 59, 60, 30, 1, -1, -1, 600};
	run(&s59, &iw, &ow);
	CHECK(ow < iw * 0.25, "hitch reduced by at least 4x (%.1f%% -> %.1f%%)", iw * 100, ow * 100);

	struct scenario sc59 = {"card 59 -> OBS 60 (OBS re-shows)", 60, 59, 30, 1, -1, -1, 600};
	run(&sc59, &iw, &ow);
	CHECK(ow < iw * 0.25, "hitch reduced by at least 4x (%.1f%% -> %.1f%%)", iw * 100, ow * 100);

	struct scenario s60 = {"clean 60 -> 60", 60, 60, 20, 1, -1, -1, 600};
	run(&s60, &iw, &ow);
	CHECK(ow <= iw + 0.005, "clean footage stays clean (%.2f%% -> %.2f%%)", iw * 100, ow * 100);

	g_nvidia_sign = -1;
	struct scenario sneg = {"game 119 -> 60, opposite driver flow sign", 119, 60, 30, 1, -1, -1, 600};
	run(&sneg, &iw, &ow);
	CHECK(ow < iw * 0.25, "calibration handled the other sign (%.1f%% -> %.1f%%)", iw * 100, ow * 100);
	g_nvidia_sign = 1;

	struct scenario shide = {"source hidden for 2 s mid-run", 119, 60, 30, 1, 600, 720, 600};
	run(&shide, &iw, &ow);
	{
		/* judge only the part after the source is visible again (+1 s to settle) */
		int from = 600 + 60;
		double wi, wo;
		irregularity(g_truth_at + from, g_nshown - from, &wi);
		irregularity(g_shown + from, g_nshown - from, &wo);
		CHECK(wo < wi * 0.25, "recovers after being hidden (%.1f%% -> %.1f%%)", wi * 100, wo * 100);
	}

	struct scenario slong = {"10 minutes continuous (slot reuse)", 144, 60, 600, 1, -1, -1, 600};
	run(&slong, &iw, &ow);
	CHECK(ow < iw * 0.25, "still smoothing after 10 min (%.1f%% -> %.1f%%)", iw * 100, ow * 100);

	{
		/* talking head: camera still, only small hand/mouth motion, 30 fps video */
		g_talking = true;
		struct scenario st = {"talking head: still picture, small motion, 30 fps video", 30, 60, 20, 1, -1, -1, 0};
		run(&st, &iw, &ow);
		int distinct = 0, longest = 0, run_len = 0;
		for (int i = 60; i < g_nshown; i++) {
			if (g_shown_content[i] != g_shown_content[i - 1]) {
				distinct++;
				run_len = 0;
			} else if (++run_len > longest) {
				longest = run_len;
			}
		}
		int expected = (g_nshown - 60) / 2; /* 30 fps content */
		CHECK(distinct >= expected * 9 / 10, "small motion is not frozen: %d of ~%d frames shown", distinct,
		      expected);
		CHECK(longest <= 2, "no frozen stretch longer than one repeat (longest %d extra ticks)", longest);
		g_talking = false;
	}

	g_parallax = true;
	struct scenario s43 = {"game 43 fps -> 60, depth motion (timing mode)", 43, 60, 30, 1, -1, -1, 600};
	run(&s43, &iw, &ow);
	CHECK(ow < iw * 0.25, "irregular cadence smoothed (%.1f%% -> %.1f%%)", iw * 100, ow * 100);

	struct scenario s50 = {"game 50 fps -> 60, depth motion", 50, 60, 30, 1, -1, -1, 600};
	run(&s50, &iw, &ow);
	CHECK(ow < iw * 0.25, "irregular cadence smoothed (%.1f%% -> %.1f%%)", iw * 100, ow * 100);

	{
		/* "Fill missing frames only": real frames untouched, only repeats generated, no freezes */
		g_set_ghost = 3;
		g_set_delay = 3;
		struct scenario sf = {"game 50 fps -> 60, fill missing frames only, delay 3", 50, 60, 30, 1, -1, -1, 600};
		g_prep_draws = 0;
		g_od_copies = g_od_flows = g_od_slot_clash = 0;
		run(&sf, &iw, &ow);
		if (g_set_od) {
			/* 50 fps on 60: 10 repeats a second, so motion is needed ~10 times a second */
			CHECK(g_od_slot_clash == 0 && g_od_flows > 0 && g_od_flows * 4 < g_od_copies,
			      "on demand: optical flow ran for %d of %d frames (no slot clash: %d)", g_od_flows,
			      g_od_copies, g_od_slot_clash);
		}
		/* flow is only prepared for frames that get built from it: 2 passes per filled repeat
		 * at most, not 2 per new frame (~1500 new frames in 30 s) */
		CHECK(g_prep_draws <= 2 * g_interp_draws + 4,
		      "flow prepared only when a frame is generated (%d prep passes, %d generated)", g_prep_draws,
		      g_interp_draws);
		int repeats = 0, frozen = 0;
		for (int i = 1; i < g_nshown; i++) {
			if (g_truth_at[i] == g_truth_at[i - 1])
				repeats++;
			if (g_shown[i] == g_shown[i - 1])
				frozen++;
		}
		CHECK(g_interp_draws <= repeats + 2, "only repeated frames are generated (%d generated, %d repeats)",
		      g_interp_draws, repeats);
		CHECK(g_interp_draws >= repeats * 9 / 10, "every repeat is filled (%d generated, %d repeats)",
		      g_interp_draws, repeats);
		CHECK(frozen <= 2, "no frozen ticks (%d)", frozen);
		g_set_ghost = 1;
		g_set_delay = 4;
	}

	{
		/* Motion only when needed costs a frame of delay: with the default delay it must not
		 * make 'Fill up to' fill less; it switches on once the delay has room */
		printf("\n[motion only when needed: only with room in the delay]\n");
		bool save_od = g_set_od;
		g_set_od = true;
		g_od_raw_delay = true;
		g_set_ghost = 3;
		g_set_fill = 2;
		struct scenario so = {"game 50 fps -> 60, fill only, default delay", 50, 60, 15, 1, -1, -1, 600};
		for (int c = 0; c < 2; c++) {
			g_set_delay = c == 0 ? 3 : 4; /* the default, then one more */
			g_all_log[0] = 0;
			g_od_copies = g_od_flows = g_od_slot_clash = 0;
			run(&so, &iw, &ow);
			int repeats = 0;
			for (int i = 1; i < g_nshown; i++)
				if (g_truth_at[i] == g_truth_at[i - 1])
					repeats++;
			bool filled = g_interp_draws >= repeats * 9 / 10;
			if (c == 0)
				CHECK(g_od_copies == 0 && strstr(g_all_log, "Measuring motion on every frame") != NULL && filled,
				      "delay %lld: measures every frame, says how to turn it on, fills everything (%d of %d)",
				      g_set_delay + g_set_ahead - 1, g_interp_draws, repeats);
			else
				CHECK(g_od_copies > 0 && g_od_flows > 0 && g_od_flows * 4 < g_od_copies && filled,
				      "delay %lld: motion only when needed (%d of %d frames), fills everything (%d of %d)",
				      g_set_delay + g_set_ahead - 1, g_od_flows, g_od_copies, g_interp_draws, repeats);
		}
		g_set_od = save_od;
		g_od_raw_delay = false;
		g_set_ghost = 1;
		g_set_delay = 4;
		g_set_fill = 2;
	}

	{
		/* "Save sample frames" (dev): one press = 10 sets, one per second, in one folder;
		 * presses during a run are ignored */
		printf("\n[save sample frames]\n");
		if (system("rm -rf /tmp/mh_cfg && mkdir -p /tmp/mh_cfg/samples") != 0)
			printf("  (could not prepare /tmp/mh_cfg)\n");
		g_cfg_prefix = "/tmp/mh_cfg/";
		g_all_log[0] = 0;
		g_stage_maps = 0;
		struct scenario ss = {"game 43 fps -> 60, samples requested", 43, 60, 16, 1, -1, -1, 600};
		g_press_samples_at = 120;
		g_press_again_at = 300; /* mid-run: must be ignored */
		run(&ss, &iw, &ow);
		g_press_samples_at = g_press_again_at = -1;
		int sets = 0;
		for (const char *p = g_all_log; (p = strstr(p, "] sample set ")) != NULL; p++)
			sets++;
		CHECK(sets == 10 && g_stage_maps == 30 && strstr(g_all_log, "done: 10 sets") != NULL,
		      "one press saves 10 sets (%d logged, %d frames read back), extra press ignored", sets, g_stage_maps);
		int files = system("test $(ls -d /tmp/mh_cfg/samples/*/ | wc -l) -eq 1 && "
				   "test $(ls /tmp/mh_cfg/samples/*/set*.png | wc -l) -eq 30 && "
				   "test $(ls /tmp/mh_cfg/samples/*/set*_info.txt | wc -l) -eq 10 && "
				   "grep -q 'motion score' /tmp/mh_cfg/samples/*/set01_info.txt && "
				   "grep -q 'motion fallback: on' /tmp/mh_cfg/samples/*/set01_info.txt");
		CHECK(files == 0, "one folder with 30 PNGs and 10 info files (settings and motion score included)");
		g_cfg_prefix = "";
	}

	{
		/* whole-frame fallback: pairs whose motion is unreliable compared with recent frames */
		printf("\n[unreliable motion -> whole-frame blend]\n");
		unsigned blended = 0, cuts = 0;
		const char *p;
		g_all_log[0] = 0;
		struct scenario sr = {"game 43 fps -> 60, steady motion", 43, 60, 20, 1, -1, -1, 600};
		run(&sr, &iw, &ow);
		for (p = g_all_log; (p = strstr(p, "scene cuts, ")) != NULL; p++) {
			unsigned b = 0;
			sscanf(p, "scene cuts, %u blended", &b);
			blended += b;
		}
		CHECK(blended == 0, "steady motion: no frame blended (%u)", blended);
		g_noisy_period = 10;
		g_noisy_pairs = 0;
		g_all_log[0] = 0;
		blended = 0;
		struct scenario sn = {"game 43 fps -> 60, every 10th pair half garbage", 43, 60, 21, 1, -1, -1, 600};
		run(&sn, &iw, &ow);
		for (p = g_all_log; (p = strstr(p, "Last ")) != NULL; p++) {
			unsigned c = 0, b = 0;
			const char *q = strstr(p, "smoothed");
			if (q && (q = strstr(q, "avoid ghosting), ")) != NULL &&
			    sscanf(q, "avoid ghosting), %u scene cuts, %u blended", &c, &b) == 2) {
				cuts += c;
				blended += b;
			}
		}
		CHECK(blended > 0 && cuts == 0,
		      "garbage pairs are blended, not taken for scene cuts (%u blended frames from %d bad pairs, %u "
		      "cuts)",
		      blended, g_noisy_pairs, cuts);
		/* same bad agreement, but little motion (like combat effects): left alone */
		g_noisy_small = 1;
		g_noisy_pairs = 0;
		g_all_log[0] = 0;
		blended = cuts = 0;
		struct scenario ss = {"game 43 fps -> 60, every 10th pair small noise", 43, 60, 22, 1, -1, -1, 600};
		run(&ss, &iw, &ow);
		for (p = g_all_log; (p = strstr(p, "Last ")) != NULL; p++) {
			unsigned c = 0, b = 0;
			const char *q = strstr(p, "smoothed");
			if (q && (q = strstr(q, "avoid ghosting), ")) != NULL &&
			    sscanf(q, "avoid ghosting), %u scene cuts, %u blended", &c, &b) == 2) {
				cuts += c;
				blended += b;
			}
		}
		CHECK(blended == 0, "low agreement with little motion is not blended (%u blended from %d pairs)",
		      blended, g_noisy_pairs);
		g_noisy_small = 0;
		g_noisy_period = 0;
	}

	{
		/* the 10-second log says where each frame's GPU time went (mock: 1 / 2 / 3 ms) */
		printf("\n[GPU time per step in the log]\n");
		g_all_log[0] = 0;
		struct scenario st = {"game 43 fps -> 60, 25 s", 43, 60, 25, 1, -1, -1, 600};
		run(&st, &iw, &ow);
		CHECK(strstr(g_all_log, "optical flow engine avg 2.00 ms") != NULL &&
			      strstr(g_all_log, "before the optical flow avg 1.00 ms") != NULL &&
			      strstr(g_all_log, "Total avg 6.00 ms") != NULL,
		      "GPU time per step is logged (before / engine / after / total)");
	}
	{
		/* flow path: straight from NVIDIA's engine into the textures, or the CPU copy */
		printf("\n[flow path: GPU direct / CPU copy]\n");
		g_all_log[0] = 0;
		g_direct_copies = 0;
		g_prep_draws = 0;
		struct scenario sd = {"game 43 fps -> 60, depth motion, GPU direct", 43, 60, 10, 1, -1, -1, 600};
		run(&sd, &iw, &ow);
		CHECK(strstr(g_all_log, "Flow path: stays on the GPU") != NULL && g_direct_copies > 300 &&
			      g_prep_draws > 300,
		      "GPU direct path used (%d GPU copies, %d prep passes)", g_direct_copies, g_prep_draws);
		int direct_draws = g_interp_draws;
		g_mock_direct = false;
		g_all_log[0] = 0;
		g_direct_copies = 0;
		struct scenario sc = {"game 43 fps -> 60, depth motion, CPU copy", 43, 60, 10, 1, -1, -1, 600};
		run(&sc, &iw, &ow);
		CHECK(strstr(g_all_log, "Flow path: CPU copy") != NULL && strstr(g_all_log, "not available here") &&
			      g_direct_copies == 0,
		      "falls back to the CPU copy when CUDA refuses the textures, and says so");
		CHECK(g_interp_draws == direct_draws, "both paths produce the same frames (%d / %d generated)",
		      direct_draws, g_interp_draws);
		g_mock_direct = true;
		CHECK(strstr(g_all_log, "Vector cleanup on, motion fallback on, occlusion blend off") != NULL,
		      "defaults: vector cleanup on, motion fallback on, occlusion blend off");
	}

	{
		/* "Motion detail": finer flow grids. The mock's motion is uniform per half of the
		 * picture, so every grid must give exactly the same decisions and output. */
		printf("\n[motion detail 4x4 / 2x2 / 1x1]\n");
		const long long grids[3] = {4, 2, 1};
		int draws[3];
		double outw[3];
		for (int c = 0; c < 3; c++) {
			g_set_grid = grids[c];
			g_all_log[0] = 0;
			struct scenario sg = {"game 43 fps -> 60, depth motion", 43, 60, 20, 1, -1, -1, 600};
			run(&sg, &iw, &ow);
			draws[c] = g_interp_draws;
			outw[c] = ow;
			char want[64];
			snprintf(want, sizeof(want), "motion detail %lldx%lld", grids[c], grids[c]);
			CHECK(strstr(g_all_log, want) != NULL && g_created_grid == (uint32_t)grids[c],
			      "uses %s (flow texture %ux%u)", want, g_ow, g_oh);
			CHECK(strstr(g_all_log, "CPU work per frame avg") != NULL, "log reports CPU work time");
		}
		CHECK(draws[1] == draws[0] && draws[2] == draws[0] && outw[1] == outw[0] && outw[2] == outw[0],
		      "same decisions and output at every grid (%d/%d/%d generated)", draws[0], draws[1], draws[2]);

		/* a GPU without fine grids (RTX 20 / GTX 16): falls back to 4x4 and says so */
		g_mock_finest = 4;
		g_set_grid = 1;
		g_all_log[0] = 0;
		struct scenario st = {"game 43 fps -> 60, Finest asked on an RTX 20 card", 43, 60, 10, 1, -1, -1, 600};
		run(&st, &iw, &ow);
		CHECK(g_created_grid == 4 && strstr(g_all_log, "not available on this GPU") != NULL &&
			      strstr(g_all_log, "motion detail 4x4") != NULL,
		      "falls back to 4x4 with a warning, smoothing keeps working (%d generated)", g_interp_draws);
		g_mock_finest = 1;
		g_set_grid = 4;
	}

#ifdef OVERLOAD_W
	{
		/* overload guard: OBS waits ~17 ms per frame for the optical flow (settings too heavy
		 * for the GPU): after two log windows the filter falls back to the smaller width */
		printf("\n[overload guard]\n");
		g_mock_wait_ms = 17.0;
		g_all_log[0] = 0;
		struct scenario sv = {"game 43 fps -> 60, optical flow too slow", 43, 60, 45, 1, -1, -1, 600};
		run(&sv, &iw, &ow);
		char want[64];
		snprintf(want, sizeof(want), "Using width %d instead", OVERLOAD_W);
		const char *w1 = strstr(g_all_log, want);
		CHECK(w1 != NULL && strstr(w1 + 1, want) == NULL, "warns once and falls back to width %d", OVERLOAD_W);
		snprintf(want, sizeof(want), "flow %dx", OVERLOAD_W);
		CHECK(w1 && strstr(w1, want) != NULL && g_interp_draws > 100,
		      "restarts at the smaller width and keeps smoothing (%d generated)", g_interp_draws);
		g_mock_wait_ms = 0.0;
		g_all_log[0] = 0;
		run(&sv, &iw, &ow);
		CHECK(strstr(g_all_log, "can't keep up") == NULL, "no fallback when the GPU keeps up");
	}
#endif

	{
		/* renamed from Grouwdi-OBS-FrameGen: a calibration saved under the old name is
		 * picked up and saved under the new one, so it doesn't have to be redone */
		printf("\n[rename: calibration carried over]\n");
		g_cfg_prefix = "/cfg/Grouwdi-OBS-OptiFlowFG/";
		g_old_cal_sign = g_nvidia_sign; /* the right sign for this mock GPU */
		g_cal_saves = 0;
		g_all_log[0] = 0;
		struct scenario so = {"game 43 fps -> 60, old settings folder only", 43, 60, 3, 1, -1, -1, 600};
		run(&so, &iw, &ow);
		CHECK(strstr(g_all_log, "carried over from Grouwdi-OBS-FrameGen") != NULL && g_cal_sign == g_nvidia_sign &&
			      g_cal_saves >= 1,
		      "old calibration carried over and saved under the new name (sign %lld, %d saves)", g_cal_sign,
		      g_cal_saves);
		g_old_cal_sign = 0;
		g_cal_saves = 0;
		g_all_log[0] = 0;
		run(&so, &iw, &ow);
		CHECK(strstr(g_all_log, "carried over") == NULL, "nothing carried over when there is no old file");
		g_cfg_prefix = "";
	}

#if !defined(FG_GPU_CHECKS) || !FG_GPU_CHECKS
	{
		/* default build: the GPU checks are off (they slowed OBS down), everything on the CPU */
		printf("\n[motion checks on the CPU (default)]\n");
		g_all_log[0] = 0;
		g_gpu_counts = g_gpu_averages = 0;
		g_set_grid = 1;
		struct scenario sd = {"game 43 fps -> 60, default build", 43, 60, 6, 1, -1, -1, 600};
		run(&sd, &iw, &ow);
		CHECK(strstr(g_all_log, "Motion checks: on the CPU") != NULL &&
			      strstr(g_all_log, "Motion checks stay on the CPU") == NULL && g_gpu_counts == 0 &&
			      g_gpu_averages == 0,
		      "checks run on the CPU without a warning");
		g_set_grid = 4;
	}
#else
	{
		/* 1.7: repeat detection and flow averaging on the GPU must decide exactly like the
		 * CPU did: same repeats, fills, scene cuts and whole-frame blends, line for line */
		printf("\n[motion checks on the GPU vs the CPU]\n");
		const long long grids[2] = {4, 1};
		for (int c = 0; c < 2; c++) {
			static char logs[2][1 << 16];
			int draws[2];
			for (int m = 0; m < 2; m++) {
				g_mock_checks = m == 1;
				g_set_grid = grids[c];
				g_gpu_counts = g_gpu_averages = 0;
				g_noisy_period = 10;
				g_cut_content = 43 * 8;
				g_all_log[0] = 0;
				struct scenario se = {"game 43 fps -> 60, scene cut + fast-motion garbage", 43, 60, 16, 1, -1,
						      -1, 600};
				run(&se, &iw, &ow);
				draws[m] = g_interp_draws;
				/* keep the decision lines, without the timing numbers */
				logs[m][0] = 0;
				for (const char *p = g_all_log; *p;) {
					const char *e = strchr(p, '\n');
					size_t n = e ? (size_t)(e - p) : strlen(p);
					char line[1024];
					snprintf(line, sizeof(line), "%.*s", (int)(n < 1023 ? n : 1023), p);
					if (strstr(line, "Last 10 s") || strstr(line, "Repeated frames") ||
					    strstr(line, "scene cut")) {
						char *t = strstr(line, " GPU wait");
						if (t)
							*t = 0;
						strncat(logs[m], line, sizeof(logs[m]) - strlen(logs[m]) - 2);
						strcat(logs[m], "\n");
					}
					p += n + (e ? 1 : 0);
				}
				if (m == 1) {
					CHECK(strstr(g_all_log, "Motion checks: on the GPU") != NULL && g_gpu_counts > 500,
					      "%lldx%lld: repeat detection runs on the GPU (%d counts)", grids[c], grids[c],
					      g_gpu_counts);
					if (grids[c] == 1)
						CHECK(g_gpu_averages > 300, "1x1: flow averaged on the GPU (%d pairs)",
						      g_gpu_averages);
				} else {
					CHECK(strstr(g_all_log, "Motion checks: on the CPU") != NULL &&
						      strstr(g_all_log, "Motion checks stay on the CPU") != NULL,
					      "%lldx%lld: CPU fallback is logged", grids[c], grids[c]);
				}
			}
			CHECK(logs[0][0] && strcmp(logs[0], logs[1]) == 0 && draws[0] == draws[1],
			      "%lldx%lld: GPU checks give the same decisions as the CPU (%d / %d generated)", grids[c],
			      grids[c], draws[0], draws[1]);
		}
		/* GPU checks with the CPU-copy flow path (no CUDA texture sharing) */
		g_mock_checks = true;
		g_mock_direct = false;
		g_set_grid = 1;
		g_all_log[0] = 0;
		struct scenario sx = {"game 43 fps -> 60, scene cut + garbage, CPU copy", 43, 60, 16, 1, -1, -1, 600};
		run(&sx, &iw, &ow);
		CHECK(strstr(g_all_log, "Motion checks: on the GPU") != NULL && g_interp_draws > 100,
		      "GPU checks also work with the CPU flow copy (%d generated)", g_interp_draws);
		g_mock_direct = true;
		g_noisy_period = 0;
		g_cut_content = -1;
		g_set_grid = 4;
	}
#endif

	{
		/* "Fill up to": 15 fps game on a 60 fps card = runs of 3 repeats */
		printf("\n[fill up to 3 / 4 repeats]\n");
		g_set_ghost = 3;
		/* the delays below are what's being tested: no automatic +1 for motion on demand
		 * (which only switches on when the delay has room, so these checks hold either way) */
		g_od_raw_delay = true;
		struct scenario s15 = {"game 15 fps -> 60 (runs of 3 repeats)", 15, 60, 20, 1, -1, -1, 600};
		int gen[3];
		const long long fills[3] = {2, 3, 3}, delays[3] = {3, 4, 3};
		for (int c = 0; c < 3; c++) {
			g_set_fill = fills[c];
			g_set_delay = delays[c];
			g_all_log[0] = 0;
			printf("  fill up to %lld, delay %lld:\n", fills[c], delays[c]);
			run(&s15, &iw, &ow);
			gen[c] = g_interp_draws;
			int frozen = 0;
			for (int i = 30; i < g_nshown; i++) /* after start-up */
				if (g_shown[i] == g_shown[i - 1])
					frozen++;
			if (c == 1)
				CHECK(frozen == 0, "runs of 3 filled: no frozen ticks after start-up (%d)", frozen);
			{
				/* log line: repeats by run length, filled vs total (last full interval) */
				const char *ln = NULL, *p = g_all_log;
				while ((p = strstr(p, "by run length")) != NULL)
					ln = p++;
				unsigned f[5] = {0}, n[5] = {0};
				bool parsed = ln && sscanf(strstr(ln, "filled "), "filled %u/%u/%u/%u/%u of %u/%u/%u/%u/%u",
							   &f[0], &f[1], &f[2], &f[3], &f[4], &n[0], &n[1], &n[2], &n[3],
							   &n[4]) == 10;
				if (c == 0)
					CHECK(parsed && n[2] > 100 && f[2] == 0 && n[0] + n[1] + n[3] + n[4] == 0,
					      "log: runs of 3 counted and left unfilled at the default (%u of %u)", f[2], n[2]);
				if (c == 1)
					CHECK(parsed && n[2] > 100 && f[2] + 20 >= n[2],
					      "log: runs of 3 filled with fill up to 3 (%u of %u; the interval includes "
					      "start-up)",
					      f[2], n[2]);
			}
			if (c == 2)
				CHECK(strstr(g_all_log, "only allows 2") != NULL &&
					      strstr(g_all_log, "fill up to 2 repeats") != NULL,
				      "delay too low: falls back to 2 repeats and says so in the log");
		}
		CHECK(gen[0] == 0, "default (2) leaves runs of 3 alone, as before (%d generated)", gen[0]);
		CHECK(gen[1] >= 20 * 45 * 9 / 10, "fill up to 3 at delay 4 fills them (%d generated of ~900 repeats)",
		      gen[1]);
		CHECK(gen[2] == 0, "fill up to 3 at delay 3 never half-fills a run (%d generated)", gen[2]);
		g_set_fill = 2;
		g_set_ghost = 1;
		g_od_raw_delay = false;
		g_set_delay = 4;
	}

	g_cut_content = 43 * 15; /* scene cut 15 s in */
	struct scenario scut = {"game 43 fps -> 60, depth motion, scene cut", 43, 60, 30, 1, -1, -1, 600};
	run(&scut, &iw, &ow);
	CHECK(g_cross_cut == 0, "no interpolation across the scene cut (%d)", g_cross_cut);
	g_cut_content = -1;
	g_parallax = false;

	{
		/* diagnostic trace: press the button, run past 60 s, check the file and replay it */
		g_parallax = true;
		g_now_ns = 1000000000ULL;
		void *f = motion_smoother_filter.create(NULL, &g_filter);
		motion_smoother_filter.get_properties(f);
		for (int t = 0; t < 3900; t++) {
			g_now_ns += 16666667ULL;
			double t_card = t / 60.0, t_game = floor(t_card * 43 + 1e-9) / 43;
			g_world_pos = t_game * 600;
			g_world_content = (int)floor(t_card * 43 + 1e-9);
			if (t == 120 && g_button_cb)
				g_button_cb(NULL, NULL, f);
			motion_smoother_filter.video_tick(f, 1.0f / 60.0f);
			motion_smoother_filter.video_render(f, NULL);
		}
		motion_smoother_filter.destroy(f);
		g_parallax = false;
		int rows = 0, mism = 0, decided = 0, warmup_mism = 0;
		if (g_written) {
			struct sct_engine e;
			sct_init(&e, 3);
			char *line = strtok(g_written, "\n");
			while (line) {
				if (line[0] >= '0' && line[0] <= '9') {
					long long tick, a, b;
					int nw, conf, cut, kind, mode;
					double gx, gy, al;
					unsigned changed;
					if (sscanf(line, "%lld,%d,%lf,%lf,%d,%d,%d,%lld,%lld,%lf,%d,%u", &tick, &nw, &gx, &gy,
						   &conf, &cut, &kind, &a, &b, &al, &mode, &changed) == 12) {
						rows++;
						sct_push(&e, tick, nw, gx, gy, conf, cut);
						if (kind) {
							struct sct_decision d = sct_decide(&e, tick - 3, tick);
							decided++;
							if ((int)d.kind != kind || d.a != a ||
							    (kind == 2 && (d.b != b || fabs(d.alpha - al) > 1e-6))) {
								if (rows > 30)
									mism++; /* replay starts with no history */
								else
									warmup_mism++;
							}
						}
					}
				}
				line = strtok(NULL, "\n");
			}
		}
		printf("  (replay warm-up differences in the first 30 rows: %d)\n", warmup_mism);
		CHECK(g_written != NULL, "trace file written after 60 s");
		CHECK(rows == 3600, "trace has 3600 rows (%d)", rows);
		CHECK(decided > 3000 && mism == 0,
		      "replaying the trace reproduces every recorded decision (%d decisions, %d mismatched)", decided, mism);
	}

	{
		/* saved calibration: calibrate once, reuse in a new filter, recalibrate on request */
		printf("\n[saved calibration]\n");
		g_cal_exists = false;
		g_cal_sign = 0;
		g_cal_saves = 0;
		int interp_first_s[2] = {0, 0};
		for (int pass = 0; pass < 2; pass++) {
			g_all_log[0] = 0;
			g_now_ns = 1000000000ULL;
			void *f = motion_smoother_filter.create(NULL, &g_filter);
			motion_smoother_filter.get_properties(f);
			for (int t = 0; t < 600; t++) {
				g_now_ns += 16666667ULL;
				double tg = floor(t / 60.0 * 50 + 1e-9) / 50;
				g_world_pos = tg * 600;
				g_world_content = 400000 + pass * 100000 + (int)floor(t / 60.0 * 50 + 1e-9);
				int before = g_interp_draws;
				motion_smoother_filter.video_tick(f, 1.0f / 60.0f);
				motion_smoother_filter.video_render(f, NULL);
				if (t < 20)
					interp_first_s[pass] += g_interp_draws > before;
			}
			motion_smoother_filter.destroy(f);
			if (pass == 0) {
				CHECK(g_cal_exists && g_cal_sign == 1 && g_cal_saves == 1,
				      "first filter calibrates and saves the flow direction once (sign %lld, saves %d)",
				      g_cal_sign, g_cal_saves);
			} else {
				CHECK(strstr(g_all_log, "loaded from saved calibration") != NULL && g_cal_saves == 1,
				      "a new filter loads the saved direction instead of calibrating again (saves %d)",
				      g_cal_saves);
			}
		}
		CHECK(interp_first_s[1] > interp_first_s[0],
		      "with the saved direction, smoothing starts sooner (generated frames in the first 20 ticks: %d calibrating, %d saved)",
		      interp_first_s[0], interp_first_s[1]);

		g_all_log[0] = 0;
		g_now_ns = 1000000000ULL;
		void *f = motion_smoother_filter.create(NULL, &g_filter);
		motion_smoother_filter.get_properties(f);
		for (int t = 0; t < 600; t++) {
			g_now_ns += 16666667ULL;
			double tg = floor(t / 60.0 * 50 + 1e-9) / 50;
			g_world_pos = tg * 600;
			g_world_content = 700000 + (int)floor(t / 60.0 * 50 + 1e-9);
			if (t == 120 && g_recalib_cb)
				g_recalib_cb(NULL, NULL, f);
			motion_smoother_filter.video_tick(f, 1.0f / 60.0f);
			motion_smoother_filter.video_render(f, NULL);
		}
		motion_smoother_filter.destroy(f);
		CHECK(g_recalib_cb != NULL && strstr(g_all_log, "recalibration requested") &&
			      strstr(g_all_log, "flow direction calibrated") && g_cal_saves == 3 && g_cal_sign == 1,
		      "Recalibrate clears the saved direction, calibrates again and saves it (saves %d, sign %lld)",
		      g_cal_saves, g_cal_sign);
	}

	for (int kind = SC_GPU_FAIL_NOT_NVIDIA; kind <= SC_GPU_FAIL_NO_OF; kind++) {
		printf("\n[%s]\n", kind == SC_GPU_FAIL_NOT_NVIDIA ? "non-NVIDIA GPU" : "NVIDIA GPU without optical flow");
		g_gpu_fail = kind;
		g_all_log[0] = 0;
		g_skips = 0;
		g_now_ns = 1000000000ULL;
		void *f = motion_smoother_filter.create(NULL, &g_filter);
		for (int t = 0; t < 120; t++) {
			g_now_ns += 16666667ULL;
			g_world_pos = t * 10.0;
			g_world_content = 900000 + t;
			motion_smoother_filter.video_tick(f, 1.0f / 60.0f);
			motion_smoother_filter.video_render(f, NULL);
		}
		motion_smoother_filter.destroy(f);
		g_gpu_fail = 0;
		const char *want = kind == SC_GPU_FAIL_NOT_NVIDIA ? "needs an NVIDIA GPU; OBS renders on AMD Radeon RX 7900 XTX"
								    : "NVIDIA optical flow unavailable";
		CHECK(strstr(g_all_log, want) != NULL, "plain message: \"%s\"", want);
		CHECK(g_skips == 120, "video passes through unchanged on every frame (%d of 120)", g_skips);
	}
	printf("\n%s (%d failure%s)\n", fails ? "FAILED" : "ALL PASSED", fails, fails == 1 ? "" : "s");
	return fails != 0;
}
