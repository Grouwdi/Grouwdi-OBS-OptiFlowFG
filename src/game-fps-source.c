/*
 * Grouwdi-OBS-OptiFlowFG - "Game PC FPS" source.
 *
 * Shows, live, how many real (new) frames per second Motion Smoother is getting from
 * the capture card, which is what the game PC is sending, and (optionally) how loaded
 * this PC's GPU video encoder and optical flow engine are, as bars. Text is drawn by private copies of OBS's own
 * Text (GDI+) source, the bar and background by OBS's solid-color effect. Meant to sit
 * in a scene that is not streamed and be popped out with a Windowed Projector.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#include <obs-module.h>
#include <graphics/vec4.h>
#include <util/platform.h>
#include <util/dstr.h>
#include <util/threading.h>
#include <string.h>
#include <plugin-support.h>

#include "sc-live.h"
#include "nvenc-load.h"

#define S_LABEL "label"
#define S_SHOW_GEN "show_generated"
#define S_SHOW_ENC "show_encoder"
#define S_ENC_LABEL "encoder_label"
#define S_ENC_GPU "encoder_gpu"
#define S_SHOW_OFA "show_ofa"
#define S_OFA_LABEL "ofa_label"
#define S_COL_LOW "bar_color_low"
#define S_COL_MID "bar_color_mid"
#define S_COL_HIGH "bar_color_high"
#define S_FONT "font"
#define S_COLOR "color"
#define S_FPS_COLOR "fps_color"
#define S_OUTLINE "outline"
#define S_BKOPACITY "bk_opacity"

#define REFRESH_NS 250000000ULL /* re-check the numbers 4 times a second */

/* colors are 0xAABBGGRR, as OBS color properties store them */
#define DEF_COL_LOW 0xFF53C800  /* green  #00C853 */
#define DEF_COL_MID 0xFF00C4FF  /* yellow #FFC400 */
#define DEF_COL_HIGH 0xFF303BFF /* red    #FF3B30 */
#define BAR_TRACK 0xFF404040    /* empty part of the bar */
#define BAR_EDGE 0xFF000000

struct look {
	char *label;
	bool show_gen;
	bool show_bar[NVENC_LOAD_KINDS];  /* encoder, optical flow */
	char *bar_label[NVENC_LOAD_KINDS];
	int enc_gpu;
	uint32_t col_low, col_mid, col_high;
	char *face;     /* never empty: falls back to Arial */
	int size;       /* never 0: falls back to 96 */
	int64_t flags;  /* OBS_FONT_BOLD etc. */
	uint32_t color;     /* labels, 0xBBGGRR */
	uint32_t fps_color; /* the FPS line, 0xBBGGRR */
	bool outline;
	int bk_opacity;
};

/* children: the FPS text, then a label and a percent per bar */
#define T_FPS 0
#define T_LABEL(k) (1 + 2 * (k))
#define T_PCT(k) (2 + 2 * (k))
#define T_COUNT (1 + 2 * NVENC_LOAD_KINDS)

struct gfps {
	obs_source_t *self;
	obs_source_t *text[T_COUNT]; /* private Text (GDI+) children; updated on the graphics thread */
	char *shown[T_COUNT];        /* text each child is showing (graphics thread) */
	pthread_mutex_t lock;
	struct look look;  /* latest settings (written by update, under lock) */
	bool look_changed; /* under lock */

	/* graphics thread */
	struct look cur; /* the look being drawn */
	uint64_t next_ns;
	double shown_pct[NVENC_LOAD_KINDS]; /* smoothed load, percent */
	bool have[NVENC_LOAD_KINDS];        /* there is a reading */
	bool nvenc_ref;

	/* layout, worked out on the graphics thread; width/height read anywhere */
	volatile uint32_t cx, cy;
	float bar_x, bar_w, bar_h, pct_x;
	float row_y[NVENC_LOAD_KINDS], row_h[NVENC_LOAD_KINDS];
};

static const char *gfps_name(void *unused)
{
	UNUSED_PARAMETER(unused);
	return obs_module_text("GameFps.Name");
}

static void look_free(struct look *l)
{
	bfree(l->label);
	for (int k = 0; k < NVENC_LOAD_KINDS; k++)
		bfree(l->bar_label[k]);
	bfree(l->face);
	memset(l, 0, sizeof(*l));
}

/* read our settings into plain values, with safe fallbacks for the font (the GDI+ text
 * source never builds a font when the face is empty and the size is 0, and then crashes
 * measuring text, so we always hand it a real face and size) */
static void look_read(struct look *l, obs_data_t *settings)
{
	memset(l, 0, sizeof(*l));
	l->label = bstrdup(obs_data_get_string(settings, S_LABEL));
	l->show_gen = obs_data_get_bool(settings, S_SHOW_GEN);
	static const char *show_keys[NVENC_LOAD_KINDS] = {S_SHOW_ENC, S_SHOW_OFA};
	static const char *label_keys[NVENC_LOAD_KINDS] = {S_ENC_LABEL, S_OFA_LABEL};
	static const char *label_defs[NVENC_LOAD_KINDS] = {"GameFps.EncoderDefaultLabel", "GameFps.OfaDefaultLabel"};
	for (int k = 0; k < NVENC_LOAD_KINDS; k++) {
		l->show_bar[k] = obs_data_get_bool(settings, show_keys[k]);
		const char *bl = obs_data_get_string(settings, label_keys[k]);
		l->bar_label[k] = bstrdup(bl && *bl ? bl : obs_module_text(label_defs[k]));
	}
	l->enc_gpu = (int)obs_data_get_int(settings, S_ENC_GPU);
	if (l->enc_gpu < 0 || l->enc_gpu >= NVENC_LOAD_MAX_GPUS)
		l->enc_gpu = 0;
	l->col_low = (uint32_t)obs_data_get_int(settings, S_COL_LOW) | 0xFF000000;
	l->col_mid = (uint32_t)obs_data_get_int(settings, S_COL_MID) | 0xFF000000;
	l->col_high = (uint32_t)obs_data_get_int(settings, S_COL_HIGH) | 0xFF000000;
	obs_data_t *font = obs_data_get_obj(settings, S_FONT);
	if (font) {
		const char *face = obs_data_get_string(font, "face");
		if (face && *face)
			l->face = bstrdup(face);
		l->size = (int)obs_data_get_int(font, "size");
		l->flags = obs_data_get_int(font, "flags");
		obs_data_release(font);
	}
	if (!l->face)
		l->face = bstrdup("Arial");
	if (l->size < 8 || l->size > 1000)
		l->size = 96;
	l->color = (uint32_t)obs_data_get_int(settings, S_COLOR) & 0xFFFFFF;
	l->fps_color = (uint32_t)obs_data_get_int(settings, S_FPS_COLOR) & 0xFFFFFF;
	l->outline = obs_data_get_bool(settings, S_OUTLINE);
	l->bk_opacity = (int)obs_data_get_int(settings, S_BKOPACITY);
	if (l->bk_opacity < 0 || l->bk_opacity > 100)
		l->bk_opacity = 60;
}

static void look_copy(struct look *dst, const struct look *src)
{
	*dst = *src;
	dst->label = bstrdup(src->label ? src->label : "");
	for (int k = 0; k < NVENC_LOAD_KINDS; k++)
		dst->bar_label[k] = bstrdup(src->bar_label[k] ? src->bar_label[k] : "");
	dst->face = bstrdup(src->face ? src->face : "Arial");
}

/* a child's settings: every value set explicitly (no shared or default-only objects); the
 * background is drawn by us behind everything, so the children's own is off */
static obs_data_t *child_settings(const struct look *l, uint32_t color, const char *text)
{
	obs_data_t *c = obs_data_create();
	obs_data_t *font = obs_data_create();
	obs_data_set_string(font, "face", l->face);
	obs_data_set_int(font, "size", l->size);
	obs_data_set_int(font, "flags", l->flags);
	obs_data_set_obj(c, "font", font);
	obs_data_release(font);
	obs_data_set_int(c, "color", color);
	obs_data_set_int(c, "opacity", 100);
	obs_data_set_bool(c, "outline", l->outline);
	obs_data_set_int(c, "outline_size", 4);
	obs_data_set_int(c, "outline_color", 0x000000);
	obs_data_set_int(c, "outline_opacity", 100);
	obs_data_set_int(c, "bk_color", 0x000000);
	obs_data_set_int(c, "bk_opacity", 0);
	obs_data_set_bool(c, "antialiasing", true);
	obs_data_set_string(c, "text", text && *text ? text : "--");
	return c;
}

static void build_fps_text(const struct look *l, struct dstr *out, uint64_t now)
{
	struct sc_live_rates r;
	if (!sc_live_get(&r, now)) {
		dstr_printf(out, "%s--", l->label);
		return;
	}
	dstr_printf(out, "%s%.0f", l->label, r.real_fps);
	if (l->show_gen)
		dstr_catf(out, "\n%s%.0f", obs_module_text("GameFps.GeneratedLine"), r.gen_fps);
}

static void set_child_text(struct gfps *s, int i, const struct look *l, const char *txt, bool force)
{
	if (!s->text[i])
		return;
	if (!force && s->shown[i] && strcmp(s->shown[i], txt) == 0)
		return;
	obs_data_t *c = child_settings(l, i == T_FPS ? l->fps_color : l->color, txt);
	obs_source_update(s->text[i], c);
	obs_data_release(c);
	bfree(s->shown[i]);
	s->shown[i] = bstrdup(txt);
}

static void gfps_update(void *data, obs_data_t *settings)
{
	struct gfps *s = data;
	struct look l;
	look_read(&l, settings);
	pthread_mutex_lock(&s->lock);
	look_free(&s->look);
	s->look = l;
	s->look_changed = true; /* the graphics thread applies it on its next tick */
	pthread_mutex_unlock(&s->lock);
}

static void *gfps_create(obs_data_t *settings, obs_source_t *source)
{
	struct gfps *s = bzalloc(sizeof(*s));
	s->self = source;
	pthread_mutex_init(&s->lock, NULL);
	look_read(&s->look, settings);
	look_copy(&s->cur, &s->look);

	static const char *names[T_COUNT] = {"Game PC FPS text", "Game PC FPS encoder label",
					     "Game PC FPS encoder percent", "Game PC FPS optical flow label",
					     "Game PC FPS optical flow percent"};
	const char *id = obs_get_latest_input_type_id("text_gdiplus");
	for (int i = 0; i < T_COUNT; i++) {
		const char *first = "--";
		for (int k = 0; k < NVENC_LOAD_KINDS; k++)
			if (i == T_LABEL(k))
				first = s->cur.bar_label[k];
		if (id) {
			obs_data_t *c = child_settings(&s->cur, i == T_FPS ? s->cur.fps_color : s->cur.color, first);
			s->text[i] = obs_source_create_private(id, names[i], c);
			obs_data_release(c);
		}
		s->shown[i] = bstrdup(first && *first ? first : "--");
	}
	if (!s->text[T_FPS])
		obs_log(LOG_WARNING, "[Game PC FPS] OBS's Text (GDI+) source isn't available, so nothing can be shown");

	nvenc_load_acquire();
	s->nvenc_ref = true;
	return s;
}

static void gfps_destroy(void *data)
{
	struct gfps *s = data;
	if (s->nvenc_ref)
		nvenc_load_release();
	for (int i = 0; i < T_COUNT; i++) {
		obs_source_release(s->text[i]);
		bfree(s->shown[i]);
	}
	look_free(&s->look);
	look_free(&s->cur);
	pthread_mutex_destroy(&s->lock);
	bfree(s);
}

static uint32_t child_w(struct gfps *s, int i)
{
	return s->text[i] ? obs_source_get_width(s->text[i]) : 0;
}

static uint32_t child_h(struct gfps *s, int i)
{
	return s->text[i] ? obs_source_get_height(s->text[i]) : 0;
}

/* size of the whole thing and where the bar rows go (graphics thread) */
static void layout(struct gfps *s)
{
	const struct look *l = &s->cur;
	float size = (float)l->size;
	float pad = size * 0.15f;
	float w = (float)child_w(s, T_FPS), y = (float)child_h(s, T_FPS);

	/* bars line up: they start after the widest label shown */
	float label_w = 0.0f;
	bool any = false;
	for (int k = 0; k < NVENC_LOAD_KINDS; k++) {
		if (!l->show_bar[k])
			continue;
		any = true;
		float wl = (float)child_w(s, T_LABEL(k));
		if (wl > label_w)
			label_w = wl;
	}
	s->bar_w = size * 6.0f;
	s->bar_h = size * 0.55f;
	s->bar_x = label_w + pad;
	s->pct_x = s->bar_x + s->bar_w + pad;
	if (any) {
		/* the percent's slot is about as wide as "100%", so rows don't jump */
		float slot = size * 2.6f;
		for (int k = 0; k < NVENC_LOAD_KINDS; k++) {
			if (!l->show_bar[k])
				continue;
			float wp = (float)child_w(s, T_PCT(k));
			if (wp > slot)
				slot = wp;
		}
		if (s->pct_x + slot > w)
			w = s->pct_x + slot;
	}
	for (int k = 0; k < NVENC_LOAD_KINDS; k++) {
		if (!l->show_bar[k])
			continue;
		float hl = (float)child_h(s, T_LABEL(k)), hp = (float)child_h(s, T_PCT(k));
		float rh = hl > hp ? hl : hp;
		if (rh < size)
			rh = size;
		s->row_y[k] = y;
		s->row_h[k] = rh;
		y += rh;
	}
	s->cx = (uint32_t)(w + 0.5f);
	s->cy = (uint32_t)(y + 0.5f);
}

static void gfps_tick(void *data, float seconds)
{
	UNUSED_PARAMETER(seconds);
	struct gfps *s = data;
	uint64_t now = os_gettime_ns();

	bool changed;
	pthread_mutex_lock(&s->lock);
	changed = s->look_changed;
	s->look_changed = false;
	if (changed) {
		look_free(&s->cur);
		look_copy(&s->cur, &s->look);
	}
	pthread_mutex_unlock(&s->lock);

	if (changed || now >= s->next_ns) {
		s->next_ns = now + REFRESH_NS;
		const struct look *l = &s->cur;

		struct dstr t = {0};
		build_fps_text(l, &t, now);
		set_child_text(s, T_FPS, l, t.array ? t.array : "--", changed);
		dstr_free(&t);

		for (int k = 0; k < NVENC_LOAD_KINDS; k++) {
			if (!l->show_bar[k])
				continue;
			unsigned raw;
			if (nvenc_load_get(k, l->enc_gpu, &raw)) {
				s->shown_pct[k] = s->have[k] ? sc_live_smooth(s->shown_pct[k], (double)raw) : (double)raw;
				s->have[k] = true;
			} else {
				s->have[k] = false;
				s->shown_pct[k] = 0.0;
			}
			char pct[16];
			if (s->have[k])
				snprintf(pct, sizeof(pct), "%.0f%%", s->shown_pct[k]);
			else
				snprintf(pct, sizeof(pct), "--");
			set_child_text(s, T_LABEL(k), l, l->bar_label[k], changed);
			set_child_text(s, T_PCT(k), l, pct, changed);
		}
	}
	layout(s);
}

static void draw_rect(float x, float y, float w, float h, uint32_t rgba)
{
	if (w < 1.0f || h < 1.0f)
		return;
	gs_effect_t *solid = obs_get_base_effect(OBS_EFFECT_SOLID);
	gs_eparam_t *color = gs_effect_get_param_by_name(solid, "color");
	gs_technique_t *tech = gs_effect_get_technique(solid, "Solid");

	/* as OBS's Color Source does: linear path for correct alpha blending */
	struct vec4 c;
	const bool linear_srgb = gs_get_linear_srgb() || (rgba >> 24) < 0xFF;
	if (linear_srgb)
		vec4_from_rgba_srgb(&c, rgba);
	else
		vec4_from_rgba(&c, rgba);
	const bool previous = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(linear_srgb);

	gs_effect_set_vec4(color, &c);
	gs_matrix_push();
	gs_matrix_translate3f(x, y, 0.0f);
	gs_technique_begin(tech);
	gs_technique_begin_pass(tech, 0);
	gs_draw_quadf(NULL, 0, w, h);
	gs_technique_end_pass(tech);
	gs_technique_end(tech);
	gs_matrix_pop();

	gs_enable_framebuffer_srgb(previous);
}

static void render_child_at(obs_source_t *child, float x, float y)
{
	if (!child)
		return;
	gs_matrix_push();
	gs_matrix_translate3f(x, y, 0.0f);
	obs_source_video_render(child);
	gs_matrix_pop();
}

static void gfps_render(void *data, gs_effect_t *effect)
{
	UNUSED_PARAMETER(effect);
	struct gfps *s = data;
	const struct look *l = &s->cur;

	if (l->bk_opacity > 0) {
		uint32_t a = (uint32_t)(l->bk_opacity * 255 / 100);
		draw_rect(0.0f, 0.0f, (float)s->cx, (float)s->cy, a << 24);
	}
	render_child_at(s->text[T_FPS], 0.0f, 0.0f);

	float edge = l->outline ? (float)(l->size >= 48 ? 3 : 2) : 0.0f;
	for (int k = 0; k < NVENC_LOAD_KINDS; k++) {
		if (!l->show_bar[k])
			continue;
		float y = s->row_y[k], rh = s->row_h[k];
		float hl = (float)child_h(s, T_LABEL(k)), hp = (float)child_h(s, T_PCT(k));
		render_child_at(s->text[T_LABEL(k)], 0.0f, y + (rh - hl) * 0.5f);

		float by = y + (rh - s->bar_h) * 0.5f;
		if (edge > 0.0f)
			draw_rect(s->bar_x - edge, by - edge, s->bar_w + 2 * edge, s->bar_h + 2 * edge, BAR_EDGE);
		draw_rect(s->bar_x, by, s->bar_w, s->bar_h, BAR_TRACK);
		if (s->have[k]) {
			float fill = s->bar_w * (float)(s->shown_pct[k] / 100.0);
			draw_rect(s->bar_x, by, fill, s->bar_h,
				  sc_live_load_color(s->shown_pct[k], l->col_low, l->col_mid, l->col_high));
		}
		render_child_at(s->text[T_PCT(k)], s->pct_x, y + (rh - hp) * 0.5f);
	}
}

static uint32_t gfps_width(void *data)
{
	struct gfps *s = data;
	return s->cx;
}

static uint32_t gfps_height(void *data)
{
	struct gfps *s = data;
	return s->cy;
}

static void gfps_defaults(obs_data_t *settings)
{
	obs_data_set_default_string(settings, S_LABEL, obs_module_text("GameFps.DefaultLabel"));
	obs_data_set_default_bool(settings, S_SHOW_GEN, false);
	obs_data_set_default_bool(settings, S_SHOW_ENC, true);
	obs_data_set_default_string(settings, S_ENC_LABEL, obs_module_text("GameFps.EncoderDefaultLabel"));
	obs_data_set_default_bool(settings, S_SHOW_OFA, true);
	obs_data_set_default_string(settings, S_OFA_LABEL, obs_module_text("GameFps.OfaDefaultLabel"));
	obs_data_set_default_int(settings, S_ENC_GPU, 0);
	obs_data_set_default_int(settings, S_COL_LOW, DEF_COL_LOW);
	obs_data_set_default_int(settings, S_COL_MID, DEF_COL_MID);
	obs_data_set_default_int(settings, S_COL_HIGH, DEF_COL_HIGH);
	obs_data_t *font = obs_data_create();
	obs_data_set_string(font, "face", "Segoe UI");
	obs_data_set_string(font, "style", "Bold");
	obs_data_set_int(font, "size", 96);
	obs_data_set_int(font, "flags", OBS_FONT_BOLD);
	obs_data_set_default_obj(settings, S_FONT, font);
	obs_data_release(font);
	obs_data_set_default_int(settings, S_COLOR, 0xFFFFFFFF);
	obs_data_set_default_int(settings, S_FPS_COLOR, DEF_COL_LOW);
	obs_data_set_default_bool(settings, S_OUTLINE, true);
	obs_data_set_default_int(settings, S_BKOPACITY, 60);
}

static obs_properties_t *gfps_properties(void *data)
{
	UNUSED_PARAMETER(data);
	obs_properties_t *p = obs_properties_create();
	obs_property_t *info = obs_properties_add_text(p, "info", obs_module_text("GameFps.Info"), OBS_TEXT_INFO);
	obs_property_text_set_info_word_wrap(info, true);
	obs_properties_add_text(p, S_LABEL, obs_module_text("GameFps.Label"), OBS_TEXT_DEFAULT);
	obs_properties_add_bool(p, S_SHOW_GEN, obs_module_text("GameFps.ShowGenerated"));

	obs_properties_add_bool(p, S_SHOW_ENC, obs_module_text("GameFps.ShowEncoder"));
	obs_properties_add_text(p, S_ENC_LABEL, obs_module_text("GameFps.EncoderLabel"), OBS_TEXT_DEFAULT);
	obs_properties_add_bool(p, S_SHOW_OFA, obs_module_text("GameFps.ShowOfa"));
	obs_properties_add_text(p, S_OFA_LABEL, obs_module_text("GameFps.OfaLabel"), OBS_TEXT_DEFAULT);
	obs_property_t *gpu = obs_properties_add_list(p, S_ENC_GPU, obs_module_text("GameFps.EncoderGpu"),
						      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	int n = nvenc_load_gpu_count();
	if (n <= 0) {
		obs_property_list_add_int(gpu, obs_module_text("GameFps.EncoderGpuFirst"), 0);
	} else {
		for (int i = 0; i < n; i++) {
			char name[96], item[128];
			if (!nvenc_load_gpu_name(i, name, sizeof(name)))
				snprintf(name, sizeof(name), "NVIDIA GPU");
			snprintf(item, sizeof(item), "%d: %s", i, name);
			obs_property_list_add_int(gpu, item, i);
		}
	}
	obs_properties_add_color(p, S_COL_LOW, obs_module_text("GameFps.BarLow"));
	obs_properties_add_color(p, S_COL_MID, obs_module_text("GameFps.BarMid"));
	obs_properties_add_color(p, S_COL_HIGH, obs_module_text("GameFps.BarHigh"));

	obs_properties_add_font(p, S_FONT, obs_module_text("GameFps.Font"));
	obs_properties_add_color(p, S_FPS_COLOR, obs_module_text("GameFps.FpsColor"));
	obs_properties_add_color(p, S_COLOR, obs_module_text("GameFps.Color"));
	obs_properties_add_bool(p, S_OUTLINE, obs_module_text("GameFps.Outline"));
	obs_properties_add_int_slider(p, S_BKOPACITY, obs_module_text("GameFps.Background"), 0, 100, 1);
	return p;
}

static void gfps_enum_active(void *data, obs_source_enum_proc_t cb, void *param)
{
	struct gfps *s = data;
	for (int i = 0; i < T_COUNT; i++)
		if (s->text[i])
			cb(s->self, s->text[i], param);
}

struct obs_source_info game_fps_source = {
	.id = "grouwdi_game_fps",
	.type = OBS_SOURCE_TYPE_INPUT,
	.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
	.get_name = gfps_name,
	.create = gfps_create,
	.destroy = gfps_destroy,
	.update = gfps_update,
	.get_defaults = gfps_defaults,
	.get_properties = gfps_properties,
	.video_tick = gfps_tick,
	.video_render = gfps_render,
	.get_width = gfps_width,
	.get_height = gfps_height,
	.enum_active_sources = gfps_enum_active,
	.icon_type = OBS_ICON_TYPE_TEXT,
};
