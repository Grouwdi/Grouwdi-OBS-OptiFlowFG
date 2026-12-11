/*
 * Grouwdi-OBS-OptiFlowFG - "Game PC FPS" source.
 *
 * Shows, live, how many real (new) frames per second Motion Smoother is getting from
 * the capture card, which is what the game PC is sending. Drawn by a private copy of
 * OBS's own Text (GDI+) source, so it looks and renders like any text source. Meant to
 * sit in a scene that is not streamed and be popped out with a Windowed Projector.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#include <obs-module.h>
#include <util/platform.h>
#include <util/dstr.h>
#include <util/threading.h>
#include <string.h>
#include <plugin-support.h>

#include "sc-live.h"

#define S_LABEL "label"
#define S_SHOW_GEN "show_generated"
#define S_FONT "font"
#define S_COLOR "color"
#define S_OUTLINE "outline"
#define S_BKOPACITY "bk_opacity"

#define REFRESH_NS 250000000ULL /* re-check the numbers 4 times a second */

struct look {
	char *label;
	bool show_gen;
	char *face;     /* never empty: falls back to Arial */
	int size;       /* never 0: falls back to 96 */
	int64_t flags;  /* OBS_FONT_BOLD etc. */
	uint32_t color; /* 0xBBGGRR, as OBS color properties store it */
	bool outline;
	int bk_opacity;
};

struct gfps {
	obs_source_t *self;
	obs_source_t *text; /* private Text (GDI+) child; only touched on the graphics thread after create */
	pthread_mutex_t lock;
	struct look look;  /* latest settings (written by update on any thread, under lock) */
	bool look_changed; /* under lock */
	char *shown;       /* text currently on screen (graphics thread) */
	uint64_t next_ns;
};

static const char *gfps_name(void *unused)
{
	UNUSED_PARAMETER(unused);
	return obs_module_text("GameFps.Name");
}

static void look_free(struct look *l)
{
	bfree(l->label);
	bfree(l->face);
	memset(l, 0, sizeof(*l));
}

static void look_copy(struct look *dst, const struct look *src)
{
	*dst = *src;
	dst->label = bstrdup(src->label ? src->label : "");
	dst->face = bstrdup(src->face ? src->face : "Arial");
}

/* read our settings into plain values, with safe fallbacks for the font (the GDI+ text
 * source never builds a font when the face is empty and the size is 0, and then crashes
 * measuring text, so we always hand it a real face and size) */
static void look_read(struct look *l, obs_data_t *settings)
{
	l->label = bstrdup(obs_data_get_string(settings, S_LABEL));
	l->show_gen = obs_data_get_bool(settings, S_SHOW_GEN);
	l->face = NULL;
	l->size = 0;
	l->flags = 0;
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
	l->outline = obs_data_get_bool(settings, S_OUTLINE);
	l->bk_opacity = (int)obs_data_get_int(settings, S_BKOPACITY);
	if (l->bk_opacity < 0 || l->bk_opacity > 100)
		l->bk_opacity = 60;
}

/* the child's settings: every value set explicitly (no shared or default-only objects) */
static obs_data_t *child_settings(const struct look *l, const char *text)
{
	obs_data_t *c = obs_data_create();
	obs_data_t *font = obs_data_create();
	obs_data_set_string(font, "face", l->face);
	obs_data_set_int(font, "size", l->size);
	obs_data_set_int(font, "flags", l->flags);
	obs_data_set_obj(c, "font", font);
	obs_data_release(font);
	obs_data_set_int(c, "color", l->color);
	obs_data_set_int(c, "opacity", 100);
	obs_data_set_bool(c, "outline", l->outline);
	obs_data_set_int(c, "outline_size", 4);
	obs_data_set_int(c, "outline_color", 0x000000);
	obs_data_set_int(c, "outline_opacity", 100);
	obs_data_set_int(c, "bk_color", 0x000000);
	obs_data_set_int(c, "bk_opacity", l->bk_opacity);
	obs_data_set_bool(c, "antialiasing", true);
	obs_data_set_string(c, "text", text && *text ? text : "--");
	return c;
}

static void build_text(const struct look *l, struct dstr *out, uint64_t now)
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

	const char *id = obs_get_latest_input_type_id("text_gdiplus");
	if (id) {
		obs_data_t *c = child_settings(&s->look, "--");
		s->text = obs_source_create_private(id, "Game PC FPS text", c);
		obs_data_release(c);
	}
	if (!s->text)
		obs_log(LOG_WARNING, "[Game PC FPS] OBS's Text (GDI+) source isn't available, so nothing can be shown");
	s->shown = bstrdup("--");
	return s;
}

static void gfps_destroy(void *data)
{
	struct gfps *s = data;
	obs_source_release(s->text);
	look_free(&s->look);
	pthread_mutex_destroy(&s->lock);
	bfree(s->shown);
	bfree(s);
}

static void gfps_tick(void *data, float seconds)
{
	UNUSED_PARAMETER(seconds);
	struct gfps *s = data;
	uint64_t now = os_gettime_ns();

	struct look l;
	bool changed;
	pthread_mutex_lock(&s->lock);
	changed = s->look_changed;
	s->look_changed = false;
	look_copy(&l, &s->look);
	pthread_mutex_unlock(&s->lock);

	if (changed || now >= s->next_ns) {
		s->next_ns = now + REFRESH_NS;
		struct dstr t = {0};
		build_text(&l, &t, now);
		const char *txt = t.array ? t.array : "--";
		if (s->text && (changed || !s->shown || strcmp(s->shown, txt) != 0)) {
			obs_data_t *c = child_settings(&l, txt);
			obs_source_update(s->text, c);
			obs_data_release(c);
			bfree(s->shown);
			s->shown = bstrdup(txt);
		}
		dstr_free(&t);
	}
	look_free(&l);
}

static void gfps_render(void *data, gs_effect_t *effect)
{
	UNUSED_PARAMETER(effect);
	struct gfps *s = data;
	if (s->text)
		obs_source_video_render(s->text);
}

static uint32_t gfps_width(void *data)
{
	struct gfps *s = data;
	return s->text ? obs_source_get_width(s->text) : 0;
}

static uint32_t gfps_height(void *data)
{
	struct gfps *s = data;
	return s->text ? obs_source_get_height(s->text) : 0;
}

static void gfps_defaults(obs_data_t *settings)
{
	obs_data_set_default_string(settings, S_LABEL, obs_module_text("GameFps.DefaultLabel"));
	obs_data_set_default_bool(settings, S_SHOW_GEN, false);
	obs_data_t *font = obs_data_create();
	obs_data_set_default_string(font, "face", "Arial");
	obs_data_set_default_string(font, "style", "Bold");
	obs_data_set_default_int(font, "size", 96);
	obs_data_set_default_obj(settings, S_FONT, font);
	obs_data_release(font);
	obs_data_set_default_int(settings, S_COLOR, 0xFFFFFFFF);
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
	obs_properties_add_font(p, S_FONT, obs_module_text("GameFps.Font"));
	obs_properties_add_color(p, S_COLOR, obs_module_text("GameFps.Color"));
	obs_properties_add_bool(p, S_OUTLINE, obs_module_text("GameFps.Outline"));
	obs_properties_add_int_slider(p, S_BKOPACITY, obs_module_text("GameFps.Background"), 0, 100, 1);
	return p;
}

static void gfps_enum_active(void *data, obs_source_enum_proc_t cb, void *param)
{
	struct gfps *s = data;
	if (s->text)
		cb(s->self, s->text, param);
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
