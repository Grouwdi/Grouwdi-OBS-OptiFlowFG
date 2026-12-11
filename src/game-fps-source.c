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
#include <plugin-support.h>

#include "sc-live.h"

#define S_LABEL "label"
#define S_SHOW_GEN "show_generated"
#define S_FONT "font"
#define S_COLOR "color"
#define S_OUTLINE "outline"
#define S_BKOPACITY "bk_opacity"

#define REFRESH_NS 250000000ULL /* re-check the numbers 4 times a second */

struct gfps {
	obs_source_t *self;
	obs_source_t *text; /* private Text (GDI+) child */
	obs_data_t *cfg;    /* our settings, kept for rebuilding the child's */
	char *shown;        /* text currently on screen */
	uint64_t next_ns;
};

static const char *gfps_name(void *unused)
{
	UNUSED_PARAMETER(unused);
	return obs_module_text("GameFps.Name");
}

/* the child's settings: our look plus the current text */
static obs_data_t *child_settings(struct gfps *s, const char *text)
{
	obs_data_t *c = obs_data_create();
	obs_data_t *font = obs_data_get_obj(s->cfg, S_FONT);
	if (font) {
		obs_data_set_obj(c, "font", font);
		obs_data_release(font);
	}
	obs_data_set_int(c, "color", obs_data_get_int(s->cfg, S_COLOR) & 0xFFFFFF);
	obs_data_set_int(c, "opacity", 100);
	bool outline = obs_data_get_bool(s->cfg, S_OUTLINE);
	obs_data_set_bool(c, "outline", outline);
	obs_data_set_int(c, "outline_size", 4);
	obs_data_set_int(c, "outline_color", 0x000000);
	obs_data_set_int(c, "outline_opacity", 100);
	obs_data_set_int(c, "bk_color", 0x000000);
	obs_data_set_int(c, "bk_opacity", obs_data_get_int(s->cfg, S_BKOPACITY));
	obs_data_set_bool(c, "antialiasing", true);
	obs_data_set_string(c, "text", text);
	return c;
}

static void build_text(struct gfps *s, struct dstr *out, uint64_t now)
{
	struct sc_live_rates r;
	const char *label = obs_data_get_string(s->cfg, S_LABEL);
	if (!sc_live_get(&r, now)) {
		dstr_printf(out, "%s--", label);
		return;
	}
	dstr_printf(out, "%s%.0f", label, r.real_fps);
	if (obs_data_get_bool(s->cfg, S_SHOW_GEN))
		dstr_catf(out, "\n%s%.0f", obs_module_text("GameFps.GeneratedLine"), r.gen_fps);
}

static void push_text(struct gfps *s, const char *text, bool force)
{
	if (!s->text)
		return;
	if (!force && s->shown && strcmp(s->shown, text) == 0)
		return; /* unchanged: don't make the text source redraw */
	obs_data_t *c = child_settings(s, text);
	obs_source_update(s->text, c);
	obs_data_release(c);
	bfree(s->shown);
	s->shown = bstrdup(text);
}

static void gfps_update(void *data, obs_data_t *settings)
{
	struct gfps *s = data;
	obs_data_release(s->cfg);
	s->cfg = settings;
	obs_data_addref(settings);
	struct dstr t = {0};
	build_text(s, &t, os_gettime_ns());
	push_text(s, t.array ? t.array : "", true);
	dstr_free(&t);
}

static void *gfps_create(obs_data_t *settings, obs_source_t *source)
{
	struct gfps *s = bzalloc(sizeof(*s));
	s->self = source;
	s->cfg = settings;
	obs_data_addref(settings);

	const char *id = obs_get_latest_input_type_id("text_gdiplus");
	if (id) {
		obs_data_t *c = child_settings(s, "--");
		s->text = obs_source_create_private(id, "Game PC FPS text", c);
		obs_data_release(c);
	}
	if (!s->text)
		obs_log(LOG_WARNING, "[Game PC FPS] OBS's Text (GDI+) source isn't available, so nothing can be shown");
	gfps_update(s, settings);
	return s;
}

static void gfps_destroy(void *data)
{
	struct gfps *s = data;
	obs_source_release(s->text);
	obs_data_release(s->cfg);
	bfree(s->shown);
	bfree(s);
}

static void gfps_tick(void *data, float seconds)
{
	UNUSED_PARAMETER(seconds);
	struct gfps *s = data;
	uint64_t now = os_gettime_ns();
	if (now < s->next_ns)
		return;
	s->next_ns = now + REFRESH_NS;
	struct dstr t = {0};
	build_text(s, &t, now);
	push_text(s, t.array ? t.array : "", false);
	dstr_free(&t);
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
