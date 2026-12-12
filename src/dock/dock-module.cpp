/*
 * Grouwdi-OBS-OptiFlowFG Dock - adds the "Grouwdi's OptiFlowFG" dock to OBS (Docks menu).
 *
 * The numbers come from the main Grouwdi-OBS-OptiFlowFG plugin, found at run time by name
 * (see optiflowfg-api.h), so this module never loads anything if the main plugin is missing;
 * the dock then just says so.
 *
 * Copyright (C) 2026 Grouwdi
 * Created by Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#include <obs-module.h>
#include <obs-frontend-api.h>
#include <util/config-file.h>
#include <plugin-support.h>

#include <QMainWindow>
#include <QPointer>

#include <windows.h>

#include "dock-widget.hpp"

OBS_DECLARE_MODULE()
OBS_MODULE_AUTHOR("Grouwdi")

#define DOCK_ID "grouwdi_optiflowfg_dock"
#define CFG_SECTION "GrouwdiOptiFlowFG"

static QPointer<OptiFlowDock> g_dock;

static HMODULE main_plugin()
{
	return GetModuleHandleW(L"Grouwdi-OBS-OptiFlowFG.dll");
}

static bool status_get(struct optiflowfg_status *st, int gpu)
{
	HMODULE m = main_plugin();
	if (!m)
		return false;
	auto fn = reinterpret_cast<optiflowfg_status_get_fn>(GetProcAddress(m, OPTIFLOWFG_STATUS_GET));
	return fn && fn(st, gpu) == 1;
}

static void load_watch(int on)
{
	HMODULE m = main_plugin();
	if (!m)
		return;
	auto fn = reinterpret_cast<optiflowfg_load_watch_fn>(GetProcAddress(m, OPTIFLOWFG_LOAD_WATCH));
	if (fn)
		fn(on);
}

static double obs_fps()
{
	return obs_get_active_fps();
}

static bool streaming()
{
	return obs_frontend_streaming_active();
}

static void save_settings()
{
	config_t *cfg = obs_frontend_get_user_config();
	if (!cfg || !g_dock)
		return;
	config_set_int(cfg, CFG_SECTION, "DockGpu", g_dock->gpu());
	config_set_bool(cfg, CFG_SECTION, "DockHistory", g_dock->showGraph());
}

static void on_event(enum obs_frontend_event event, void *)
{
	if (event == OBS_FRONTEND_EVENT_EXIT || event == OBS_FRONTEND_EVENT_SCRIPTING_SHUTDOWN) {
		if (g_dock)
			g_dock->shutdown();
	}
}

MODULE_EXPORT const char *obs_module_description(void)
{
	return "Grouwdi OBS OptiFlowFG dock: Game PC FPS and GPU load. Created by Grouwdi, https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG";
}

MODULE_EXPORT const char *obs_module_name(void)
{
	return "Grouwdi OBS OptiFlowFG Dock";
}

bool obs_module_load(void)
{
	auto *main_window = static_cast<QMainWindow *>(obs_frontend_get_main_window());
	if (!main_window) {
		obs_log(LOG_WARNING, "no OBS main window, dock not added");
		return true;
	}

	DockSource src;
	src.status = status_get;
	src.loadWatch = load_watch;
	src.obsFps = obs_fps;
	src.streaming = streaming;

	auto *dock = new OptiFlowDock(src, main_window);
	config_t *cfg = obs_frontend_get_user_config();
	if (cfg) {
		config_set_default_int(cfg, CFG_SECTION, "DockGpu", 0);
		config_set_default_bool(cfg, CFG_SECTION, "DockHistory", true);
		dock->setGpu((int)config_get_int(cfg, CFG_SECTION, "DockGpu"));
		dock->setShowGraph(config_get_bool(cfg, CFG_SECTION, "DockHistory"));
	}
	QObject::connect(dock, &OptiFlowDock::settingsChanged, []() { save_settings(); });

	if (!obs_frontend_add_dock_by_id(DOCK_ID, "Grouwdi's OptiFlowFG", dock)) {
		obs_log(LOG_WARNING, "could not add the OptiFlowFG dock");
		delete dock;
		return true;
	}
	g_dock = dock;
	obs_frontend_add_event_callback(on_event, nullptr);
#ifdef OPTIFLOWFG_VERSION_LABEL
	const char *version = OPTIFLOWFG_VERSION_LABEL;
#else
	const char *version = PLUGIN_VERSION;
#endif
	obs_log(LOG_INFO, "loaded (version %s)%s", version,
		main_plugin() ? "" : ", main OptiFlowFG plugin not loaded yet");
	return true;
}

void obs_module_unload(void)
{
	obs_frontend_remove_event_callback(on_event, nullptr);
	if (g_dock)
		g_dock->shutdown();
}
