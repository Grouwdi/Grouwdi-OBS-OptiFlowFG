/*
 * Grouwdi-OBS-OptiFlowFG - live GPU video encoder (NVENC) load (see nvenc-load.h).
 *
 * Copyright (C) 2026 Grouwdi
 * Created by Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#include "nvenc-load.h"

#include <obs-module.h>
#include <util/threading.h>
#include <util/platform.h>
#include <plugin-support.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

/* the few NVML declarations we need (from NVIDIA's nvml.h; x64 has one calling convention) */
typedef int nvmlReturn_t; /* 0 = NVML_SUCCESS */
typedef struct nvmlDevice_st *nvmlDevice_t;
typedef nvmlReturn_t (*nvml_init_fn)(void);
typedef nvmlReturn_t (*nvml_shutdown_fn)(void);
typedef nvmlReturn_t (*nvml_count_fn)(unsigned int *);
typedef nvmlReturn_t (*nvml_handle_fn)(unsigned int, nvmlDevice_t *);
typedef nvmlReturn_t (*nvml_name_fn)(nvmlDevice_t, char *, unsigned int);
typedef nvmlReturn_t (*nvml_util_fn)(nvmlDevice_t, unsigned int *, unsigned int *);

#define POLL_MS 250
#define RETRY_NS 5000000000ULL /* NVML not available: try again after this long */

static struct {
	pthread_mutex_t lock;
	bool ready;
	int refs;
	pthread_t thread;
	bool running;
	os_event_t *stop;

	/* written by the thread, under lock */
	int count;
	char names[NVENC_LOAD_MAX_GPUS][96];
	unsigned pct[NVENC_LOAD_KINDS][NVENC_LOAD_MAX_GPUS];
	bool ok[NVENC_LOAD_KINDS][NVENC_LOAD_MAX_GPUS];
} g;

/* thread-only state */
static HMODULE lib;
static nvml_init_fn p_init;
static nvml_shutdown_fn p_shutdown;
static nvml_count_fn p_count;
static nvml_handle_fn p_handle;
static nvml_name_fn p_name;
static nvml_util_fn p_util[NVENC_LOAD_KINDS]; /* encoder; optical flow (newer drivers only) */
static bool nvml_up;
static bool warned;
static bool announced; /* the GPU list is logged once per OBS session */

static HMODULE load_nvml(void)
{
	/* the driver installs nvml.dll in System32; older drivers only in NVSMI */
	HMODULE h = LoadLibraryExW(L"nvml.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
	if (h)
		return h;
	wchar_t pf[MAX_PATH], path[MAX_PATH];
	DWORD n = GetEnvironmentVariableW(L"ProgramW6432", pf, MAX_PATH);
	if (!n || n >= MAX_PATH)
		return NULL;
	if (_snwprintf(path, MAX_PATH, L"%ls\\NVIDIA Corporation\\NVSMI\\nvml.dll", pf) < 0)
		return NULL;
	path[MAX_PATH - 1] = 0;
	return LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
}

static bool start_nvml(void)
{
	lib = load_nvml();
	if (!lib)
		return false;
	p_init = (nvml_init_fn)(void *)GetProcAddress(lib, "nvmlInit_v2");
	p_shutdown = (nvml_shutdown_fn)(void *)GetProcAddress(lib, "nvmlShutdown");
	p_count = (nvml_count_fn)(void *)GetProcAddress(lib, "nvmlDeviceGetCount_v2");
	p_handle = (nvml_handle_fn)(void *)GetProcAddress(lib, "nvmlDeviceGetHandleByIndex_v2");
	p_name = (nvml_name_fn)(void *)GetProcAddress(lib, "nvmlDeviceGetName");
	p_util[NVENC_LOAD_ENCODER] = (nvml_util_fn)(void *)GetProcAddress(lib, "nvmlDeviceGetEncoderUtilization");
	p_util[NVENC_LOAD_OFA] = (nvml_util_fn)(void *)GetProcAddress(lib, "nvmlDeviceGetOfaUtilization");
	if (!p_init || !p_shutdown || !p_count || !p_handle || !p_name || !p_util[NVENC_LOAD_ENCODER] || p_init() != 0) {
		FreeLibrary(lib);
		lib = NULL;
		return false;
	}
	return true;
}

static void stop_nvml(void)
{
	if (nvml_up && p_shutdown)
		p_shutdown();
	nvml_up = false;
	if (lib)
		FreeLibrary(lib);
	lib = NULL;
}

static void poll(void)
{
	unsigned count = 0;
	if (p_count(&count) != 0)
		count = 0;
	if (count > NVENC_LOAD_MAX_GPUS)
		count = NVENC_LOAD_MAX_GPUS;

	char names[NVENC_LOAD_MAX_GPUS][96];
	unsigned pct[NVENC_LOAD_KINDS][NVENC_LOAD_MAX_GPUS];
	bool ok[NVENC_LOAD_KINDS][NVENC_LOAD_MAX_GPUS];
	memset(pct, 0, sizeof(pct));
	memset(ok, 0, sizeof(ok));
	for (unsigned i = 0; i < count; i++) {
		nvmlDevice_t dev = NULL;
		names[i][0] = 0;
		if (p_handle(i, &dev) != 0)
			continue;
		if (p_name(dev, names[i], sizeof(names[i])) != 0)
			snprintf(names[i], sizeof(names[i]), "NVIDIA GPU %u", i);
		names[i][sizeof(names[i]) - 1] = 0;
		for (int k = 0; k < NVENC_LOAD_KINDS; k++) {
			unsigned util = 0, period = 0;
			if (p_util[k] && p_util[k](dev, &util, &period) == 0) {
				pct[k][i] = util > 100 ? 100 : util;
				ok[k][i] = true;
			}
		}
	}

	pthread_mutex_lock(&g.lock);
	g.count = (int)count;
	memcpy(g.names, names, sizeof(names[0]) * count);
	memcpy(g.pct, pct, sizeof(pct));
	memcpy(g.ok, ok, sizeof(ok));
	pthread_mutex_unlock(&g.lock);
}

static void *worker(void *unused)
{
	UNUSED_PARAMETER(unused);
	os_set_thread_name("OptiFlowFG: encoder load");
	uint64_t retry_at = 0;
	do {
		if (!nvml_up && os_gettime_ns() >= retry_at) {
			nvml_up = start_nvml();
			if (nvml_up) {
				poll();
				pthread_mutex_lock(&g.lock);
				int n = g.count;
				pthread_mutex_unlock(&g.lock);
				if (!announced) {
					announced = true;
					obs_log(LOG_INFO, "GPU encoder load: reading from the NVIDIA driver, %d NVIDIA GPU(s)", n);
					for (int i = 0; i < n; i++)
						obs_log(LOG_INFO, "  GPU %d: %s", i, g.names[i]);
					if (!p_util[NVENC_LOAD_OFA])
						obs_log(LOG_INFO, "optical flow load: this NVIDIA driver doesn't report it");
				}
				warned = false;
			} else {
				retry_at = os_gettime_ns() + RETRY_NS;
				if (!warned)
					obs_log(LOG_WARNING, "GPU encoder load: NVIDIA's nvml.dll isn't available (no NVIDIA driver?), will keep trying");
				warned = true;
			}
		} else if (nvml_up) {
			poll();
		}
	} while (os_event_timedwait(g.stop, POLL_MS) == ETIMEDOUT);

	stop_nvml();
	pthread_mutex_lock(&g.lock);
	g.count = 0;
	pthread_mutex_unlock(&g.lock);
	return NULL;
}

void nvenc_load_init(void)
{
	memset(&g, 0, sizeof(g));
	g.ready = pthread_mutex_init(&g.lock, NULL) == 0;
}

static void stop_thread(void)
{
	if (!g.running)
		return;
	os_event_signal(g.stop);
	pthread_join(g.thread, NULL);
	os_event_destroy(g.stop);
	g.stop = NULL;
	g.running = false;
}

void nvenc_load_free(void)
{
	if (!g.ready)
		return;
	stop_thread();
	pthread_mutex_destroy(&g.lock);
	g.ready = false;
}

/* acquire/release are only called from OBS's UI thread (the dock opening and closing) */
void nvenc_load_acquire(void)
{
	if (!g.ready)
		return;
	if (g.refs++ > 0 || g.running)
		return;
	if (os_event_init(&g.stop, OS_EVENT_TYPE_MANUAL) != 0)
		return;
	if (pthread_create(&g.thread, NULL, worker, NULL) != 0) {
		os_event_destroy(g.stop);
		g.stop = NULL;
		return;
	}
	g.running = true;
}

void nvenc_load_release(void)
{
	if (!g.ready || g.refs <= 0)
		return;
	if (--g.refs == 0)
		stop_thread();
}

bool nvenc_load_get(int kind, int gpu, unsigned *percent)
{
	bool ok = false;
	if (!g.ready || gpu < 0 || kind < 0 || kind >= NVENC_LOAD_KINDS)
		return false;
	pthread_mutex_lock(&g.lock);
	if (gpu < g.count && g.ok[kind][gpu]) {
		*percent = g.pct[kind][gpu];
		ok = true;
	}
	pthread_mutex_unlock(&g.lock);
	return ok;
}

int nvenc_load_gpu_count(void)
{
	if (!g.ready)
		return 0;
	pthread_mutex_lock(&g.lock);
	int n = g.count;
	pthread_mutex_unlock(&g.lock);
	return n;
}

bool nvenc_load_gpu_name(int i, char *buf, size_t size)
{
	bool ok = false;
	if (!g.ready || !size)
		return false;
	pthread_mutex_lock(&g.lock);
	if (i >= 0 && i < g.count) {
		snprintf(buf, size, "%s", g.names[i]);
		ok = true;
	}
	pthread_mutex_unlock(&g.lock);
	return ok;
}
