/*
 * Grouwdi-OBS-OptiFlowFG - the numbers the OptiFlowFG dock shows (see optiflowfg-api.h).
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
#include <util/platform.h>
#include <string.h>

#include "optiflowfg-api.h"
#include "sc-live.h"
#include "nvenc-load.h"

MODULE_EXPORT int optiflowfg_status_get(struct optiflowfg_status *st, int gpu)
{
	if (!st || st->size < sizeof(*st))
		return 0;
	uint32_t size = st->size;
	memset(st, 0, sizeof(*st));
	st->size = size;
	st->version = OPTIFLOWFG_API_VERSION;

	struct sc_live_rates r;
	if (sc_live_get(&r, os_gettime_ns())) {
		st->have_fps = 1;
		st->real_fps = r.real_fps;
		st->filled_fps = r.gen_fps;
		st->in_fps = r.in_fps;
	}

	if (gpu < 0 || gpu >= NVENC_LOAD_MAX_GPUS)
		gpu = 0;
	for (int k = 0; k < NVENC_LOAD_KINDS && k < 2; k++) {
		unsigned pct = 0;
		if (nvenc_load_get(k, gpu, &pct)) {
			st->have_load[k] = 1;
			st->load[k] = pct > 100 ? 100 : pct;
		}
	}
	st->gpu_count = nvenc_load_gpu_count();
	nvenc_load_gpu_name(gpu, st->gpu_name, sizeof(st->gpu_name));
	return 1;
}

MODULE_EXPORT void optiflowfg_load_watch(int on)
{
	if (on)
		nvenc_load_acquire();
	else
		nvenc_load_release();
}
