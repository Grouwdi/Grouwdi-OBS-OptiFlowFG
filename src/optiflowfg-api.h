/*
 * Grouwdi-OBS-OptiFlowFG - small C API the OptiFlowFG dock reads its numbers through.
 *
 * The dock is a separate module (it is a Qt window, built with OBS's own compiler and Qt),
 * so it finds these functions in the main plugin DLL at run time by name. Keep them plain C
 * and only ever add fields to the end of the struct.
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

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPTIFLOWFG_API_VERSION 1
#define OPTIFLOWFG_GPU_NAME_MAX 96

struct optiflowfg_status {
	uint32_t size;    /* caller sets this to sizeof(struct optiflowfg_status) */
	uint32_t version; /* filled in: OPTIFLOWFG_API_VERSION */

	int32_t have_fps;  /* Motion Smoother reported in the last 2 seconds */
	double real_fps;   /* new frames from the capture card (the game PC) per second */
	double filled_fps; /* frames Motion Smoother generated per second */
	double in_fps;     /* all frames taken in per second */

	int32_t have_load[2]; /* 0 encoder, 1 optical flow engine */
	uint32_t load[2];     /* percent */

	int32_t gpu_count;
	char gpu_name[OPTIFLOWFG_GPU_NAME_MAX]; /* name of the GPU asked for */
};

/* Fill *st for NVIDIA GPU number gpu. Returns 1 on success, 0 if st->size is too small. */
typedef int (*optiflowfg_status_get_fn)(struct optiflowfg_status *st, int gpu);
/* While a caller wants GPU load readings: 1 to start (counted), 0 to stop. */
typedef void (*optiflowfg_load_watch_fn)(int on);

#define OPTIFLOWFG_STATUS_GET "optiflowfg_status_get"
#define OPTIFLOWFG_LOAD_WATCH "optiflowfg_load_watch"

#ifdef __cplusplus
}
#endif
