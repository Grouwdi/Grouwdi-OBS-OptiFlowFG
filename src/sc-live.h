/*
 * Grouwdi-OBS-OptiFlowFG - live frame counts shared between Motion Smoother and the
 * "Game PC FPS" source.
 *
 * Motion Smoother reports every frame it takes in (new or repeated) and every frame it
 * generates. The counts are turned into per-second rates over a rolling 1-second window,
 * refreshed every half second. One Motion Smoother instance owns the numbers at a time:
 * the first to report keeps them until it stops reporting for 2 seconds.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct sc_live_rates {
	double real_fps; /* new frames from the source (the game PC) per second */
	double gen_fps;  /* frames Motion Smoother generated per second */
	double in_fps;   /* all frames taken in per second (new + repeated) */
};

void sc_live_init(void);
void sc_live_free(void);

/* Motion Smoother: one call per frame taken in, and one per generated frame shown.
 * owner identifies the filter instance; now_ns is os_gettime_ns(). */
void sc_live_frame(const void *owner, bool is_new, uint64_t now_ns);
void sc_live_generated(const void *owner, uint64_t now_ns);
/* Motion Smoother destroyed: drop ownership so another instance can report. */
void sc_live_release(const void *owner);

/* Latest rates. Returns false when nothing has reported for 2 seconds. */
bool sc_live_get(struct sc_live_rates *out, uint64_t now_ns);

/* Pure helper, also used by the tests: frames counted over elapsed_ns -> per second. */
double sc_live_rate(uint32_t frames, uint64_t elapsed_ns);

/* Encoder load bar helpers (pure, tested): the color for a load in percent (below 70: low,
 * 70 to below 90: mid, 90 and up: high), and one smoothing step toward a new reading,
 * clamped to 0-100. */
#define SC_LIVE_LOAD_MID 70.0
#define SC_LIVE_LOAD_HIGH 90.0
uint32_t sc_live_load_color(double pct, uint32_t low, uint32_t mid, uint32_t high);
double sc_live_smooth(double shown, double target);

#ifdef __cplusplus
}
#endif
