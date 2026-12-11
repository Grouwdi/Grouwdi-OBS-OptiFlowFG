/*
 * Grouwdi-OBS-OptiFlowFG - live frame counts (see sc-live.h).
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#include "sc-live.h"

#include <string.h>
#include <util/threading.h>

#define HALF_NS 500000000ULL  /* new rates every half second */
#define STALE_NS 2000000000ULL /* nothing reported for this long: no numbers */

struct bucket {
	uint32_t real, gen, in;
	uint64_t start_ns;
};

static struct {
	pthread_mutex_t lock;
	bool ready;
	const void *owner;
	uint64_t last_ns;   /* owner's last report */
	struct bucket prev; /* previous half second, complete */
	struct bucket cur;  /* half second being counted */
	bool have_prev;
	struct sc_live_rates rates;
	bool have_rates;
} g;

double sc_live_rate(uint32_t frames, uint64_t elapsed_ns)
{
	if (!elapsed_ns)
		return 0.0;
	return (double)frames * 1e9 / (double)elapsed_ns;
}

uint32_t sc_live_load_color(double pct, uint32_t low, uint32_t mid, uint32_t high)
{
	if (pct >= SC_LIVE_LOAD_HIGH)
		return high;
	if (pct >= SC_LIVE_LOAD_MID)
		return mid;
	return low;
}

double sc_live_smooth(double shown, double target)
{
	if (target < 0.0)
		target = 0.0;
	if (target > 100.0)
		target = 100.0;
	double v = shown + 0.35 * (target - shown);
	/* land exactly on the reading once close, so 0% and 100% are reachable */
	if (v - target < 0.5 && target - v < 0.5)
		v = target;
	return v;
}

void sc_live_init(void)
{
	memset(&g, 0, sizeof(g));
	g.ready = pthread_mutex_init(&g.lock, NULL) == 0;
}

void sc_live_free(void)
{
	if (g.ready)
		pthread_mutex_destroy(&g.lock);
	g.ready = false;
}

static void reset_locked(const void *owner, uint64_t now_ns)
{
	g.owner = owner;
	g.last_ns = now_ns;
	memset(&g.prev, 0, sizeof(g.prev));
	memset(&g.cur, 0, sizeof(g.cur));
	g.cur.start_ns = now_ns;
	g.have_prev = false;
	g.have_rates = false;
}

/* returns false if this report is from an instance that doesn't own the numbers */
static bool take_locked(const void *owner, uint64_t now_ns)
{
	if (g.owner != owner) {
		if (g.owner && now_ns - g.last_ns < STALE_NS)
			return false;
		reset_locked(owner, now_ns);
	} else if (now_ns - g.last_ns >= STALE_NS) {
		reset_locked(owner, now_ns); /* owner was paused (filter off, source hidden) */
	}
	g.last_ns = now_ns;

	if (now_ns - g.cur.start_ns >= HALF_NS) {
		/* close the half second: rates over the last full second (or half, at the start) */
		uint64_t end = now_ns;
		uint32_t real = g.cur.real, gen = g.cur.gen, in = g.cur.in;
		uint64_t start = g.cur.start_ns;
		if (g.have_prev) {
			real += g.prev.real;
			gen += g.prev.gen;
			in += g.prev.in;
			start = g.prev.start_ns;
		}
		g.rates.real_fps = sc_live_rate(real, end - start);
		g.rates.gen_fps = sc_live_rate(gen, end - start);
		g.rates.in_fps = sc_live_rate(in, end - start);
		g.have_rates = true;
		g.prev = g.cur;
		g.have_prev = true;
		memset(&g.cur, 0, sizeof(g.cur));
		g.cur.start_ns = now_ns;
	}
	return true;
}

void sc_live_frame(const void *owner, bool is_new, uint64_t now_ns)
{
	if (!g.ready)
		return;
	pthread_mutex_lock(&g.lock);
	if (take_locked(owner, now_ns)) {
		g.cur.in++;
		if (is_new)
			g.cur.real++;
	}
	pthread_mutex_unlock(&g.lock);
}

void sc_live_generated(const void *owner, uint64_t now_ns)
{
	if (!g.ready)
		return;
	pthread_mutex_lock(&g.lock);
	if (take_locked(owner, now_ns))
		g.cur.gen++;
	pthread_mutex_unlock(&g.lock);
}

void sc_live_release(const void *owner)
{
	if (!g.ready)
		return;
	pthread_mutex_lock(&g.lock);
	if (g.owner == owner) {
		g.owner = NULL;
		g.have_rates = false;
	}
	pthread_mutex_unlock(&g.lock);
}

bool sc_live_get(struct sc_live_rates *out, uint64_t now_ns)
{
	bool ok = false;
	if (!g.ready)
		return false;
	pthread_mutex_lock(&g.lock);
	if (g.owner && g.have_rates && now_ns - g.last_ns < STALE_NS) {
		*out = g.rates;
		ok = true;
	}
	pthread_mutex_unlock(&g.lock);
	return ok;
}
