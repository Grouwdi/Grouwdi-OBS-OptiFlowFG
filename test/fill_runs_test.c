/* Copyright (C) 2026 Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 * Part of Grouwdi-OBS-OptiFlowFG. GPL-2.0-or-later, see LICENSE. */
/* Fill-only mode with longer runs of repeated frames ("Fill up to" setting).
 * Feeds runs of 1..5 repeats and checks every decision for each fill limit and delay:
 * a run is filled only when it is no longer than the limit AND the delay can see the
 * next new frame; real frames are always shown untouched.
 *   gcc -O2 -I../src fill_runs_test.c ../src/sc-timing.c -lm -o frt && ./frt */
#include <math.h>
#include <stdio.h>

#include "sc-timing.h"

static int fails;

static void run(int fill_repeats, int delay)
{
	struct sct_engine e;
	sct_init(&e, delay - 1);
	e.fill_only = true;
	e.fill_repeats = fill_repeats;
	int L = delay - 1;

	/* pattern: new frame, then runs of 1,2,3,4,5 repeats, repeated 4 times */
	int is_new[400] = {0}, n = 0;
	for (int rep = 0; rep < 4; rep++)
		for (int r = 1; r <= 5; r++) {
			is_new[n++] = 1;
			n += r;
		}
	is_new[n++] = 1;

	int filled[6] = {0}, missed[6] = {0}, bad = 0;
	for (int t = 0; t < n; t++) {
		sct_push(&e, t, is_new[t] != 0, 0.0, 0.0, false, false);
		int k = t - L;
		if (k < 0)
			continue;
		struct sct_decision d = sct_decide(&e, k, t);
		/* expected: find frames around k */
		int a = k;
		while (!is_new[a])
			a--;
		int b = k + 1;
		while (b < n && !is_new[b])
			b++;
		int run = b - a - 1; /* repeats in this run */
		{
			/* diagnostics helper agrees with the pattern (lower bound while unseen) */
			int rl = sct_run_length(&e, k, t);
			int want = is_new[k] ? 0 : (b <= t ? run : t - a);
			if (rl != want)
				bad++;
		}
		if (is_new[k]) {
			if (!(d.kind == SCT_PASS && d.a == k))
				bad++;
			continue;
		}
		/* whole runs only: never half filled */
		bool expect_fill = run <= fill_repeats && run <= L;
		if (expect_fill) {
			double al = (double)(k - a) / (double)(b - a);
			if (d.kind == SCT_INTERP && d.a == a && d.b == b && fabs(d.alpha - al) < 1e-12 &&
			    d.mode == SCT_MODE_FILL)
				filled[run]++;
			else
				bad++;
		} else {
			if (d.kind == SCT_PASS && d.a == a)
				missed[run]++;
			else
				bad++;
		}
	}
	printf("fill up to %d, delay %d: filled runs of 1..5 = %d/%d/%d/%d/%d repeats, left %d/%d/%d/%d/%d, %s\n",
	       fill_repeats, delay, filled[1], filled[2], filled[3], filled[4], filled[5], missed[1], missed[2],
	       missed[3], missed[4], missed[5], bad ? "WRONG" : "ok");
	/* every run up to the usable limit is filled completely, none beyond, none partly */
	int lim = fill_repeats < L ? fill_repeats : L;
	for (int r = 1; r <= 5; r++) {
		int total = 4 * r;
		if (r <= lim && filled[r] != total)
			bad++;
		if (r > lim && filled[r] != 0)
			bad++;
	}
	fails += bad != 0;
}

int main(void)
{
	for (int f = 2; f <= 4; f++)
		for (int d = 3; d <= 7; d++)
			run(f, d);
	printf("%s\n", fails ? "FAILED" : "ALL PASSED");
	return fails;
}
