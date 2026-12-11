/* Tests for sc-live.c (the numbers behind the "Game PC FPS" source).
 * Build: gcc -I../src -I<obs>/libobs live_test.c ../src/sc-live.c -lpthread */
#include <stdio.h>
#include <math.h>
#include "sc-live.h"

static int fails;
#define CHECK(c, ...)                                  \
	do {                                           \
		if (!(c)) {                            \
			fails++;                       \
			printf("FAIL line %d: ", __LINE__); \
			printf(__VA_ARGS__);           \
			printf("\n");                  \
		}                                      \
	} while (0)

#define MS 1000000ULL
static const char A = 'a', B = 'b';

/* feed `seconds` of 60 Hz ticks starting at t, `real_every`: every Nth tick is new.
 * Each repeat is also reported as generated (Fill mode fills every repeat). */
static uint64_t feed(const void *owner, uint64_t t, double seconds, int real_every)
{
	int n = (int)(seconds * 60.0 + 0.5);
	for (int i = 0; i < n; i++) {
		bool is_new = (i % real_every) == 0;
		sc_live_frame(owner, is_new, t);
		if (!is_new)
			sc_live_generated(owner, t);
		t += 16666667ULL;
	}
	return t;
}

int main(void)
{
	struct sc_live_rates r;
	sc_live_init();
	uint64_t t = 1000 * MS;

	CHECK(!sc_live_get(&r, t), "no numbers before anything reports");

	t = feed(&A, t, 3.0, 1); /* full 60 real */
	CHECK(sc_live_get(&r, t), "numbers after 3 s");
	CHECK(fabs(r.real_fps - 60.0) < 1.5, "60 real: got %.2f", r.real_fps);
	CHECK(fabs(r.gen_fps) < 0.5, "nothing generated: got %.2f", r.gen_fps);
	CHECK(fabs(r.in_fps - 60.0) < 1.5, "60 in: got %.2f", r.in_fps);

	t = feed(&A, t, 3.0, 2); /* game locked at 30 */
	CHECK(sc_live_get(&r, t), "numbers at 30");
	CHECK(fabs(r.real_fps - 30.0) < 1.5, "30 real: got %.2f", r.real_fps);
	CHECK(fabs(r.gen_fps - 30.0) < 1.5, "30 generated: got %.2f", r.gen_fps);

	t = feed(&A, t, 3.0, 3); /* every 3rd frame new: 20 real */
	CHECK(sc_live_get(&r, t), "numbers at 20");
	CHECK(fabs(r.real_fps - 20.0) < 1.5, "every 3rd new = 20 real: got %.2f", r.real_fps);

	/* a second instance can't take over while the first is reporting */
	uint64_t t2 = t;
	for (int i = 0; i < 120; i++) {
		sc_live_frame(&B, false, t2);
		sc_live_frame(&A, true, t2);
		t2 += 16666667ULL;
	}
	t = t2;
	CHECK(sc_live_get(&r, t), "numbers with two instances");
	CHECK(fabs(r.real_fps - 60.0) < 1.5, "owner A's numbers win: got %.2f", r.real_fps);

	/* owner stops (filter off): stale after 2 s */
	CHECK(sc_live_get(&r, t + 1900 * MS), "still shown 1.9 s after the last frame");
	CHECK(!sc_live_get(&r, t + 2100 * MS), "gone 2.1 s after the last frame");

	/* then B takes over */
	t += 3000 * MS;
	t = feed(&B, t, 2.0, 2);
	CHECK(sc_live_get(&r, t), "B reports after A went quiet");
	CHECK(fabs(r.real_fps - 30.0) < 1.5, "B's 30: got %.2f", r.real_fps);

	/* release drops the numbers at once */
	sc_live_release(&B);
	CHECK(!sc_live_get(&r, t), "released: no numbers");

	/* resumed owner: old counts don't leak into the new numbers */
	t = feed(&A, t + 5000 * MS, 1.0, 1);
	t = feed(&A, t, 1.0, 1);
	CHECK(sc_live_get(&r, t), "A resumed");
	CHECK(fabs(r.real_fps - 60.0) < 1.5, "resumed at 60: got %.2f", r.real_fps);

	CHECK(sc_live_rate(30, 500 * MS) == 60.0, "rate helper");
	CHECK(sc_live_rate(5, 0) == 0.0, "rate helper with no time");

	/* encoder load bar: colors at the thresholds, smoothing reaches the reading */
	CHECK(sc_live_load_color(0.0, 1, 2, 3) == 1, "0%% is low color");
	CHECK(sc_live_load_color(69.9, 1, 2, 3) == 1, "69.9%% is low color");
	CHECK(sc_live_load_color(70.0, 1, 2, 3) == 2, "70%% is mid color");
	CHECK(sc_live_load_color(89.9, 1, 2, 3) == 2, "89.9%% is mid color");
	CHECK(sc_live_load_color(90.0, 1, 2, 3) == 3, "90%% is high color");
	CHECK(sc_live_load_color(100.0, 1, 2, 3) == 3, "100%% is high color");
	{
		double v = 0.0;
		for (int i = 0; i < 40; i++)
			v = sc_live_smooth(v, 100.0);
		CHECK(v == 100.0, "smoothing reaches 100: got %.3f", v);
		for (int i = 0; i < 40; i++)
			v = sc_live_smooth(v, 0.0);
		CHECK(v == 0.0, "smoothing reaches 0: got %.3f", v);
		v = sc_live_smooth(50.0, 250.0);
		CHECK(v <= 100.0 && v > 50.0, "readings over 100 are clamped: got %.3f", v);
		v = sc_live_smooth(50.0, -5.0);
		CHECK(v >= 0.0 && v < 50.0, "readings under 0 are clamped: got %.3f", v);
		v = sc_live_smooth(40.0, 60.0);
		CHECK(v > 40.0 && v < 60.0, "one step moves part of the way: got %.3f", v);
	}

	sc_live_free();
	printf(fails ? "%d FAILED\n" : "live_test: all passed\n", fails);
	return fails != 0;
}
