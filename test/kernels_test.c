/* Copyright (C) 2026 Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 * Part of Grouwdi-OBS-OptiFlowFG. GPL-2.0-or-later, see LICENSE. */
/*
 * Checks that the GPU kernel math (src/kernels/sc-kernels-body.h, run here on the CPU)
 * gives exactly the same results as the CPU versions in sc-flowmath.c.
 * gcc -O2 -I../src -I../src/kernels kernels_test.c ../src/sc-flowmath.c -lm -o kernels_test
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "sc-flowmath.h"
#include "sc-kernels-body.h"

static int fails, checks;
#define CHECK(c, ...)                                   \
	do {                                            \
		checks++;                               \
		if (!(c)) {                             \
			fails++;                        \
			printf("FAIL: " __VA_ARGS__);   \
			printf("\n");                   \
		}                                       \
	} while (0)

static uint32_t rng = 12345;
static uint32_t rnd(void)
{
	rng = rng * 1664525u + 1013904223u;
	return rng >> 8;
}

static void reduce_test(uint32_t ow, uint32_t oh, uint32_t k, int mode)
{
	size_t pitch = (size_t)ow * 4 + 16; /* padded rows, like NVIDIA's output stride */
	uint8_t *raw = calloc(pitch * oh, 1);
	for (uint32_t y = 0; y < oh; y++)
		for (uint32_t x = 0; x < ow; x++) {
			int16_t v[2];
			for (int c = 0; c < 2; c++) {
				if (mode == 0) /* full range */
					v[c] = (int16_t)(rnd() & 0xffff);
				else if (mode == 1) /* small, hits the .5 rounding cases often */
					v[c] = (int16_t)((int)(rnd() % 7) - 3);
				else /* extremes */
					v[c] = (rnd() & 1) ? 32767 : -32768;
			}
			memcpy(raw + y * pitch + x * 4, v, 4);
		}
	uint32_t owa = (ow + k - 1) / k, oha = (oh + k - 1) / k;
	uint8_t *cpu = malloc((size_t)owa * oha * 4), *gpu = malloc((size_t)owa * oha * 4);
	sfm_downsample_raw(raw, pitch, ow, oh, k, cpu, owa, oha);
	for (uint32_t ya = 0; ya < oha; ya++)
		for (uint32_t xa = 0; xa < owa; xa++)
			sck_reduce_cell(raw, pitch, ow, oh, k, gpu, owa, xa, ya);
	CHECK(memcmp(cpu, gpu, (size_t)owa * oha * 4) == 0, "flow reduce %ux%u k=%u mode %d differs", ow, oh, k,
	      mode);
	free(raw);
	free(cpu);
	free(gpu);
}

static void changed_test(uint32_t w, uint32_t h, int pattern)
{
	size_t pitch = w; /* the plugin passes pitch = width */
	uint8_t *a = malloc(pitch * h), *b = malloc(pitch * h);
	for (size_t i = 0; i < pitch * h; i++) {
		a[i] = (uint8_t)rnd();
		int d = pattern == 0 ? 0 : pattern == 1 ? (int)(rnd() % 5) - 2 : (int)(rnd() % 256) - 128;
		int v = a[i] + d;
		b[i] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
	}
	size_t want = sfm_count_changed(a, b, pitch, w, h, 2);
	unsigned long long got = 0;
	unsigned segs = (w + SCK_SEG - 1) / SCK_SEG;
	for (uint32_t y = 0; y < h; y++)
		for (unsigned s = 0; s < segs; s++)
			got += sck_count_segment(a, b, pitch, w, y, s, 2);
	CHECK(got == want, "changed count %ux%u pattern %d: gpu %llu cpu %zu", w, h, pattern, got, want);
	free(a);
	free(b);
}

int main(void)
{
	/* the analysis grids the plugin can use: k = cell_px / grid (4/1, 4/2, 8/1, 8/2, 8/4) */
	const uint32_t ks[] = {2, 4, 8};
	const uint32_t sizes[][2] = {{1280, 720}, {1278, 718}, {1920, 1080}, {640, 360}, {2560, 1440}, {37, 21}};
	for (unsigned i = 0; i < sizeof(ks) / sizeof(ks[0]); i++)
		for (unsigned j = 0; j < sizeof(sizes) / sizeof(sizes[0]); j++)
			for (int mode = 0; mode < 3; mode++)
				reduce_test(sizes[j][0], sizes[j][1], ks[i], mode);
	const uint32_t gs[][2] = {{1280, 720}, {1920, 1080}, {1278, 718}, {33, 7}, {31, 3}};
	for (unsigned j = 0; j < sizeof(gs) / sizeof(gs[0]); j++)
		for (int p = 0; p < 3; p++)
			changed_test(gs[j][0], gs[j][1], p);
	printf("%d checks, %d failed\n", checks, fails);
	return fails ? 1 : 0;
}
