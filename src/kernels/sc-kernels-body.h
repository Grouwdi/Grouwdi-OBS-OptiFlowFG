/*
 * Grouwdi-OBS-OptiFlowFG - per-thread bodies of the GPU kernels, shared with the CPU test
 * (test/kernels_test.c) so the GPU math can be checked against sc-flowmath.c on any PC.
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

#ifdef __CUDA_ARCH__
#define SCK_FN static __device__ inline
#else
#define SCK_FN static inline
#endif

#define SCK_SEG 32 /* pixels per thread in sc_gray_changed */

SCK_FN short sck_rd16(const unsigned char *p)
{
	return (short)(unsigned short)(p[0] | (p[1] << 8)); /* little endian, like rd16 */
}

SCK_FN short sck_mean_round(long long sum, long long n)
{
	/* same as sc-flowmath.c mean_round: halves away from zero */
	return (short)(sum >= 0 ? (sum + n / 2) / n : -((-sum + n / 2) / n));
}

SCK_FN void sck_reduce_cell(const unsigned char *src, unsigned long long pitch, unsigned ow, unsigned oh,
			    unsigned k, unsigned char *dst, unsigned owa, unsigned xa, unsigned ya)
{
	const unsigned y0 = ya * k, y1 = y0 + k < oh ? y0 + k : oh;
	const unsigned x0 = xa * k, x1 = x0 + k < ow ? x0 + k : ow;
	long long sx = 0, sy = 0;
	for (unsigned y = y0; y < y1; y++) {
		const unsigned char *p = src + (unsigned long long)y * pitch + (unsigned long long)x0 * 4;
		for (unsigned x = x0; x < x1; x++, p += 4) {
			sx += sck_rd16(p);
			sy += sck_rd16(p + 2);
		}
	}
	const long long n = (long long)(y1 - y0) * (long long)(x1 - x0);
	const short vx = n ? sck_mean_round(sx, n) : 0, vy = n ? sck_mean_round(sy, n) : 0;
	unsigned char *o = dst + ((unsigned long long)ya * owa + xa) * 4;
	o[0] = (unsigned char)((unsigned short)vx & 0xff);
	o[1] = (unsigned char)((unsigned short)vx >> 8);
	o[2] = (unsigned char)((unsigned short)vy & 0xff);
	o[3] = (unsigned char)((unsigned short)vy >> 8);
}

SCK_FN unsigned sck_count_segment(const unsigned char *a, const unsigned char *b, unsigned long long pitch,
				  unsigned w, unsigned y, unsigned seg, int min_delta)
{
	const unsigned x0 = seg * SCK_SEG, x1 = x0 + SCK_SEG < w ? x0 + SCK_SEG : w;
	const unsigned char *ra = a + (unsigned long long)y * pitch, *rb = b + (unsigned long long)y * pitch;
	unsigned n = 0;
	for (unsigned x = x0; x < x1; x++) {
		const int d = (int)ra[x] - (int)rb[x];
		if (d >= min_delta || -d >= min_delta)
			n++;
	}
	return n;
}
