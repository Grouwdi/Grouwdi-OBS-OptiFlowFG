/*
 * Grouwdi-OBS-OptiFlowFG - minimal PNG writer (see sc-png.h).
 *
 * Copyright (C) 2026 Grouwdi
 * Created by Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#include "sc-png.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

static uint32_t crc_table[256];
static bool crc_ready;

static void crc_init(void)
{
	for (uint32_t n = 0; n < 256; n++) {
		uint32_t c = n;
		for (int k = 0; k < 8; k++)
			c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
		crc_table[n] = c;
	}
	crc_ready = true;
}

static uint32_t crc_update(uint32_t crc, const uint8_t *p, size_t n)
{
	for (size_t i = 0; i < n; i++)
		crc = crc_table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
	return crc;
}

static void put32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)(v >> 24);
	p[1] = (uint8_t)(v >> 16);
	p[2] = (uint8_t)(v >> 8);
	p[3] = (uint8_t)v;
}

/* append one chunk: length, type, data, crc */
static uint8_t *put_chunk(uint8_t *o, const char type[4], const uint8_t *data, size_t len)
{
	put32(o, (uint32_t)len);
	memcpy(o + 4, type, 4);
	if (len)
		memcpy(o + 8, data, len);
	uint32_t crc = crc_update(0xFFFFFFFFu, o + 4, len + 4) ^ 0xFFFFFFFFu;
	put32(o + 8 + len, crc);
	return o + 12 + len;
}

uint8_t *sc_png_encode_rgb(const uint8_t *rgba, uint32_t w, uint32_t h, size_t linesize, size_t *out_len)
{
	if (!crc_ready) /* first use is from one thread; the table is the same every time anyway */
		crc_init();
	const size_t row = 1 + (size_t)w * 3;
	const size_t raw_len = row * h;
	const size_t blocks = (raw_len + 65534) / 65535;
	const size_t z_len = 2 + raw_len + blocks * 5 + 4;
	const size_t total = 8 + (12 + 13) + (12 + z_len) + 12;

	uint8_t *raw = malloc(raw_len), *z = malloc(z_len), *png = malloc(total);
	if (!raw || !z || !png) {
		free(raw);
		free(z);
		free(png);
		return NULL;
	}
	for (uint32_t y = 0; y < h; y++) {
		uint8_t *d = raw + y * row;
		const uint8_t *s = rgba + (size_t)y * linesize;
		*d++ = 0; /* filter: none */
		for (uint32_t x = 0; x < w; x++) {
			*d++ = s[x * 4 + 0];
			*d++ = s[x * 4 + 1];
			*d++ = s[x * 4 + 2];
		}
	}

	/* zlib stream of stored deflate blocks */
	uint8_t *o = z;
	*o++ = 0x78;
	*o++ = 0x01;
	uint32_t a = 1, b = 0;
	for (size_t pos = 0; pos < raw_len;) {
		size_t n = raw_len - pos < 65535 ? raw_len - pos : 65535;
		*o++ = pos + n == raw_len ? 1 : 0; /* BFINAL, BTYPE = stored */
		*o++ = (uint8_t)n;
		*o++ = (uint8_t)(n >> 8);
		*o++ = (uint8_t)~n;
		*o++ = (uint8_t)(~n >> 8);
		memcpy(o, raw + pos, n);
		for (size_t i = 0; i < n; i++) {
			a = (a + raw[pos + i]) % 65521;
			b = (b + a) % 65521;
		}
		o += n;
		pos += n;
	}
	put32(o, (b << 16) | a);

	uint8_t *p = png;
	static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
	memcpy(p, sig, 8);
	p += 8;
	uint8_t ihdr[13];
	put32(ihdr, w);
	put32(ihdr + 4, h);
	ihdr[8] = 8;  /* bit depth */
	ihdr[9] = 2;  /* color type: RGB */
	ihdr[10] = 0; /* deflate */
	ihdr[11] = 0; /* filter method */
	ihdr[12] = 0; /* no interlace */
	p = put_chunk(p, "IHDR", ihdr, 13);
	p = put_chunk(p, "IDAT", z, z_len);
	p = put_chunk(p, "IEND", NULL, 0);

	free(raw);
	free(z);
	*out_len = (size_t)(p - png);
	return png;
}

static FILE *open_utf8(const char *path)
{
#ifdef _WIN32
	wchar_t wpath[1024];
	if (!MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 1024))
		return NULL;
	return _wfopen(wpath, L"wb");
#else
	return fopen(path, "wb");
#endif
}

bool sc_png_write_rgb(const char *path, const uint8_t *rgba, uint32_t w, uint32_t h, size_t linesize)
{
	size_t len = 0;
	uint8_t *png = sc_png_encode_rgb(rgba, w, h, linesize, &len);
	if (!png)
		return false;
	FILE *f = open_utf8(path);
	bool ok = f && fwrite(png, 1, len, f) == len;
	if (f)
		ok = (fclose(f) == 0) && ok;
	free(png);
	return ok;
}
