/*
 * Grouwdi-OBS-OptiFlowFG - minimal PNG writer for diagnostic sample frames.
 *
 * Writes 8-bit RGB PNGs with stored (uncompressed) deflate blocks: no zlib
 * dependency, every viewer opens them. Only used for the "Save sample frames"
 * button, so file size is not a concern.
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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* rgba: w x h pixels, 4 bytes each (alpha ignored), rows linesize bytes apart.
 * path is UTF-8. Returns false if the file could not be written. */
bool sc_png_write_rgb(const char *path, const uint8_t *rgba, uint32_t w, uint32_t h, size_t linesize);

/* Same, into a memory buffer the caller frees with free(). For tests. */
uint8_t *sc_png_encode_rgb(const uint8_t *rgba, uint32_t w, uint32_t h, size_t linesize, size_t *out_len);

#ifdef __cplusplus
}
#endif
