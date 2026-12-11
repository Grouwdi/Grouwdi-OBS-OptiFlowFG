/*
 * Grouwdi-OBS-OptiFlowFG - live GPU video encoder (NVENC) load.
 *
 * Reads the encoder utilization NVIDIA's driver reports (NVML, nvmlDeviceGetEncoderUtilization)
 * on a small background thread, 4 times a second. nvml.dll comes with the NVIDIA driver and is
 * loaded at run time; nothing of NVIDIA's ships with the plugin. Only the video encoder is
 * measured, not the GPU's 3D/compute load.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVENC_LOAD_MAX_GPUS 8

void nvenc_load_init(void); /* module load */
void nvenc_load_free(void); /* module unload */

/* each user (a Game PC FPS source) holds a reference while it exists; the polling thread
 * runs only while someone does */
void nvenc_load_acquire(void);
void nvenc_load_release(void);

/* latest encoder load (0-100) of NVIDIA GPU number gpu; false if there's no reading */
bool nvenc_load_get(int gpu, unsigned *percent);

/* NVIDIA GPUs found so far (0 until the first reading); name of GPU i into buf */
int nvenc_load_gpu_count(void);
bool nvenc_load_gpu_name(int i, char *buf, size_t size);

#ifdef __cplusplus
}
#endif
