/*
 * Grouwdi-OBS-OptiFlowFG - live GPU video encoder (NVENC) load.
 *
 * Reads the encoder and optical flow engine utilization NVIDIA's driver reports (NVML,
 * nvmlDeviceGetEncoderUtilization / nvmlDeviceGetOfaUtilization)
 * on a small background thread, 4 times a second. nvml.dll comes with the NVIDIA driver and is
 * loaded at run time; nothing of NVIDIA's ships with the plugin. Only those two hardware
 * engines are measured, not the GPU's 3D/compute load.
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

#ifdef __cplusplus
extern "C" {
#endif

#define NVENC_LOAD_MAX_GPUS 8

enum { NVENC_LOAD_ENCODER, NVENC_LOAD_OFA, NVENC_LOAD_KINDS };

void nvenc_load_init(void); /* module load */
void nvenc_load_free(void); /* module unload */

/* each user (the OptiFlowFG dock, while it is open) holds a reference while it exists; the polling thread
 * runs only while someone does */
void nvenc_load_acquire(void);
void nvenc_load_release(void);

/* latest load (0-100) of the video encoder (NVENC_LOAD_ENCODER) or the optical flow engine
 * (NVENC_LOAD_OFA, nvmlDeviceGetOfaUtilization, newer drivers only) of NVIDIA GPU number gpu;
 * false if there's no reading */
bool nvenc_load_get(int kind, int gpu, unsigned *percent);

/* NVIDIA GPUs found so far (0 until the first reading); name of GPU i into buf */
int nvenc_load_gpu_count(void);
bool nvenc_load_gpu_name(int i, char *buf, size_t size);

#ifdef __cplusplus
}
#endif
