Tests run on Linux/macOS with gcc against the OBS 31.1.1 headers (libobs calls are stubbed).
L = path to obs-studio/libobs, /tmp/gen = generated obsconfig.h.

Capture Smoother filter:
  gcc -O2 -I../src -I$L -I/tmp/gen harness.c ../src/capture-smoother-filter.c ../src/sc-core.c stubs2.c \
      $L/util/bmem.c $L/util/dstr.c $L/util/utf8.c -lm -lpthread -o csh && ./csh
Motion Smoother filter (mock NVIDIA GPU):
  gcc -O2 -DSC_TEST_HARNESS -I../src -I../src/kernels -I$L -I/tmp/gen motion_harness.c ../src/motion-smoother-filter.c \
      ../src/sc-timing.c ../src/sc-flowmath.c ../src/sc-png.c ../src/sc-live.c stubs2.c $L/util/bmem.c $L/util/dstr.c $L/util/utf8.c \
      -lm -lpthread -o mh && ./mh
  Add -DOVERLOAD_W=640 to test the overload guard, -DFG_DEV_TOOLS for the sample tool tests.
  Add -DFG_GPU_CHECKS=1 to test the (off by default) CUDA motion checks instead.
  Run with MH_GPU_AHEAD=2 to repeat every scenario with the GPU working 2 frames ahead
  (the delay is raised by one so the results should match the normal run).
  Run with MH_OD=1 to repeat them with motion measured only when needed (Fill missing
  frames only); combine with MH_GPU_AHEAD=2. Run the modes one at a time: the sample-frame
  test shares /tmp/mh_cfg.
  (Without -DFG_DEV_TOOLS the two sample-tool checks fail: that tool is compiled out.)
Live frame counts behind the "Game PC FPS" source:
  gcc -O2 -I../src -I$L live_test.c ../src/sc-live.c -lpthread -lm -o lt && ./lt
Retiming engine against reference vectors:
  gcc -O2 -I../src timing_test.c ../src/sc-timing.c -lm -o tt && ./tt vectors/*.csv
  SCT_FILL_ONLY=1 ./tt vectors_fill/*.csv
Longer fill runs ("Fill up to" setting):
  gcc -O2 -I../src fill_runs_test.c ../src/sc-timing.c -lm -o frt && ./frt
PNG writer (sample frames): round-trip checked against OpenCV during development.
Flow math:
  gcc -O2 -I../src flowmath_test.c ../src/sc-flowmath.c -lm -o ft && ./ft
GPU motion-check kernels (their math, run on the CPU, must match sc-flowmath.c exactly):
  gcc -O2 -I../src -I../src/kernels kernels_test.c ../src/sc-flowmath.c -lm -o kt && ./kt
  The kernels themselves (src/kernels/sc-kernels.cu) are built to PTX with
  src/kernels/gen-ptx.sh (clang with the NVPTX target, no CUDA toolkit) into src/sc-kernels-ptx.h.
