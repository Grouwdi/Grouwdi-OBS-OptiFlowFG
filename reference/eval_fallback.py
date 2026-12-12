# Copyright (C) 2026 Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
# Part of Grouwdi-OBS-OptiFlowFG. GPL-2.0-or-later, see LICENSE.
"""Motion fallback check on real sample frames (from the dev "Save sample frames" button).

Usage: python3 eval_fallback.py <samples folder> <set prefix> x0 x1 y0 y1
Recomputes flow with OpenCV DIS (not NVIDIA's, but it fails the same way on glowing
motion-blur trails), renders the in-between frame with the shader's math with and
without the motion fallback, and writes a side-by-side crop: plugin output | no
fallback | fallback. Also prints where the fallback engages. Used to tune the
fallback thresholds (3..10 source px at 2560 wide) on lightsaber swings."""
import sys, numpy as np, cv2
import ref_smoother as R

def warp(img, f):
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)

def enc(c): return np.power(np.maximum(c, 0), 1 / 2.2)

def render(i0, i1, F01, F10, a, fallback):
    I0 = (i0.astype(np.float32) / 255) ** 2.2; I1 = (i1.astype(np.float32) / 255) ** 2.2
    fa0 = -(1 - a) * a * F01 + a * a * F10; fa1 = (1 - a) ** 2 * F01 - a * (1 - a) * F10
    w0 = warp(I0, fa0); w1 = warp(I1, fa1)
    ew = np.abs(enc(w0) - enc(w1)).mean(2); ez = np.abs(enc(I0) - enc(I1)).mean(2)
    ks = ss(0, 0.04, ew - ez)[..., None]
    still = (1 - a) * I0 + a * I1
    out = (1 - a) * w0 + a * w1
    bad = np.zeros(ew.shape, np.float32)
    if fallback:
        g01 = warp(F01, fa0); r0 = warp(F10, fa0 + g01)
        g10 = warp(F10, fa1); r1 = warp(F01, fa1 + g10)
        e = np.maximum(np.hypot(*(g01 + r0).transpose(2, 0, 1)), np.hypot(*(g10 + r1).transpose(2, 0, 1)))
        scale = i0.shape[1] / 2560.0
        bad = ss(3 * scale, 10 * scale, e)
        out = out * (1 - bad[..., None]) + still * bad[..., None]
    out = out * (1 - ks) + still * ks
    return np.clip(enc(out) * 255, 0, 255).astype(np.uint8), bad

if __name__ == "__main__":
    folder, st = sys.argv[1], sys.argv[2]
    x0, x1, y0, y1 = map(int, sys.argv[3:7])
    a_, g, b_ = [cv2.imread(f"{folder}/{st}_{n}.png") for n in ("1-real-before", "2-generated", "3-real-after")]
    s0, s1 = R.gray_small(a_), R.gray_small(b_)
    sx = a_.shape[1] / s0.shape[1]
    up = lambda f: cv2.resize(f, (a_.shape[1], a_.shape[0]), interpolation=cv2.INTER_LINEAR) * sx
    F01, F10 = up(R.flow(s0, s1)), up(R.flow(s1, s0))
    plain, _ = render(a_, b_, F01, F10, 0.5, False)
    fb, bad = render(a_, b_, F01, F10, 0.5, True)
    print(f"fallback above 50% on {100 * (bad > 0.5).mean():.2f}% of the frame")
    cv2.imwrite(f"{st}_fallback.jpg", np.hstack([x[y0:y1, x0:x1] for x in (g, plain, fb)]))
