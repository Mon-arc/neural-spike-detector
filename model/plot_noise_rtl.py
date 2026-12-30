"""Plot what rtl/noise_est.v did on the noise-step recording (data from `make demo-noise`).

Writes docs/img/noise_est_rtl.png:
  (a) the filtered signal with the threshold the RTL's estimate implies (−M·est), muted
      while ready = 0
  (b) the RTL's σ estimate (est / 2^F / 0.6745) against the true background σ
  (c) zoom on the noise jump at 2 s
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from design_bandpass import sos
from noise_explore import JUMP_AT, MEDIAN_TO_SIGMA

M = 6          # threshold = M·median(|y|) = (M·0.6745)·σ ≈ 4.05σ; 6 = (est<<2)+(est<<1) in hardware

HERE = os.path.dirname(__file__)
d = np.load(os.path.join(HERE, "..", "sim", "noise_est_demo.npz"))
fs, lsb, frac = float(d["fs"]), float(d["lsb_uv"]), int(d["frac_bits"])
y, est, ready = d["y"], d["est"], d["ready"].astype(bool)
t = np.arange(len(y)) / fs
median = est / (1 << frac)                              # counts
sigma_est = median / MEDIAN_TO_SIGMA
bg = signal.sosfilt(sos, d["background_uv"] / lsb)       # filtered background, no spikes
j = int(JUMP_AT * fs)
true = np.where(np.arange(len(y)) < j, bg[j // 2:j].std(), bg[j + j // 2:].std())
thr = -M * median

t_ready = t[np.argmax(ready)]
crossings = (y < thr) & ~np.roll(y < thr, 1)            # samples where y first dips below
hot_rate = crossings[t < 0.1].sum() / 0.1               # first 100 ms: est still near 0
calm_rate = crossings[(t > 1.0) & (t < JUMP_AT)].sum() / (JUMP_AT - 1.0)
settled = sigma_est[int(1.5 * fs):j].mean()
late = sigma_est[-int(0.5 * fs):].mean()
after = np.nonzero(np.abs(sigma_est[j:] - late) <= 0.1 * late)[0]
resettle_ms = after[0] / fs * 1e3 if len(after) else float("nan")

print(f"ready rose at {t_ready * 1e3:.0f} ms (2^14 samples)")
print(f"threshold crossings: {hot_rate:,.0f}/s in the first 100 ms (muted by ready=0), "
      f"{calm_rate:,.0f}/s once settled (the recording has 60 spikes/s)")
print(f"σ estimate: {settled:.1f} counts vs true {true[0]:.1f} ({settled / true[0] - 1:+.0%}), "
      f"after the jump {late:.1f} vs {true[-1]:.1f} ({late / true[-1] - 1:+.0%})")
print(f"re-settled within 10% of its new level {resettle_ms:.0f} ms after the jump")

fig, ax = plt.subplots(3, 1, figsize=(10, 11), constrained_layout=True)

ax[0].plot(t, y * lsb, lw=0.3, color="gray", label="bandpass output")
ax[0].plot(t[ready], thr[ready] * lsb, ".", ms=0.5, color="red")
ax[0].plot([], [], color="red", label=f"threshold = −{M}·est (≈ −{M * MEDIAN_TO_SIGMA:.2f}σ)")
ax[0].axvspan(0, t_ready, color="orange", alpha=0.2,
              label=f"warm-up, ready = 0: muted ({hot_rate:,.0f} crossings/s in the first 100 ms, "
                    f"vs {calm_rate:.0f}/s settled)")
ax[0].set(xlabel="time (s)", ylabel="µV", ylim=(-200, 160),
          title=f"(a) noise_est.v on a busy electrode: noise doubles at {JUMP_AT:.0f} s, "
                "the threshold follows")
ax[0].legend(loc="lower right", fontsize=8)

ax[1].plot(t, sigma_est * lsb, lw=1, label="RTL estimate: est / 2^8 / 0.6745")
ax[1].plot(t, true * lsb, "k--", lw=1.2, label="true background σ (spikes excluded)")
ax[1].axvspan(0, t_ready, color="orange", alpha=0.2, label="warm-up (ready = 0)")
ax[1].set(xlabel="time (s)", ylabel="σ (µV)", ylim=(0, 1.6 * true.max() * lsb),
          title=f"(b) Estimate vs truth: {settled / true[0] - 1:+.0%} before the jump, "
                f"{late / true[-1] - 1:+.0%} after (spikes bias it up; M absorbs it)")
ax[1].legend(loc="upper left", fontsize=8)

z = slice(j - int(0.3 * fs), j + int(0.9 * fs))
ax[2].plot(t[z], sigma_est[z] * lsb, lw=1, label="RTL estimate")
ax[2].plot(t[z], true[z] * lsb, "k--", lw=1.2, label="true σ")
ax[2].set(xlabel="time (s)", ylabel="σ (µV)",
          title=f"(c) Zoom on the jump: back within 10% of its new level after {resettle_ms:.0f} ms")
ax[2].legend(loc="upper left", fontsize=8)

out = os.path.join(HERE, "..", "docs", "img", "noise_est_rtl.png")
fig.savefig(out, dpi=110)
print(f"wrote {out}")
