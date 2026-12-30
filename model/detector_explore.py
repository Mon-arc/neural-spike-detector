"""Phase 4 exploration: what does the threshold + refractory detector need to handle?

Run inside the container:  make detect
Uses a 4 s recording with KNOWN spike times (30 spikes/s, amplitudes 0.5-1.5x, so some are
close to the threshold), through the fixed-point bandpass and noise estimator. Then counts,
for different refractory lengths and with/without re-arming:
  hits        true spikes that got exactly one or more detections near them
  duplicates  extra detections of a spike that was already detected (double counting)
  false       detections with no true spike nearby (noise crossing the threshold)
"""
import numpy as np

from bandpass_fixed import LSB_UV, BandpassFixed
from design_bandpass import FS, sos
from noise_est_fixed import NoiseEstFixed

SECONDS, RATE, SEED = 4.0, 30, 5
F, WARMUP_BITS = 8, 14
MATCH = int(0.0015 * FS)          # a detection counts for a spike if within 1.5 ms after its start


def make_signal():
    rng = np.random.default_rng(SEED)
    n = int(SECONDS * FS)
    t = np.arange(n) / FS
    x = 120 * np.sin(2 * np.pi * 10 * t) + 80 * np.sin(2 * np.pi * 80 * t) + 10 * rng.standard_normal(n)
    st = np.arange(int(0.0015 * FS)) / FS
    template = (-100 * np.exp(-((st - 0.0003) / 0.0001) ** 2)
                + 35 * np.exp(-((st - 0.0007) / 0.0002) ** 2))
    # spikes at least 3 ms apart, none in the first second (warm-up)
    idx = np.sort(rng.choice(np.arange(FS, n - len(st), int(0.003 * FS)), int(RATE * (SECONDS - 1)),
                             replace=False))
    for i in idx:
        x[i:i + len(st)] += template * rng.uniform(0.5, 1.5)
    return np.round(x / LSB_UV).astype(int), idx


def detect(y, est, ready, m, refractory, rearm):
    """Fires when y dips below -m*est/2^F, then ignores refractory samples.
    rearm: after the refractory period, also wait until y is back above the threshold."""
    events, wait, armed = [], 0, True
    for i in range(len(y)):
        below = (y[i] << F) < -m * est[i]            # both sides in 256ths of a count
        if wait > 0:
            wait -= 1
        elif not armed:
            armed = not below
        elif below and ready[i]:
            events.append(i)
            wait = refractory
            armed = not rearm
    return np.array(events, dtype=int)


def score(events, idx):
    hit_spike = np.zeros(len(idx), dtype=int)
    false = 0
    for e in events:
        k = np.searchsorted(idx, e, side="right") - 1      # latest spike starting before e
        if k >= 0 and e - idx[k] <= MATCH:
            hit_spike[k] += 1
        else:
            false += 1
    hits = int((hit_spike > 0).sum())
    dups = int((hit_spike - 1).clip(min=0).sum())
    return hits, dups, false


def main():
    x, idx = make_signal()
    y = BandpassFixed(sos, 16, 24).run(x)
    ne = NoiseEstFixed(16, F, WARMUP_BITS)
    out = [ne.step(int(v)) for v in y]
    est = [e for _, e, _ in out]
    ready = [r for _, _, r in out]
    dur = SECONDS - 1
    print(f"{len(idx)} true spikes in {dur:.0f} s after warm-up ({RATE}/s), threshold = -M*est, M = 6\n")
    print("refractory          re-arm   hits         duplicates   false alarms/s")
    for r in [0, 8, 16, 30, 64]:
        for rearm in ([False, True] if r in (0, 30) else [False]):
            h, d, f = score(detect(y, est, ready, 6, r, rearm), idx)
            label = f"{r:3d} samples ({r / FS * 1e3:4.2f} ms)"
            print(f"{label:20s} {'yes' if rearm else 'no ':6s}  {h:3d}/{len(idx)} ({h / len(idx):4.0%})"
                  f"   {d:5d}        {f / dur:6.1f}")
    print("\nM (threshold = M x median|y|), refractory 30 samples:")
    print("  M   ≈ k·σ    hits         false alarms/s")
    for m in [4, 5, 6, 7, 8]:
        h, d, f = score(detect(y, est, ready, m, 30, False), idx)
        print(f"  {m}   {m * 0.6745:4.2f}σ   {h:3d}/{len(idx)} ({h / len(idx):4.0%})   {f / dur:6.1f}")


if __name__ == "__main__":
    main()
