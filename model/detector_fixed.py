"""Bit-exact golden model of rtl/detector.v: threshold compare + refractory state machine.

Inputs per valid sample (from noise_est.v): y (signed WIDTH bits), est (unsigned WIDTH+F bits,
the median of |y| in 1/2^F counts) and ready.

    below = y * 2^F  <  -(M * est)        both sides in 1/2^F counts; strict: equal doesn't fire

States (on valid samples only; in_valid low changes nothing):
    WAIT_REARM  (reset)  ready and not below      -> IDLE
    IDLE                 not ready                -> WAIT_REARM
                         below                    -> REFRACTORY, spike = 1 for this sample
    REFRACTORY           ignores y; after 2^REFRACTORY_BITS samples -> WAIT_REARM

Why these rules (Phase 4 decisions):
  - one spike = one event: the dip lasts several samples and the filter makes it ring
  - refractory 32 samples (1.07 ms): kills the echoes, while hiding as few other neurons'
    spikes as possible (~r*T, ~6% at 60 spikes/s)
  - WAIT_REARM waits forever while y stays below: a long artifact gives no events at all
    (fail quiet: missing spikes is safer than inventing them if this drives stimulation)
  - ready = 0 keeps it in WAIT_REARM, so warm-up can't fire, nor can half a spike when ready rises

Run `python3 model/detector_fixed.py` for the worked example.
"""

WAIT_REARM, IDLE, REFRACTORY = 0, 1, 2
STATE_NAMES = {WAIT_REARM: "WAIT_REARM", IDLE: "IDLE", REFRACTORY: "REFRACTORY"}


class DetectorFixed:
    def __init__(self, width=16, frac_bits=8, m=6, refractory_bits=5):
        self.width, self.frac_bits, self.m = width, frac_bits, m
        self.n_refractory = 1 << refractory_bits
        self.reset()

    def reset(self):
        self.state = WAIT_REARM
        self.count = 0

    def below(self, y, est):
        return (y << self.frac_bits) < -(self.m * est)

    def step(self, y: int, est: int, ready: int) -> int:
        """One valid sample. Returns spike (0/1) as the RTL shows it after the clock edge."""
        lo, hi = -(1 << (self.width - 1)), (1 << (self.width - 1)) - 1
        assert lo <= y <= hi and 0 <= est < (1 << (self.width + self.frac_bits))
        below = self.below(y, est)
        spike = 0
        if self.state == WAIT_REARM:
            if ready and not below:
                self.state = IDLE
        elif self.state == IDLE:
            if not ready:
                self.state = WAIT_REARM
            elif below:
                spike = 1
                self.state = REFRACTORY
                self.count = 0
        else:  # REFRACTORY
            if self.count == self.n_refractory - 1:
                self.state = WAIT_REARM
            else:
                self.count += 1
        return spike


if __name__ == "__main__":
    print("Worked example: M=6, est=256 (median |y| = 1.0 count) -> threshold = -6 counts.")
    print("refractory_bits=2 -> 4 samples ignored after each spike.\n")
    d = DetectorFixed(m=6, refractory_bits=2)
    ys = [0, -10, -12, -8, -3, -9, -9, 0, -7, -20, -20, -20, -20, 0, -6, -7]
    print("  y   below  state before   spike")
    for y in ys:
        before = STATE_NAMES[d.state]
        s = d.step(y, 256, 1)
        print(f"{y:4d}   {int(d.below(y, 256))}     {before:12s}    {s}")
    print("\n- reset state is WAIT_REARM: the first 0 arms it")
    print("- -10 fires, then 4 samples are ignored even though they're below (REFRACTORY)")
    print("- the second -9 arrives in WAIT_REARM: still below, so no re-arm, no spike")
    print("- 0 re-arms, -7 fires; after the next refractory and re-arm, -6 does NOT fire")
    print("  (-6*256 equals -6*256: strict <), and -7 does")
