"""Bit-exact golden model of rtl/noise_est.v: a median tracker for the noise level.

Per valid sample x (signed, WIDTH bits):
    mag = |x|                                     0 .. 2^(WIDTH-1)   (|-32768| = 32768!)
    if (mag << F) > est:   est += 1               one LSB of est = 1/2^F count  (δ)
    elif est > 0:          est -= 1               never below 0
    ready = 1 once 2^WARMUP_BITS samples have been seen since reset (then stays 1)
    y = x                                         passed through, lined up with est

est settles at median(|x|) * 2^F. The threshold block (Phase 4) multiplies it by a constant M;
the noise level σ ≈ est / 2^F / 0.6745 is never computed on chip.

Width: est only goes up when est < mag << F, so est <= 2^(WIDTH-1) * 2^F = 2^(WIDTH-1+F).
That fits in WIDTH+F unsigned bits, so est can never overflow and needs no saturation.

Run `python3 model/noise_est_fixed.py` for the worked example.
"""


class NoiseEstFixed:
    def __init__(self, width=16, frac_bits=8, warmup_bits=14):
        self.width, self.frac_bits, self.warmup_bits = width, frac_bits, warmup_bits
        self.est_max = 1 << (width - 1 + frac_bits)       # proven bound, checked in step()
        self.reset()

    def reset(self):
        self.est = 0
        self.count = 0             # valid samples since reset, stops at 2^WARMUP_BITS
        self.ready = 0

    def step(self, x: int):
        """One valid sample. Returns (y, est, ready) as the RTL shows them after the clock edge."""
        lo, hi = -(1 << (self.width - 1)), (1 << (self.width - 1)) - 1
        assert lo <= x <= hi, f"x={x} doesn't fit in {self.width} bits"
        mag = abs(x)
        if (mag << self.frac_bits) > self.est:
            self.est += 1
        elif self.est > 0:
            self.est -= 1
        assert self.est <= self.est_max            # the no-overflow proof, checked every step
        if self.count < (1 << self.warmup_bits):
            self.count += 1
        self.ready = int(self.count == (1 << self.warmup_bits))
        return x, self.est, self.ready


if __name__ == "__main__":
    print("Worked example, F=0 (δ = 1 count), so est is plain counts:")
    m = NoiseEstFixed(frac_bits=0, warmup_bits=2)
    print("   x   |x|  est  ready")
    for x in [5, -5, 5, -5, 5, 5, 5, 0, 0]:
        _, est, ready = m.step(x)
        print(f"{x:4d} {abs(x):4d} {est:4d}   {ready}")
    print("est climbs to 5 = the median of |x|, then bobs 5 -> 4 -> 5 around it."
          "\nready rises on the 4th sample (warmup_bits=2 -> 2^2 samples).\n")
    m = NoiseEstFixed(frac_bits=8)
    for _ in range(3):
        m.step(-32768)
    print(f"F=8, three samples of -32768: est = {m.est} (each step is 1/256 of a count, "
          f"{m.est / 256:.4f} counts)")
