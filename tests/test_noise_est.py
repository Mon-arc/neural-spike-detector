"""Self-checking cocotb tests: rtl/noise_est.v must match model/noise_est_fixed.py.

Run from the project root:  make test-noise_est
It builds 4 configurations: F (fraction bits) = 0 and 8, WARMUP_BITS = 4 and 14.
F=0 makes est plain counts, so the worked examples are easy to read; WARMUP_BITS=4 makes
the warm-up only 16 samples long, so the tests can see ready rise quickly.

Same scoreboard as test_bandpass.py: every valid input queues the model's answer, every
out_valid pops one and compares y, est and ready. While out_valid is 0, the outputs must hold.
"""
import os
import random
from collections import deque

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from bandpass_fixed import LSB_UV, BandpassFixed
from design_bandpass import make_test_signal, sos
from noise_est_fixed import NoiseEstFixed

WIDTH = 16
LATENCY = 1
F = int(os.environ.get("NOISE_F", "8"))
WARMUP_BITS = int(os.environ.get("NOISE_WARMUP_BITS", "14"))
N_WARMUP = 1 << WARMUP_BITS
X_MIN, X_MAX = -(1 << (WIDTH - 1)), (1 << (WIDTH - 1)) - 1
CFG = f"[F={F}, WARMUP_BITS={WARMUP_BITS}]"


class Checker:
    def __init__(self, dut):
        self.dut = dut
        self.model = NoiseEstFixed(WIDTH, F, WARMUP_BITS)
        self.expected = deque()
        self.outputs = []             # (y, est, ready) for every out_valid, in order
        self.last = (0, 0, 0)         # what the outputs must hold at while out_valid is 0
        self.cycle = 0

    def read(self):
        d = self.dut
        vals = {"out_valid": d.out_valid.value, "y": d.y.value, "est": d.est.value,
                "ready": d.ready.value}
        bad = {k: str(v) for k, v in vals.items() if not v.is_resolvable}
        assert not bad, f"{CFG} cycle {self.cycle}: outputs contain X/Z: {bad}"
        return (int(vals["out_valid"]),
                (vals["y"].to_signed(), vals["est"].to_unsigned(), int(vals["ready"])))

    async def step(self, x=0, in_valid=1, rst=0):
        d = self.dut
        d.x.value, d.in_valid.value, d.rst.value = int(x), in_valid, rst
        if rst:
            self.model.reset()
            self.expected.clear()
            self.last = (0, 0, 0)
        elif in_valid:
            self.expected.append(self.model.step(int(x)))
        await RisingEdge(d.clk)
        await ReadOnly()
        ov, got = self.read()
        if ov:
            assert self.expected, f"{CFG} cycle {self.cycle}: out_valid=1 but no input is due"
            exp = self.expected.popleft()
            assert got == exp, (f"{CFG} output #{len(self.outputs)} (cycle {self.cycle}): "
                                f"RTL (y, est, ready) = {got}, model = {exp}")
            self.outputs.append(got)
            self.last = got
        elif not rst:
            assert got == self.last, (f"{CFG} cycle {self.cycle}: in_valid was 0, so outputs "
                                      f"must hold at {self.last}, got {got}")
        else:
            assert got == (0, 0, 0), f"{CFG} reset: (y, est, ready) should be 0, got {got}"
        self.cycle += 1
        await FallingEdge(d.clk)

    async def run(self, xs, gap=0):
        for x in xs:
            await self.step(x)
            for _ in range(gap):
                await self.step(0, in_valid=0)

    async def flush(self):
        for _ in range(LATENCY + 2):
            await self.step(0, in_valid=0)
        assert not self.expected, f"{len(self.expected)} samples went in but never came out"

    def ests(self):
        return [e for _, e, _ in self.outputs]


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value, dut.in_valid.value, dut.x.value = 1, 0, 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    return Checker(dut)


@cocotb.test()
async def t1_reset_values(dut):
    """After reset: out_valid, y, est and ready are all 0."""
    chk = await setup(dut)
    await ReadOnly()
    assert chk.read() == (0, (0, 0, 0)), f"{CFG} after reset: {chk.read()}"


@cocotb.test()
async def t2_worked_example(dut):
    """|x| = 5 every sample: est climbs one LSB per sample, then bobs around 5 << F."""
    chk = await setup(dut)
    await chk.run([5, -5, 5, -5, 5, 5, 5])
    await chk.flush()
    if F == 0:
        assert chk.ests() == [1, 2, 3, 4, 5, 4, 5], (
            f"{CFG} est = {chk.ests()}, expected [1, 2, 3, 4, 5, 4, 5]. At est=5, |x|=5 is "
            "NOT greater, so est steps down; then 5 > 4 steps it back up")


@cocotb.test()
async def t3_latency_and_passthrough(dut):
    """out_valid rises 1 cycle after the input, for 1 cycle, with y = that input."""
    chk = await setup(dut)
    await chk.step(-1234)
    seen = [int(dut.out_valid.value)]
    for _ in range(4):
        await chk.step(0, in_valid=0)
        seen.append(int(dut.out_valid.value))
    assert seen == [1, 0, 0, 0, 0], f"{CFG} out_valid after edges 1..5 = {seen}"
    assert chk.outputs[0][0] == -1234, f"{CFG} y should pass x through, got {chk.outputs[0][0]}"


@cocotb.test()
async def t4_most_negative_input(dut):
    """x = -32768 means |x| = 32768, the biggest magnitude, so est must climb every sample.
    (In 16-bit signed, -(-32768) wraps back to -32768.)"""
    chk = await setup(dut)
    await chk.run([X_MIN] * 50)
    await chk.flush()
    assert chk.ests()[-1] == 50, (f"{CFG} after 50 samples of -32768, est = {chk.ests()[-1]}, "
                                  "expected 50. How big is |-32768|, and does it fit your |x|?")


@cocotb.test()
async def t5_floor_at_zero(dut):
    """Zeros from reset: est must stay 0, never wrap around to all ones."""
    chk = await setup(dut)
    await chk.run([3, 3] + [0] * 10)
    await chk.flush()
    assert chk.ests()[-1] == 0, f"{CFG} est after only zeros = {chk.ests()[-1]}, expected 0"


@cocotb.test()
async def t6_gaps_hold(dut):
    """At a realistic rate (in_valid 1 cycle in 8): everything holds between samples."""
    chk = await setup(dut)
    await chk.run([random.Random(1).randint(-500, 500) for _ in range(300)], gap=7)
    await chk.flush()


@cocotb.test()
async def t7_warmup(dut):
    """ready rises on exactly the 2^WARMUP_BITS-th sample, stays high, and reset clears it."""
    chk = await setup(dut)
    await chk.run([100] * (N_WARMUP + 5), gap=1 if N_WARMUP <= 16 else 0)
    await chk.flush()
    ready = [r for _, _, r in chk.outputs]
    first = ready.index(1) + 1 if 1 in ready else None
    assert first == N_WARMUP, f"{CFG} ready first rose on sample {first}, expected {N_WARMUP}"
    assert all(ready[N_WARMUP - 1:]), f"{CFG} ready dropped again after rising"
    await chk.step(rst=1)
    await chk.run([100] * 3)
    assert not any(r for _, _, r in chk.outputs[-3:]), f"{CFG} ready must restart after reset"


@cocotb.test()
async def t8_ceiling(dut):
    """F=0 only: full-scale input drives est to its maximum, 2^15, without wrapping."""
    if F != 0:
        dut._log.info(f"{CFG} skipped: reaching the top would take 2^{15 + F} samples")
        return
    chk = await setup(dut)
    await chk.run([X_MIN] * ((1 << 15) + 20))        # |x| = 32768, the largest magnitude
    await chk.flush()
    top = max(chk.ests())
    assert top == 1 << 15, f"{CFG} est peaked at {top}, expected {1 << 15}"


@cocotb.test()
async def t9_random_vs_model(dut):
    """10k random cycles: extremes, random gaps in in_valid, occasional resets."""
    rng = random.Random(11)
    chk = await setup(dut)
    for _ in range(10_000):
        r = rng.random()
        if r < 0.1:
            x = rng.choice([X_MIN, X_MAX, 0, -1, 1])
        elif r < 0.6:
            x = rng.randint(-200, 200)
        else:
            x = rng.randint(X_MIN, X_MAX)
        await chk.step(x, in_valid=int(rng.random() < 0.7), rst=int(rng.random() < 0.002))
    await chk.flush()


@cocotb.test()
async def t10_on_bandpass_output(dut):
    """The real use: the bandpass output of the fake recording (0.2 s) fed straight in."""
    chk = await setup(dut)
    _, x_uv, _ = make_test_signal(seconds=0.2, seed=1)
    y = BandpassFixed(sos, 16, 24).run(np.round(x_uv / LSB_UV).astype(int))
    await chk.run([int(v) for v in y])
    await chk.flush()
    dut._log.info(f"{CFG} est after 0.2 s = {chk.ests()[-1]} = {chk.ests()[-1] / (1 << F):.2f} counts")
