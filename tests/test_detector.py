"""Self-checking cocotb tests: rtl/detector.v must match model/detector_fixed.py.

Run from the project root:  make test-detector
It builds 4 configurations: M = 5 and 6, REFRACTORY_BITS = 2 (4 samples, easy to read) and
5 (32 samples, the design). M = 5 catches a threshold hard-coded to 6.

Same scoreboard as the other tests: each valid input queues the model's spike, each out_valid
pops one and compares. While out_valid is 0, spike must be 0 too (it's a one-sample pulse).
"""
import os
import random
from collections import deque

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from bandpass_fixed import BandpassFixed
from design_bandpass import sos
from detector_explore import make_signal, score
from detector_fixed import DetectorFixed
from noise_est_fixed import NoiseEstFixed

WIDTH, F = 16, 8
LATENCY = 1
M = int(os.environ.get("DET_M", "6"))
REFRACTORY_BITS = int(os.environ.get("DET_REFRACTORY_BITS", "5"))
N_REF = 1 << REFRACTORY_BITS
Y_MIN, Y_MAX = -(1 << (WIDTH - 1)), (1 << (WIDTH - 1)) - 1
EST_MAX = (1 << (WIDTH + F)) - 1
CFG = f"[M={M}, REFRACTORY_BITS={REFRACTORY_BITS}]"
ONE = 1 << F                      # est for a median of 1.0 count: threshold = -M counts


class Checker:
    def __init__(self, dut):
        self.dut = dut
        self.model = DetectorFixed(WIDTH, F, M, REFRACTORY_BITS)
        self.expected = deque()
        self.spikes = []              # spike for every out_valid, in order
        self.cycle = 0

    async def step(self, y=0, est=ONE, ready=1, in_valid=1, rst=0):
        d = self.dut
        d.y.value, d.est.value, d.ready.value = int(y), int(est), int(ready)
        d.in_valid.value, d.rst.value = in_valid, rst
        if rst:
            self.model.reset()
            self.expected.clear()
        elif in_valid:
            self.expected.append(self.model.step(int(y), int(est), int(ready)))
        await RisingEdge(d.clk)
        await ReadOnly()
        ov, sp = d.out_valid.value, d.spike.value
        assert ov.is_resolvable and sp.is_resolvable, (
            f"{CFG} cycle {self.cycle}: outputs contain X/Z: out_valid={ov} spike={sp}")
        if int(ov):
            assert self.expected, f"{CFG} cycle {self.cycle}: out_valid=1 but no input is due"
            exp = self.expected.popleft()
            assert int(sp) == exp, (f"{CFG} sample #{len(self.spikes)} (cycle {self.cycle}, "
                                    f"y={int(y)}, est={int(est)}, ready={int(ready)}): "
                                    f"RTL spike={int(sp)}, model spike={exp}")
            self.spikes.append(int(sp))
        else:
            assert int(sp) == 0, f"{CFG} cycle {self.cycle}: spike=1 while out_valid=0"
        self.cycle += 1
        await FallingEdge(d.clk)

    async def run(self, ys, est=ONE, ready=1, gap=0):
        for y in ys:
            await self.step(y, est, ready)
            for _ in range(gap):
                await self.step(0, est, ready, in_valid=0)

    async def flush(self):
        for _ in range(LATENCY + 2):
            await self.step(in_valid=0)
        assert not self.expected, f"{len(self.expected)} samples went in but never came out"

    def fired_at(self):
        return [i for i, s in enumerate(self.spikes) if s]


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value, dut.in_valid.value = 1, 0
    dut.y.value, dut.est.value, dut.ready.value = 0, 0, 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    return Checker(dut)


@cocotb.test()
async def t1_reset_values(dut):
    """After reset: out_valid = 0, spike = 0."""
    await setup(dut)
    await ReadOnly()
    ov, sp = dut.out_valid.value, dut.spike.value
    assert ov.is_resolvable and sp.is_resolvable, f"{CFG} X/Z after reset: {ov} {sp}"
    assert (int(ov), int(sp)) == (0, 0), f"{CFG} after reset out_valid={ov} spike={sp}"


@cocotb.test()
async def t2_worked_example(dut):
    """The example from model/detector_fixed.py (threshold = -M counts)."""
    chk = await setup(dut)
    t = -M
    await chk.run([0, t - 4, t - 6, t - 2, t + 3, t - 3, t - 3, 0, t - 1,
                   t - 14, t - 14, t - 14, t - 14, 0, t, t - 1])
    await chk.flush()
    if REFRACTORY_BITS == 2:
        assert chk.fired_at() == [1, 8, 15], (
            f"{CFG} fired on samples {chk.fired_at()}, expected [1, 8, 15]. "
            "Run `python3 model/detector_fixed.py` for the step-by-step table")


@cocotb.test()
async def t3_latency_one_cycle_pulse(dut):
    """Arm, then one dip: spike comes 1 cycle after the dip, for exactly 1 cycle."""
    chk = await setup(dut)
    await chk.step(0)                          # re-arm (reset state is WAIT_REARM)
    await chk.step(-10 * M)                    # the dip
    seen = [int(dut.spike.value)]
    for _ in range(4):
        await chk.step(in_valid=0)
        seen.append(int(dut.spike.value))
    assert seen == [1, 0, 0, 0, 0], f"{CFG} spike after edges 1..5 = {seen}, expected [1,0,0,0,0]"


@cocotb.test()
async def t4_reset_state_needs_rearm(dut):
    """Straight out of reset, a dip must NOT fire: the FSM starts in WAIT_REARM."""
    chk = await setup(dut)
    await chk.run([-10 * M] * 5 + [0] + [-10 * M])
    await chk.flush()
    assert chk.fired_at() == [6], (f"{CFG} fired on {chk.fired_at()}, expected only [6]: the dips "
                                   "before the first 0 come before it has re-armed")


@cocotb.test()
async def t5_ready_low_never_fires(dut):
    """Warm-up (ready = 0): nothing fires. When ready rises mid-dip, wait for a re-arm."""
    chk = await setup(dut)
    await chk.run([0, -10 * M, 0, -10 * M], ready=0)
    await chk.run([-10 * M, -10 * M, 0, -10 * M], ready=1)
    await chk.flush()
    assert chk.fired_at() == [7], f"{CFG} fired on {chk.fired_at()}, expected only [7]"


@cocotb.test()
async def t6_ready_drop_disarms(dut):
    """If ready drops while IDLE, go back to WAIT_REARM (and need a re-arm later)."""
    chk = await setup(dut)
    await chk.step(0)                                       # -> IDLE
    await chk.step(0, ready=0)                              # ready drops -> WAIT_REARM
    await chk.step(-10 * M, ready=1)                        # below: must not fire
    await chk.run([0, -10 * M])                             # re-arm, fire
    await chk.flush()
    assert chk.fired_at() == [4], f"{CFG} fired on {chk.fired_at()}, expected only [4]"


@cocotb.test()
async def t7_refractory_length_exact(dut):
    """After a spike, exactly 2^REFRACTORY_BITS samples are ignored, then a re-arm is needed.
    Dip at sample k; samples k+1..k+N ignored; k+N+1 can re-arm; k+N+2 is the first that can fire."""
    chk = await setup(dut)
    dip = -10 * M
    await chk.run([0, dip] + [dip] * N_REF + [0, dip])      # fires at 1 and at N+3
    await chk.run([0] * (N_REF + 2))
    await chk.run([dip] + [0] * (N_REF - 1) + [dip])        # 2nd dip still inside refractory
    await chk.flush()
    a, b = 1, N_REF + 3
    c = 2 + N_REF + 2 + N_REF + 2
    assert chk.fired_at() == [a, b, c], (
        f"{CFG} fired on {chk.fired_at()}, expected {[a, b, c]}. Is the refractory period "
        f"exactly {N_REF} samples (not {N_REF - 1} or {N_REF + 1})?")


@cocotb.test()
async def t8_artifact_fails_quiet(dut):
    """A long artifact holds y below the threshold for 50 ms: exactly one spike, not a train."""
    chk = await setup(dut)
    await chk.run([0] + [-30 * M] * 1500 + [0] * 5 + [-10 * M])
    await chk.flush()
    assert chk.fired_at() == [1, 1506], (
        f"{CFG} fired on {chk.fired_at()[:8]}{'...' if len(chk.fired_at()) > 8 else ''} "
        f"({len(chk.fired_at())} spikes), expected [1, 1506]: the FSM must wait in WAIT_REARM "
        "for as long as y stays below")


@cocotb.test()
async def t9_threshold_boundary(dut):
    """Equal to the threshold does NOT fire (strict <); one count lower does. Also est = 0."""
    chk = await setup(dut)
    for est in [ONE, 3 * ONE + 17, 1000 * ONE]:
        thr = -(M * est) / ONE                              # threshold in counts (may be fractional)
        at = int(np.ceil(thr))                              # smallest y not below the threshold
        await chk.run([0, at, at - 1] + [0] * (N_REF + 2), est=est)
    await chk.run([0, -1, ] + [0] * (N_REF + 2), est=0)     # est = 0: threshold is 0, -1 is below
    await chk.run([0, 0, 1], est=0)                         # 0 is not below 0
    await chk.flush()


@cocotb.test()
async def t10_gaps_count_valid_samples(dut):
    """in_valid high only 1 cycle in 8: the refractory counter counts samples, not clocks."""
    chk = await setup(dut)
    dip = -10 * M
    await chk.run(([0, dip] + [0] * (N_REF + 3)) * 6, gap=7)
    await chk.flush()


@cocotb.test()
async def t11_extremes(dut):
    """Full-scale y against the biggest and smallest est: the compare must not overflow."""
    chk = await setup(dut)
    for est in [EST_MAX, 1 << (WIDTH - 1 + F), 1, 0]:
        await chk.run([0, Y_MIN, Y_MAX, Y_MIN] + [0] * (N_REF + 2), est=est)
    await chk.flush()


@cocotb.test()
async def t12_random_vs_model(dut):
    """10k random cycles: random y/est/ready (often near the threshold), gaps, resets."""
    rng = random.Random(23)
    chk = await setup(dut)
    for _ in range(10_000):
        r = rng.random()
        est = rng.choice([0, 1, EST_MAX, rng.randint(0, EST_MAX), rng.randint(0, 50 * ONE)])
        if r < 0.1:
            y = rng.choice([Y_MIN, Y_MAX, 0, -1, 1])
        elif r < 0.7:
            y = int(-M * est / ONE) + rng.randint(-3, 3)    # near the threshold
            y = max(Y_MIN, min(Y_MAX, y))
        else:
            y = rng.randint(Y_MIN, Y_MAX)
        await chk.step(y, est, ready=int(rng.random() < 0.9),
                       in_valid=int(rng.random() < 0.7), rst=int(rng.random() < 0.002))
    await chk.flush()


@cocotb.test()
async def t13_on_recording(dut):
    """The real use: bandpass -> noise estimator (golden models) -> this detector, on the 4 s
    recording with known spike times from model/detector_explore.py."""
    chk = await setup(dut)
    x, idx = make_signal()
    y = BandpassFixed(sos, 16, 24).run(x)
    ne = NoiseEstFixed(WIDTH, F, 14)
    for v in y:
        _, est, ready = ne.step(int(v))
        await chk.step(int(v), est, ready)
    await chk.flush()
    hits, dups, false = score(np.array(chk.fired_at()), idx)
    dut._log.info(f"{CFG} {hits}/{len(idx)} spikes found, {dups} duplicates, {false} false alarms")
