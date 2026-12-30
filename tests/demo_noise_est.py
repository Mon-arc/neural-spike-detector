"""Demo (not a pass/fail suite): rtl/noise_est.v on a recording whose noise doubles at 2 s.

Run from the project root:  make demo-noise
  - input: the 4 s recording from model/noise_explore.py (60 spikes/s, noise doubles at 2 s),
    after the bandpass (golden model, which the bandpass RTL matches bit for bit)
  - every output is still checked against model/noise_est_fixed.py
  - saves sim/noise_est_demo.npz for model/plot_noise_rtl.py
"""
import os

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from bandpass_fixed import LSB_UV, BandpassFixed
from design_bandpass import FS, sos
from noise_est_fixed import NoiseEstFixed
from noise_explore import make_signal

F = int(os.environ.get("NOISE_F", "8"))
WARMUP_BITS = int(os.environ.get("NOISE_WARMUP_BITS", "14"))
OUT = os.path.join(os.path.dirname(__file__), "..", "sim", "noise_est_demo.npz")


@cocotb.test()
async def demo(dut):
    period_ps = 2 * round(1e12 / FS / 2)                 # one sample per clock: sim time = real time
    cocotb.start_soon(Clock(dut.clk, period_ps, unit="ps").start())

    _, background_uv, raw_uv = make_signal()
    y_in = BandpassFixed(sos, 16, 24).run(np.round(raw_uv / LSB_UV).astype(int))
    model = NoiseEstFixed(16, F, WARMUP_BITS)
    expected = [model.step(int(v)) for v in y_in]

    dut.rst.value, dut.in_valid.value, dut.x.value = 1, 0, 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0

    got = []
    for i in range(len(y_in) + 2):
        dut.in_valid.value = int(i < len(y_in))
        dut.x.value = int(y_in[i]) if i < len(y_in) else 0
        await RisingEdge(dut.clk)
        await ReadOnly()
        if int(dut.out_valid.value):
            got.append((dut.y.value.to_signed(), dut.est.value.to_unsigned(), int(dut.ready.value)))
        await FallingEdge(dut.clk)

    assert got == expected, "RTL output differs from the golden model"
    y, est, ready = (np.array(c) for c in zip(*got))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, y=y, est=est, ready=ready, background_uv=background_uv, fs=FS,
             lsb_uv=LSB_UV, frac_bits=F)
    dut._log.info(f"{len(got)} samples, matches the golden model; saved {os.path.abspath(OUT)}")
