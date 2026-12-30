# neural-spike-detector

A spike detector for intracortical neural recordings, written in Verilog and verified against
bit-exact Python models. It runs at 30 kHz per channel. Everything runs on open-source tools.

Implanted electrode arrays record hundreds of channels at 30 kHz each, which is far more data
than an implant can transmit wirelessly. Detecting spikes on-chip means only the spike events
have to be sent, roughly 1000× less data.

```
samples ─► [bandpass 300–3000 Hz] ─► [noise estimator] ─► [threshold] ─► [refractory FSM] ─► spike events
               done ✅                 done ✅              planned         planned
```

![RTL bandpass on a simulated recording](docs/img/bandpass_rtl.png)

## Status

| Block | RTL | Result |
|---|---|---|
| Bandpass filter (`rtl/bandpass.v`, `rtl/biquad.v`) | ✅ | 4th-order IIR made of two Direct Form I biquads, with Q2.14 coefficients and 24-bit feedback. Matches an ideal floating-point filter within **0.08 µV RMS**. |
| Noise estimator (`rtl/noise_est.v`) | ✅ | Median tracker for σ: one register, steps of 1/256 count. Spikes inflate the standard deviation by +141% on a busy channel; the median, by +16%. Warm-up flag mutes the detector for the first 0.55 s. 349 cells, no multipliers. |
| Threshold + refractory FSM | | Planned |
| Scoring on labelled recordings, multichannel | | Planned |

**Design note: the 24-bit feedback.** A word-length study (`make fixed`) found that 16-bit
feedback creates a *deadband*: after the input goes quiet, the output stays stuck at −18 µV
instead of returning to 0. Widening the feedback to 24 bits fixes it, and reduces rounding error
25×, for 12% more logic. A test (`t9_zero_input_settles`) checks this in the RTL.

**Noise estimator on a recording whose noise doubles at 2 s** (`make demo-noise`):

![RTL noise estimator tracking a noise step](docs/img/noise_est_rtl.png)

## How it's verified

Each RTL module has a bit-exact Python golden model (`model/`). A cocotb test (`tests/`)
compares the RTL against that model on **every clock cycle**. The tests cover worked examples,
full-scale inputs, latency and stalls, and 10k-cycle randomized runs with random input gaps
and resets. All RTL also passes `verilator -Wall`.

## Quick start

Requires Docker. The tools come from the
[IIC-OSIC-TOOLS](https://github.com/iic-jku/IIC-OSIC-TOOLS) image (Icarus Verilog, cocotb,
Verilator, Yosys, GTKWave).

```sh
make up              # start the tools container (once per boot)
make test            # run all cocotb tests: RTL vs golden model
make lint            # Verilator -Wall on all RTL
make synth-bandpass  # Yosys synthesis + resource count
make demo-bandpass   # run a simulated recording through the RTL, plot to docs/img/
make wave-bandpass   # view that run in GTKWave
make demo-noise      # the noise estimator RTL on a noise-step recording, plotted
```

`make test-<module>` and `make synth-<module>` work for any module in `rtl/`.

## Layout

| Folder | Contents |
|---|---|
| `rtl/` | Synthesizable Verilog, with no vendor-specific code |
| `model/` | Python: filter design, fixed-point golden models, analysis plots |
| `tests/` | cocotb testbenches |
| `docs/` | Plots and GTKWave layouts |
| `tb/`, `rtl/lif_neuron.v`, `rtl/moving_avg2.v` | Early warm-up modules (a leaky integrate-and-fire neuron and a 2-tap average), kept as small examples |
