// Noise estimator: tracks median(|x|), which sets the spike threshold in Phase 4.
// Golden model: model/noise_est_fixed.py.  Test: make test-noise_est
//
// est holds the median with F fraction bits: est = 256 means 1.0 count when F = 8.
// Each sample nudges it by one LSB (δ = 1/2^F count):
//
//   mag = |x|
//   if (mag << F) > est   est <= est + 1
//   else if (est > 0)     est <= est - 1        (never below 0)
//
// Spec, on each rising clock edge:
//   rst high      -> est, the warm-up counter, ready, y and out_valid all go to 0
//   in_valid high -> update est as above, y <= x, out_valid <= 1,
//                    and count the sample for the warm-up
//   in_valid low  -> out_valid <= 0; everything else holds
//
//   ready: 0 after reset, and rises on the output of the 2^WARMUP_BITS-th valid sample
//   (sample 16 when WARMUP_BITS = 4). It then stays 1 until the next reset.
//   Phase 4 ignores the threshold while ready is 0.
//
// Fixed-point notes:
//   - |x| of a WIDTH-bit signed number can be as big as 2^(WIDTH-1). What is |-32768|,
//     and does it fit in a WIDTH-bit SIGNED number? In an unsigned one?
//   - est needs WIDTH+F bits, unsigned. It can never overflow: it only goes up while it's
//     below mag << F, which is at most 2^(WIDTH-1+F). So no saturation logic is needed.
//   - Compare like with like: both sides of `>` should be the same width and both unsigned.
//   - The warm-up counter only has to count to 2^WARMUP_BITS. How many bits does that take,
//     and what should it do once ready is 1?

`default_nettype none

module noise_est #(
    parameter integer WIDTH       = 16,
    parameter integer F           = 8,   // fraction bits in est (δ = 2^-F count)
    parameter integer WARMUP_BITS = 14   // ready after 2^14 = 16384 samples (~0.55 s)
) (
    input  wire                      clk,
    input  wire                      rst,
    input  wire                      in_valid,
    input  wire signed [  WIDTH-1:0] x,
    output reg                       out_valid,
    output reg signed  [  WIDTH-1:0] y,          // x, delayed to line up with est
    output reg         [WIDTH+F-1:0] est,        // median(|x|) * 2^F
    output reg                       ready
);

  wire is_neg = x[WIDTH-1] == 1;
  wire [WIDTH-1:0] abs_x = is_neg ? -x : x;

  wire above_est = (({abs_x, {F{1'b0}}}) > est);

  reg [WARMUP_BITS-1:0] warm_up_count;

  always @(posedge clk) begin
    if (rst) begin
      out_valid <= 1'b0;
      est <= 0;
      warm_up_count <= 0;
      ready <= 0;
      y <= 0;
    end else if (!in_valid) begin
      out_valid <= 1'b0;
    end else begin
      out_valid <= 1'b1;
      y <= x;
      if (above_est) begin
        est <= est + 1;
      end else if (est > 0) begin
        est <= est - 1;  // Never below 0.
      end
      if (warm_up_count == 2**(WARMUP_BITS)-1) begin
        ready <= 1'b1;
      end else begin
        warm_up_count <= warm_up_count + 1;
      end
    end
  end
endmodule

`default_nettype wire
