// Spike detector: threshold compare + refractory state machine.
// Golden model: model/detector_fixed.py.  Test: make test-detector
//
// Inputs come straight from noise_est.v: y (the filtered sample), est (median of |y| in
// 1/2^F counts) and ready. Output: spike = 1 for exactly one sample per detected spike.
//
//   below = y * 2^F  <  -(M * est)      both sides in 1/2^F counts; strict < (equal: no)
//
// States (they only change on valid samples):
//   WAIT_REARM  (reset state)  if ready and not below          -> IDLE
//   IDLE                       if not ready                    -> WAIT_REARM
//                              else if below: spike <= 1       -> REFRACTORY
//   REFRACTORY                 ignore y. After 2^REFRACTORY_BITS samples -> WAIT_REARM
//                              (the firing sample itself doesn't count: with
//                               REFRACTORY_BITS = 2, the 4 samples after it are ignored)
//
// Spec, on each rising clock edge:
//   rst high      -> state = WAIT_REARM, counter = 0, spike = 0, out_valid = 0
//   in_valid high -> one step of the state machine above, out_valid <= 1,
//                    spike <= 1 only on the step that fires, otherwise 0
//   in_valid low  -> out_valid <= 0, spike <= 0; state and counter hold
//
// Fixed-point notes:
//   - y is signed WIDTH bits; est is UNSIGNED WIDTH+F bits. Before comparing, both sides must
//     be signed and the same width. How do you turn an unsigned number into a signed one
//     without it ever reading as negative?
//   - How wide is M * est? est can be as big as 2^(WIDTH+F) - 1 (the tests use it), and M
//     is a parameter (the tests use 5 and 6). Then one more bit for the minus sign.
//   - y * 2^F: you know two ways (a shift, or zeros at the bottom). Which one keeps y signed?
//   - M * est with a constant M: just write the multiply. Yosys turns a constant multiply
//     into shifts and adds (check with make synth-detector: no multiplier should appear).
//   - States: give them names with localparam, e.g. localparam [1:0] IDLE = 2'd1;
//     and use a case statement inside the always block.

`default_nettype none

module detector #(
    parameter integer WIDTH           = 16,
    parameter integer F               = 8,   // fraction bits in est (must match noise_est)
    parameter integer M               = 6,   // threshold = M x median|y| (~4.05 sigma)
    parameter integer REFRACTORY_BITS = 5    // 2^5 = 32 samples = 1.07 ms dead time
) (
    input  wire                      clk,
    input  wire                      rst,
    input  wire                      in_valid,
    input  wire signed [  WIDTH-1:0] y,
    input  wire        [WIDTH+F-1:0] est,
    input  wire                      ready,
    output reg                       out_valid,
    output reg                       spike
);

  localparam [1:0] WAIT_REARM = 2'd0, REFRACTORY = 2'd1, IDLE = 2'd2;
  localparam integer CW = 28;
  localparam signed [CW-1:0] M_adj = M[CW-1:0];
  localparam integer N = CW - WIDTH - F;
  reg [1:0] state;

  wire signed [CW-1:0] y_scaled = (y * 2 ** F);
  wire signed [CW-1:0] threshold = -(M_adj * $signed({{N{1'b0}}, est}));
  wire below = y_scaled < threshold;

  reg [REFRACTORY_BITS-1:0] refract_count;

  always @(posedge clk) begin
    if (rst) begin
      out_valid     <= 1'b0;
      refract_count <= 0;
      spike         <= 1'b0;
      state         <= WAIT_REARM;
    end else if (!in_valid) begin
      out_valid <= 1'b0;
      spike     <= 1'b0;
    end else begin
      out_valid <= 1'b1;
      spike     <= 1'b0;
      case (state)
        WAIT_REARM: if (ready && !below) state <= IDLE;
        REFRACTORY: begin
          if (refract_count == 2 ** (REFRACTORY_BITS) - 1) begin
            state <= WAIT_REARM;
          end else begin
            refract_count <= refract_count + 1;
          end
        end
        IDLE: begin
          if (!ready) begin
            state <= WAIT_REARM;
          end else if (below) begin
            spike <= 1'b1;
            state <= REFRACTORY;
            refract_count <= 0;
          end
        end
        default: state <= WAIT_REARM;
      endcase
    end
  end
endmodule

`default_nettype wire
