// Dyadic fixed-point requantizer: M = M0 * 2^(-n) with branchless rounding shift.
// 2-stage pipeline: Stage 1 registers 64-bit signed multiply + control;
// Stage 2 performs round_shift_64, zero-point add, and optional INT8 saturation.
// Supports both INT32->INT32 logit scaling (QK^T) and INT32->INT8 output saturation.
module requant #(
    parameter int LANES = 1
) (
    input  logic                                    clk,
    input  logic                                    rst_n,
    input  logic                                    valid_in,
    input  logic [LANES*pkg_params::ACC_WIDTH-1:0]  val_in,
    input  logic [pkg_params::DYADIC_M0_BITS-1:0]   m0,
    input  logic [pkg_params::DYADIC_SHIFT_BITS-1:0] shift,
    input  logic signed [pkg_params::DATA_WIDTH-1:0] zero_point,
    input  logic                                    clip_en,
    output logic                                    valid_out,
    output logic [LANES*pkg_params::ACC_WIDTH-1:0]  out_int32,
    output logic [LANES*pkg_params::DATA_WIDTH-1:0] out_int8
);
    import pkg_params::*;

    localparam logic signed [63:0] MIN_I8_64 = {{(64-DATA_WIDTH){INT8_MIN_Q[DATA_WIDTH-1]}}, INT8_MIN_Q};
    localparam logic signed [63:0] MAX_I8_64 = {{(64-DATA_WIDTH){INT8_MAX_Q[DATA_WIDTH-1]}}, INT8_MAX_Q};

    function automatic logic signed [63:0] round_shift_64(
        input logic signed [63:0]           x,
        input logic [DYADIC_SHIFT_BITS-1:0] sh
    );
        logic signed [63:0] half;
        begin
            if (sh == '0) begin
                round_shift_64 = x;
            end else begin
                // Branchless arithmetic rounding shift matching Python round_shift_int64
                half = 64'sd1 <<< (sh - 6'd1);
                round_shift_64 = $signed(x + half) >>> sh;
            end
        end
    endfunction

    // Stage 1 pipeline control registers
    logic                          valid_s1;
    logic [DYADIC_SHIFT_BITS-1:0]  shift_s1;
    logic signed [DATA_WIDTH-1:0]  zp_s1;
    logic                          clip_en_s1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s1   <= 1'b0;
            shift_s1   <= '0;
            zp_s1      <= '0;
            clip_en_s1 <= 1'b0;
        end else begin
            valid_s1 <= valid_in;
            if (valid_in) begin
                shift_s1   <= shift;
                zp_s1      <= zero_point;
                clip_en_s1 <= clip_en;
            end
        end
    end

    logic [LANES*ACC_WIDTH-1:0]  next_out_int32;
    logic [LANES*DATA_WIDTH-1:0] next_out_int8;

    genvar i;
    generate
        for (i = 0; i < LANES; i = i + 1) begin : gen_lane
            logic signed [ACC_WIDTH-1:0]  lane_val;
            logic signed [63:0]           val_64;
            logic signed [63:0]           m0_64;
            logic signed [63:0]           prod_64;
            logic signed [63:0]           prod_64_r;
            logic signed [63:0]           zp_64;
            logic signed [63:0]           shifted_64;
            logic signed [63:0]           biased_64;
            logic signed [DATA_WIDTH-1:0] biased_8;
            logic signed [DATA_WIDTH-1:0] clipped_8;

            // Stage 1: 64-bit signed multiply and register product
            assign lane_val = $signed(val_in[i*ACC_WIDTH +: ACC_WIDTH]);
            assign val_64   = {{(64-ACC_WIDTH){lane_val[ACC_WIDTH-1]}}, lane_val};
            assign m0_64    = $signed({{(64-DYADIC_M0_BITS){1'b0}}, m0});
            assign prod_64  = val_64 * m0_64;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    prod_64_r <= 64'sd0;
                end else if (valid_in) begin
                    prod_64_r <= prod_64;
                end
            end

            // Stage 2: rounding shift, zero-point add, and clip
            assign zp_64    = {{(64-DATA_WIDTH){zp_s1[DATA_WIDTH-1]}}, zp_s1};
            assign biased_8 = biased_64[DATA_WIDTH-1:0];

            always_comb begin
                shifted_64 = round_shift_64(prod_64_r, shift_s1);
                biased_64  = shifted_64 + zp_64;

                if (clip_en_s1) begin
                    if (biased_64 < MIN_I8_64) begin
                        clipped_8 = INT8_MIN_Q;
                    end else if (biased_64 > MAX_I8_64) begin
                        clipped_8 = INT8_MAX_Q;
                    end else begin
                        clipped_8 = biased_8;
                    end
                end else begin
                    clipped_8 = biased_8;
                end
            end

            assign next_out_int32[i*ACC_WIDTH +: ACC_WIDTH]  = biased_64[ACC_WIDTH-1:0];
            assign next_out_int8[i*DATA_WIDTH +: DATA_WIDTH] = clipped_8;
        end
    endgenerate

    // Stage 2 output registers
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            out_int32 <= '0;
            out_int8  <= '0;
        end else begin
            valid_out <= valid_s1;
            if (valid_s1) begin
                out_int32 <= next_out_int32;
                out_int8  <= next_out_int8;
            end
        end
    end

endmodule : requant
