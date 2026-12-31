// Shared architectural, fixed-point, and FSM parameters for EdgeDecode RTL.
package pkg_params;

    // Model and systolic array geometry
    localparam int ARRAY_SIZE        = 8;
    localparam int TILE_BC           = 8;
    localparam int TILE_BR           = 64;
    localparam int HEAD_DIM          = 32;
    localparam int N_HEADS           = 2;
    localparam int D_MODEL           = N_HEADS * HEAD_DIM;
    localparam int K_SLICES          = HEAD_DIM / ARRAY_SIZE;  // 4 passes of 8
    localparam int SRAM_BYTES        = 65536;

    // Signal bit-widths
    localparam int DATA_WIDTH        = 8;
    localparam int ACC_WIDTH         = 32;
    localparam int O_ACC_WIDTH       = 40;
    localparam int DELTA_WIDTH       = 33;  // Extra sign bit avoids wrap near NEG_INF_INT32

    // Fixed-point Softmax and exp_lut parameters
    localparam int EXP_LUT_ENTRIES   = 256;
    localparam int EXP_LUT_ADDR_W    = 8;
    localparam int EXP_IN_FRAC       = 5;   // Q26.5 logits, delta step = 2^-5
    localparam int EXP_OUT_BITS      = 16;  // UQ1.15
    localparam int EXP_OUT_FRAC      = 15;
    localparam logic [EXP_OUT_BITS-1:0] EXP_ONE_UQ15 = 16'h8000;
    localparam logic signed [DELTA_WIDTH-1:0] EXP_CUTOFF_DELTA = -33'sd256;

    // Signed integer bounds and causal mask sentinel
    localparam logic signed [ACC_WIDTH-1:0] NEG_INF_INT32 = 32'shC000_0000; // -(1 << 30)
    localparam logic signed [DATA_WIDTH-1:0] INT8_MIN_Q = -8'sd128;
    localparam logic signed [DATA_WIDTH-1:0] INT8_MAX_Q = 8'sd127;

    // Dyadic requantization widths: M = M0 * 2^(-n)
    localparam int DYADIC_M0_BITS    = 31;
    localparam int DYADIC_SHIFT_BITS = 6;   // Supports shift counts [0, 62]

    // Systolic array operating modes (two-pass 9x9 byte-sliced PV reuse)
    typedef enum logic [1:0] {
        MODE_QKT   = 2'd0,  // signed int8 Q * signed int8 K^T
        MODE_PV_LO = 2'd1,  // unsigned uint8 P_fp[7:0] * signed int8 V
        MODE_PV_HI = 2'd2   // unsigned uint8 P_fp[15:8] * signed int8 V
    } systolic_mode_e;

    // Tile controller master FSM states
    typedef enum logic [3:0] {
        ST_IDLE           = 4'd0,
        ST_INIT_HEAD      = 4'd1,
        ST_LOAD_Q_BLOCK   = 4'd2,
        ST_CHECK_CAUSAL   = 4'd3,
        ST_LOAD_KV_TILE   = 4'd4,
        ST_SYSTOLIC_QKT   = 4'd5,
        ST_REQUANT_QK     = 4'd6,
        ST_SOFTMAX_UPDATE = 4'd7,
        ST_RESCALE_O      = 4'd8,
        ST_SYSTOLIC_PV    = 4'd9,
        ST_NEXT_KV_TILE   = 4'd10,
        ST_FINAL_DIV      = 4'd11,
        ST_REQUANT_OUT    = 4'd12,
        ST_STORE_O_BLOCK  = 4'd13,
        ST_DONE           = 4'd14
    } ctrl_state_e;

endpackage : pkg_params
