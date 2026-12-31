// Self-checking native SystemVerilog testbench for requant.sv.
module tb_requant_sv;
    import pkg_params::*;

    localparam int N = 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic                          rst_n;
    logic                          valid_in;
    logic [ACC_WIDTH-1:0]          val_in;
    logic [DYADIC_M0_BITS-1:0]     m0;
    logic [DYADIC_SHIFT_BITS-1:0]  shift;
    logic signed [DATA_WIDTH-1:0]  zero_point;
    logic                          clip_en;
    logic                          valid_out;
    logic [ACC_WIDTH-1:0]          out_int32;
    logic [DATA_WIDTH-1:0]         out_int8;

    requant #(.LANES(1)) dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .valid_in   (valid_in),
        .val_in     (val_in),
        .m0         (m0),
        .shift      (shift),
        .zero_point (zero_point),
        .clip_en    (clip_en),
        .valid_out  (valid_out),
        .out_int32  (out_int32),
        .out_int8   (out_int8)
    );

    // 8-lane SIMD instance matching attention_top configuration
    logic                          valid_in_8;
    logic [8*ACC_WIDTH-1:0]        val_in_8;
    logic                          valid_out_8;
    logic [8*ACC_WIDTH-1:0]        out_int32_8;
    logic [8*DATA_WIDTH-1:0]       out_int8_8;

    requant #(.LANES(ARRAY_SIZE)) dut8 (
        .clk        (clk),
        .rst_n      (rst_n),
        .valid_in   (valid_in_8),
        .val_in     (val_in_8),
        .m0         (m0),
        .shift      (shift),
        .zero_point (zero_point),
        .clip_en    (clip_en),
        .valid_out  (valid_out_8),
        .out_int32  (out_int32_8),
        .out_int8   (out_int8_8)
    );

    logic [31:0] in_mem   [0:N-1];
    logic [7:0]  gold_i8  [0:N-1];
    logic [31:0] gold_i32 [0:N-1];

    int errors;
    int checks;

    task automatic check_scalar(
        input logic signed [ACC_WIDTH-1:0]  v_in,
        input logic [DYADIC_M0_BITS-1:0]    m0_in,
        input logic [DYADIC_SHIFT_BITS-1:0] sh_in,
        input logic signed [DATA_WIDTH-1:0] zp_in,
        input logic                         c_en,
        input logic signed [DATA_WIDTH-1:0] exp_i8,
        input logic signed [ACC_WIDTH-1:0]  exp_i32,
        input string                        tag
    );
        begin
            @(negedge clk);
            val_in     = v_in;
            m0         = m0_in;
            shift      = sh_in;
            zero_point = zp_in;
            clip_en    = c_en;
            valid_in   = 1'b1;
            @(posedge clk);
            #1;
            if (valid_out !== 1'b0) begin
                $display("FAIL %s: valid_out asserted after 1 cycle (expected 2-cycle latency)", tag);
                errors = errors + 1;
            end
            @(negedge clk);
            valid_in = 1'b0;
            @(posedge clk);
            #1;
            checks = checks + 1;
            if (!valid_out || (^out_int8 === 1'bx) || (^out_int32 === 1'bx) ||
                ($signed(out_int8) !== exp_i8) || ($signed(out_int32) !== exp_i32)) begin
                $display("FAIL %s: in=%0d got_i8=%0d (exp %0d) got_i32=%0d (exp %0d)",
                         tag, v_in, $signed(out_int8), exp_i8, $signed(out_int32), exp_i32);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        $readmemh("model/vectors/unit_requant/in_int32.hex", in_mem);
        $readmemh("model/vectors/unit_requant/golden_out.hex", gold_i8);
        $readmemh("model/vectors/unit_requant/golden_out_int32.hex", gold_i32);

        errors     = 0;
        checks     = 0;
        rst_n      = 1'b0;
        valid_in   = 1'b0;
        valid_in_8 = 1'b0;
        val_in     = '0;
        val_in_8   = '0;
        m0         = '0;
        shift      = '0;
        zero_point = '0;
        clip_en    = 1'b1;

        repeat (3) @(posedge clk);
        if (valid_out !== 1'b0 || out_int32 !== '0 || out_int8 !== '0) begin
            $display("FAIL reset state not zero");
            errors = errors + 1;
        end
        rst_n = 1'b1;
        @(posedge clk);

        // 1. unit_requant INT32 -> INT8 (m0=1932735283, shift=46), 2-cycle pipeline streaming
        m0         = 31'd1932735283;
        shift      = 6'd46;
        zero_point = 8'sd0;
        clip_en    = 1'b1;
        for (int i = 0; i <= N; i = i + 1) begin
            @(negedge clk);
            if (i < N) begin
                valid_in = 1'b1;
                val_in   = in_mem[i];
            end else begin
                valid_in = 1'b0;
                val_in   = '0;
            end
            @(posedge clk);
            #1;
            if (i == 0) begin
                if (valid_out !== 1'b0) begin
                    $display("FAIL unit_i8 latency: valid_out asserted after 1 cycle");
                    errors = errors + 1;
                end
            end else begin
                checks = checks + 1;
                if (!valid_out || (^out_int8 === 1'bx) || (out_int8 !== gold_i8[i-1])) begin
                    $display("FAIL unit_i8[%0d]: in=%0d got=%0d exp=%0d",
                             i-1, $signed(in_mem[i-1]), $signed(out_int8), $signed(gold_i8[i-1]));
                    errors = errors + 1;
                end
            end
        end
        @(posedge clk);
        #1;
        if (valid_out !== 1'b0) begin
            $display("FAIL unit_i8 tail: valid_out remained high");
            errors = errors + 1;
        end

        // 2. unit_requant INT32 -> INT32 (m0=1374389535, shift=40), 2-cycle pipeline streaming
        m0      = 31'd1374389535;
        shift   = 6'd40;
        clip_en = 1'b0;
        for (int i = 0; i <= N; i = i + 1) begin
            @(negedge clk);
            if (i < N) begin
                valid_in = 1'b1;
                val_in   = in_mem[i];
            end else begin
                valid_in = 1'b0;
                val_in   = '0;
            end
            @(posedge clk);
            #1;
            if (i == 0) begin
                if (valid_out !== 1'b0) begin
                    $display("FAIL unit_i32 latency: valid_out asserted after 1 cycle");
                    errors = errors + 1;
                end
            end else begin
                checks = checks + 1;
                if (!valid_out || (^out_int32 === 1'bx) || (out_int32 !== gold_i32[i-1])) begin
                    $display("FAIL unit_i32[%0d]: in=%0d got=%0d exp=%0d",
                             i-1, $signed(in_mem[i-1]), $signed(out_int32), $signed(gold_i32[i-1]));
                    errors = errors + 1;
                end
            end
        end
        @(posedge clk);
        #1;
        if (valid_out !== 1'b0) begin
            $display("FAIL unit_i32 tail: valid_out remained high");
            errors = errors + 1;
        end

        // 3. 8-lane SIMD check on first 8 elements of unit_requant (2-cycle latency)
        m0         = 31'd1932735283;
        shift      = 6'd46;
        zero_point = 8'sd0;
        clip_en    = 1'b1;
        @(negedge clk);
        for (int k = 0; k < ARRAY_SIZE; k = k + 1) begin
            val_in_8[k*ACC_WIDTH +: ACC_WIDTH] = in_mem[k];
        end
        valid_in_8 = 1'b1;
        @(posedge clk);
        #1;
        if (valid_out_8 !== 1'b0) begin
            $display("FAIL simd8 latency: valid_out_8 asserted after 1 cycle");
            errors = errors + 1;
        end
        @(negedge clk);
        valid_in_8 = 1'b0;
        @(posedge clk);
        #1;
        for (int k = 0; k < ARRAY_SIZE; k = k + 1) begin
            checks = checks + 1;
            if (!valid_out_8 || (out_int8_8[k*DATA_WIDTH +: DATA_WIDTH] !== gold_i8[k])) begin
                $display("FAIL simd8[%0d]: got=%0d exp=%0d",
                         k, $signed(out_int8_8[k*DATA_WIDTH +: DATA_WIDTH]), $signed(gold_i8[k]));
                errors = errors + 1;
            end
        end
        @(posedge clk);
        #1;
        if (valid_out_8 !== 1'b0) begin
            $display("FAIL simd8 tail: valid_out_8 remained high");
            errors = errors + 1;
        end

        // 4. shift=0 bypass, zero_point, saturation, and rounding ties
        check_scalar(-32'sd10,  31'd1, 6'd0, -8'sd5,  1'b1, -8'sd15,  -32'sd15,  "shift0_neg_zp");
        check_scalar(32'sd200,  31'd1, 6'd0,  8'sd0,  1'b1,  8'sd127,  32'sd200,  "shift0_pos_sat");
        check_scalar(-32'sd200, 31'd1, 6'd0,  8'sd0,  1'b1, -8'sd128, -32'sd200,  "shift0_neg_sat");
        check_scalar(32'sd1,    31'd1, 6'd1,  8'sd0,  1'b1,  8'sd1,    32'sd1,    "tie_pos_half");
        check_scalar(-32'sd1,   31'd1, 6'd1,  8'sd0,  1'b1,  8'sd0,    32'sd0,    "tie_neg_half");
        check_scalar(32'sd3,    31'd1, 6'd1,  8'sd0,  1'b1,  8'sd2,    32'sd2,    "tie_pos_3half");
        check_scalar(-32'sd3,   31'd1, 6'd1,  8'sd0,  1'b1, -8'sd1,   -32'sd1,   "tie_neg_3half");

        if (errors == 0) begin
            $display("tb_requant_sv PASSED (%0d/%0d checks, 0 X/Z)", checks, checks);
        end else begin
            $display("tb_requant_sv FAILED (%0d errors / %0d checks)", errors, checks);
            $fatal(1);
        end
        $finish;
    end
endmodule : tb_requant_sv
