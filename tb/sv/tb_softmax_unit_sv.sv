// Self-checking native SystemVerilog testbench for softmax_unit.sv.
module tb_softmax_unit_sv;
    import pkg_params::*;

    localparam int ROWS = 4;
    localparam int COLS = 16;
    localparam int DV   = 32;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic                                          rst_n;
    logic                                          sm_start;
    logic [TILE_BC-1:0]                            sm_valid_mask;
    logic [TILE_BC*ACC_WIDTH-1:0]                  s_fp_flat;
    logic signed [ACC_WIDTH-1:0]                   m_old;
    logic signed [ACC_WIDTH-1:0]                   l_old;
    logic                                          sm_done;
    logic signed [ACC_WIDTH-1:0]                   m_new;
    logic [EXP_OUT_BITS-1:0]                       alpha_fp;
    logic [TILE_BC*EXP_OUT_BITS-1:0]               p_fp_flat;
    logic signed [ACC_WIDTH-1:0]                   l_new;

    logic                                          resc_start;
    logic [EXP_OUT_BITS-1:0]                       resc_alpha_fp;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]             o_acc_in_flat;
    logic                                          resc_done;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]             o_acc_resc_flat;

    logic                                          accum_start;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]             accum_o_in_flat;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]             accum_pv_in_flat;
    logic                                          accum_done;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]             o_acc_accum_flat;

    logic                                          div_start;
    logic signed [O_ACC_WIDTH-1:0]                 div_o_acc;
    logic signed [ACC_WIDTH-1:0]                   div_l_acc;
    logic                                          div_busy;
    logic                                          div_done;
    logic signed [ACC_WIDTH-1:0]                   div_o_fp;

    softmax_unit #(
        .O_LANES (ARRAY_SIZE)
    ) dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .sm_start        (sm_start),
        .sm_valid_mask   (sm_valid_mask),
        .s_fp_flat       (s_fp_flat),
        .m_old           (m_old),
        .l_old           (l_old),
        .sm_done         (sm_done),
        .m_new           (m_new),
        .alpha_fp        (alpha_fp),
        .p_fp_flat       (p_fp_flat),
        .l_new           (l_new),
        .resc_start      (resc_start),
        .resc_alpha_fp   (resc_alpha_fp),
        .o_acc_in_flat   (o_acc_in_flat),
        .resc_done       (resc_done),
        .o_acc_resc_flat (o_acc_resc_flat),
        .accum_start     (accum_start),
        .accum_o_in_flat (accum_o_in_flat),
        .accum_pv_in_flat(accum_pv_in_flat),
        .accum_done      (accum_done),
        .o_acc_accum_flat(o_acc_accum_flat),
        .div_start       (div_start),
        .div_o_acc       (div_o_acc),
        .div_l_acc       (div_l_acc),
        .div_busy        (div_busy),
        .div_done        (div_done),
        .div_o_fp        (div_o_fp)
    );

    logic [EXP_OUT_BITS-1:0] lut_gold   [0:EXP_LUT_ENTRIES-1];
    logic [31:0]             s_mem      [0:ROWS*COLS-1];
    logic [7:0]              v_mem      [0:COLS*DV-1];
    logic [31:0]             gold_m     [0:ROWS-1];
    logic [31:0]             gold_l     [0:ROWS-1];
    logic [39:0]             gold_o_acc [0:ROWS*DV-1];
    logic [31:0]             gold_o_fp  [0:ROWS*DV-1];

    logic signed [ACC_WIDTH-1:0]   row_m;
    logic signed [ACC_WIDTH-1:0]   row_l;
    logic signed [O_ACC_WIDTH-1:0] row_o   [0:DV-1];
    logic signed [O_ACC_WIDTH-1:0] pv_tile [0:DV-1];
    logic [EXP_OUT_BITS-1:0]       p_tile  [0:TILE_BC-1];

    int errors;
    int checks;

    task automatic run_div_check(
        input logic signed [O_ACC_WIDTH-1:0] o_in,
        input logic signed [ACC_WIDTH-1:0]   l_in,
        input logic signed [ACC_WIDTH-1:0]   exp_fp,
        input string                         tag
    );
        begin
            @(negedge clk);
            div_o_acc = o_in;
            div_l_acc = l_in;
            div_start = 1'b1;
            @(posedge clk);
            @(negedge clk);
            div_start = 1'b0;
            while (!div_done) @(posedge clk);
            #1;
            checks = checks + 1;
            if ((^div_o_fp === 1'bx) || (div_o_fp !== exp_fp)) begin
                $display("FAIL div %s: got=%0d exp=%0d", tag, div_o_fp, exp_fp);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        $readmemh("model/vectors/exp_lut.hex", lut_gold);
        $readmemh("model/vectors/unit_softmax/s_fp_int32.hex", s_mem);
        $readmemh("model/vectors/unit_softmax/v_int8.hex", v_mem);
        $readmemh("model/vectors/unit_softmax/golden_m_int32.hex", gold_m);
        $readmemh("model/vectors/unit_softmax/golden_l_acc_int32.hex", gold_l);
        $readmemh("model/vectors/unit_softmax/golden_o_acc_int40.hex", gold_o_acc);
        $readmemh("model/vectors/unit_softmax/golden_out.hex", gold_o_fp);

        errors           = 0;
        checks           = 0;
        rst_n            = 1'b0;
        sm_start         = 1'b0;
        sm_valid_mask    = '0;
        s_fp_flat        = '0;
        m_old            = NEG_INF_INT32;
        l_old            = '0;
        resc_start       = 1'b0;
        resc_alpha_fp    = '0;
        o_acc_in_flat    = '0;
        accum_start      = 1'b0;
        accum_o_in_flat  = '0;
        accum_pv_in_flat = '0;
        div_start        = 1'b0;
        div_o_acc        = '0;
        div_l_acc        = '0;

        repeat (3) @(posedge clk);
        if (sm_done !== 1'b0 || resc_done !== 1'b0 || accum_done !== 1'b0 || div_done !== 1'b0 || div_busy !== 1'b0) begin
            $display("FAIL reset state");
            errors = errors + 1;
        end
        rst_n = 1'b1;
        @(posedge clk);

        // 1. Exhaustive 256-entry exp_lut hardware pin check + delta <= -256 saturation
        for (int idx = 0; idx < EXP_LUT_ENTRIES; idx = idx + 1) begin
            @(negedge clk);
            sm_valid_mask = 8'h01;
            m_old         = 32'sd0;
            l_old         = 32'sd0;
            s_fp_flat     = {7{NEG_INF_INT32}};
            s_fp_flat[0 +: ACC_WIDTH] = -idx;
            sm_start      = 1'b1;
            @(posedge clk);
            @(negedge clk);
            sm_start = 1'b0;
            while (!sm_done) @(posedge clk);
            #1;
            checks = checks + 1;
            if ((^p_fp_flat === 1'bx) || (p_fp_flat[0 +: EXP_OUT_BITS] !== lut_gold[idx])) begin
                $display("FAIL exp_lut[%0d]: got=0x%04h exp=0x%04h",
                         idx, p_fp_flat[0 +: EXP_OUT_BITS], lut_gold[idx]);
                errors = errors + 1;
            end
        end

        // Saturation check at delta = -256 and -1000
        @(negedge clk);
        sm_valid_mask = 8'h07;
        m_old         = 32'sd0;
        l_old         = 32'sd100;
        s_fp_flat     = {5{NEG_INF_INT32}};
        s_fp_flat[0*ACC_WIDTH +: ACC_WIDTH] = 32'sd0;
        s_fp_flat[1*ACC_WIDTH +: ACC_WIDTH] = -32'sd256;
        s_fp_flat[2*ACC_WIDTH +: ACC_WIDTH] = -32'sd1000;
        sm_start      = 1'b1;
        @(posedge clk);
        @(negedge clk);
        sm_start = 1'b0;
        while (!sm_done) @(posedge clk);
        #1;
        checks = checks + 1;
        if (p_fp_flat[0*EXP_OUT_BITS +: EXP_OUT_BITS] !== EXP_ONE_UQ15 ||
            p_fp_flat[1*EXP_OUT_BITS +: EXP_OUT_BITS] !== 16'd0 ||
            p_fp_flat[2*EXP_OUT_BITS +: EXP_OUT_BITS] !== 16'd0 ||
            l_new !== (32'sd100 + 32'sd32768)) begin
            $display("FAIL delta<=-256 saturation: p0=%0d p1=%0d p2=%0d l_new=%0d",
                     p_fp_flat[0*EXP_OUT_BITS +: EXP_OUT_BITS],
                     p_fp_flat[1*EXP_OUT_BITS +: EXP_OUT_BITS],
                     p_fp_flat[2*EXP_OUT_BITS +: EXP_OUT_BITS],
                     l_new);
            errors = errors + 1;
        end

        // 2. unit_softmax 4-row x 2-tile bit-exact verification
        for (int r = 0; r < ROWS; r = r + 1) begin
            row_m = NEG_INF_INT32;
            row_l = 32'sd0;
            for (int d = 0; d < DV; d = d + 1) row_o[d] = 40'sd0;

            for (int t = 0; t < 2; t = t + 1) begin
                int col_base;
                col_base = t * TILE_BC;

                @(negedge clk);
                sm_valid_mask = 8'hFF;
                m_old         = row_m;
                l_old         = row_l;
                for (int c = 0; c < TILE_BC; c = c + 1) begin
                    s_fp_flat[c*ACC_WIDTH +: ACC_WIDTH] = s_mem[r*COLS + col_base + c];
                end
                sm_start = 1'b1;
                @(posedge clk);
                @(negedge clk);
                sm_start = 1'b0;
                while (!sm_done) @(posedge clk);
                #1;

                row_m = m_new;
                row_l = l_new;
                for (int c = 0; c < TILE_BC; c = c + 1) begin
                    p_tile[c] = p_fp_flat[c*EXP_OUT_BITS +: EXP_OUT_BITS];
                end

                for (int d = 0; d < DV; d = d + 1) begin
                    logic signed [63:0] acc;
                    acc = 64'sd0;
                    for (int c = 0; c < TILE_BC; c = c + 1) begin
                        logic signed [7:0] v_s;
                        v_s = $signed(v_mem[(col_base + c)*DV + d]);
                        acc = acc + $signed({48'd0, p_tile[c]}) * $signed({{56{v_s[7]}}, v_s});
                    end
                    pv_tile[d] = acc[O_ACC_WIDTH-1:0];
                end

                for (int blk = 0; blk < 4; blk = blk + 1) begin
                    @(negedge clk);
                    resc_alpha_fp = alpha_fp;
                    for (int k = 0; k < ARRAY_SIZE; k = k + 1) begin
                        o_acc_in_flat[k*O_ACC_WIDTH +: O_ACC_WIDTH] = row_o[blk*ARRAY_SIZE + k];
                    end
                    resc_start = 1'b1;
                    @(posedge clk);
                    @(negedge clk);
                    resc_start = 1'b0;
                    while (!resc_done) @(posedge clk);
                    #1;

                    @(negedge clk);
                    accum_o_in_flat = o_acc_resc_flat;
                    for (int k = 0; k < ARRAY_SIZE; k = k + 1) begin
                        accum_pv_in_flat[k*O_ACC_WIDTH +: O_ACC_WIDTH] = pv_tile[blk*ARRAY_SIZE + k];
                    end
                    accum_start = 1'b1;
                    @(posedge clk);
                    @(negedge clk);
                    accum_start = 1'b0;
                    while (!accum_done) @(posedge clk);
                    #1;

                    for (int k = 0; k < ARRAY_SIZE; k = k + 1) begin
                        row_o[blk*ARRAY_SIZE + k] = $signed(o_acc_accum_flat[k*O_ACC_WIDTH +: O_ACC_WIDTH]);
                    end
                end
            end

            checks = checks + 1;
            if ((^row_m === 1'bx) || (row_m !== $signed(gold_m[r]))) begin
                $display("FAIL m[%0d]: got=%0d exp=%0d", r, row_m, $signed(gold_m[r]));
                errors = errors + 1;
            end
            checks = checks + 1;
            if ((^row_l === 1'bx) || (row_l !== $signed(gold_l[r]))) begin
                $display("FAIL l_acc[%0d]: got=%0d exp=%0d", r, row_l, $signed(gold_l[r]));
                errors = errors + 1;
            end
            for (int d = 0; d < DV; d = d + 1) begin
                checks = checks + 1;
                if ((^row_o[d] === 1'bx) || (row_o[d] !== $signed(gold_o_acc[r*DV + d]))) begin
                    $display("FAIL O_acc[%0d][%0d]: got=%0d exp=%0d",
                             r, d, row_o[d], $signed(gold_o_acc[r*DV + d]));
                    errors = errors + 1;
                end
                run_div_check(row_o[d], row_l, $signed(gold_o_fp[r*DV + d]), $sformatf("O_fp[%0d][%0d]", r, d));
            end
        end

        // 3. Fully masked NEG_INF_INT32 row
        @(negedge clk);
        sm_valid_mask = 8'h00;
        m_old         = NEG_INF_INT32;
        l_old         = 32'sd0;
        s_fp_flat     = {8{NEG_INF_INT32}};
        sm_start      = 1'b1;
        @(posedge clk);
        @(negedge clk);
        sm_start = 1'b0;
        while (!sm_done) @(posedge clk);
        #1;
        checks = checks + 1;
        if (m_new !== NEG_INF_INT32 || alpha_fp !== 16'd0 || l_new !== 32'sd0 || p_fp_flat !== '0) begin
            $display("FAIL masked_row: m=%0d alpha=%0d l=%0d p=%h", m_new, alpha_fp, l_new, p_fp_flat);
            errors = errors + 1;
        end

        // 4. int40 division stress, l_acc <= 0 guard, and rounding ties
        run_div_check(-40'sd4294967296, 32'sd33554432, -32'sd4194304, "T1024_int40_div");
        run_div_check(40'sd4294967296,  32'sd33554432,  32'sd4194304, "T1024_int40_pos");
        run_div_check(40'sd12345,       32'sd0,         32'sd0,       "l_zero_guard");
        run_div_check(40'sd12345,      -32'sd5,         32'sd0,       "l_neg_guard");
        run_div_check(40'sd0,           32'sd32768,     32'sd0,       "o_zero_fast");
        run_div_check(40'sd1,           32'sd3,         32'sd10923,   "round_pos_div3");
        run_div_check(-40'sd1,          32'sd2,        -32'sd16384,   "round_neg_half");
        run_div_check(40'sd1,           32'sd2,         32'sd16384,   "round_pos_half");

        if (errors == 0) begin
            $display("tb_softmax_unit_sv PASSED (%0d/%0d checks, 0 X/Z)", checks, checks);
        end else begin
            $display("tb_softmax_unit_sv FAILED (%0d errors / %0d checks)", errors, checks);
            $fatal(1);
        end
        $finish;
    end
endmodule : tb_softmax_unit_sv
