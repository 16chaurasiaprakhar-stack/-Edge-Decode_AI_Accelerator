// Self-checking native SystemVerilog testbench for systolic_array.
module tb_systolic_array_sv;
    import pkg_params::*;

    logic                                       clk;
    logic                                       rst_n;
    logic                                       start;
    logic                                       clear_acc;
    systolic_mode_e                             mode;
    logic [6:0]                                 k_len;
    logic                                       in_valid;
    logic [ARRAY_SIZE*DATA_WIDTH-1:0]           a_vec;
    logic [ARRAY_SIZE*DATA_WIDTH-1:0]           b_vec;
    logic                                       in_ready;
    logic                                       busy;
    logic                                       done;
    logic [ARRAY_SIZE*ARRAY_SIZE*ACC_WIDTH-1:0] c_mat_out;

    systolic_array dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (start),
        .clear_acc (clear_acc),
        .mode      (mode),
        .k_len     (k_len),
        .in_valid  (in_valid),
        .a_vec     (a_vec),
        .b_vec     (b_vec),
        .in_ready  (in_ready),
        .busy      (busy),
        .done      (done),
        .c_mat_out (c_mat_out)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    logic [7:0]        a_mem      [0:255];
    logic [7:0]        b_mem      [0:255];
    logic [31:0]       golden_mem [0:63];
    logic [15:0]       p_mat      [0:63];
    logic signed [7:0] v_mat      [0:63];
    logic signed [31:0] pv_lo     [0:63];
    logic signed [31:0] pv_hi     [0:63];

    int checks;
    int mismatches;
    int r, c, k, sl;
    string vec_dir;

    function automatic logic signed [31:0] get_c(input int row, input int col);
        return $signed(c_mat_out[((row * ARRAY_SIZE + col) * ACC_WIDTH) +: ACC_WIDTH]);
    endfunction

    task automatic run_array_pass(
        input systolic_mode_e m,
        input logic           clr,
        input int             k_steps,
        input int             k_offset,
        input int             use_bubbles,
        input int             use_pv_stim
    );
        int step;
        int bubble_idx;
        int cyc_wait;
        begin
            @(negedge clk);
            mode      = m;
            clear_acc = clr;
            k_len     = k_steps[6:0];
            start     = 1'b1;
            in_valid  = 1'b0;
            @(negedge clk);
            start     = 1'b0;

            step       = 0;
            bubble_idx = 0;
            while (step < k_steps) begin
                if (use_bubbles && ((step == 3 && bubble_idx == 0) || (step == 17 && bubble_idx == 1))) begin
                    in_valid   = 1'b0;
                    a_vec      = '0;
                    b_vec      = '0;
                    bubble_idx = bubble_idx + 1;
                    @(negedge clk);
                end else begin
                    in_valid = 1'b1;
                    for (r = 0; r < ARRAY_SIZE; r = r + 1) begin
                        if (use_pv_stim == 0) begin
                            a_vec[(r*8) +: 8] = a_mem[r*32 + k_offset + step];
                            b_vec[(r*8) +: 8] = b_mem[r*32 + k_offset + step];
                        end else if (m == MODE_PV_LO) begin
                            a_vec[(r*8) +: 8] = p_mat[r*8 + step][7:0];
                            b_vec[(r*8) +: 8] = v_mat[step*8 + r];
                        end else begin
                            a_vec[(r*8) +: 8] = p_mat[r*8 + step][15:8];
                            b_vec[(r*8) +: 8] = v_mat[step*8 + r];
                        end
                    end
                    step = step + 1;
                    @(negedge clk);
                end
            end

            in_valid = 1'b0;
            a_vec    = '0;
            b_vec    = '0;

            cyc_wait = 0;
            while (!done && cyc_wait < 200) begin
                @(posedge clk);
                cyc_wait = cyc_wait + 1;
            end
            if (!done) begin
                $display("FAIL tb_systolic_array_sv: timeout waiting for done");
                mismatches = mismatches + 1;
                $finish(1);
            end
        end
    endtask

    task automatic check_against_golden(input string tag);
        begin
            checks = checks + 1;
            if (^c_mat_out === 1'bx) begin
                $display("FAIL tb_systolic_array_sv [%s]: X/Z detected on c_mat_out", tag);
                mismatches = mismatches + 1;
            end
            for (r = 0; r < ARRAY_SIZE; r = r + 1) begin
                for (c = 0; c < ARRAY_SIZE; c = c + 1) begin
                    checks = checks + 1;
                    if (get_c(r, c) !== $signed(golden_mem[r*8 + c])) begin
                        $display("FAIL [%s] c[%0d,%0d]: got=%0d exp=%0d",
                                 tag, r, c, get_c(r, c), $signed(golden_mem[r*8 + c]));
                        mismatches = mismatches + 1;
                    end
                end
            end
        end
    endtask

    logic signed [63:0] exp_pv;
    logic signed [63:0] got_pv;

    initial begin
        if (!$value$plusargs("UNIT_MAC_DIR=%s", vec_dir)) begin
            vec_dir = "model/vectors/unit_mac";
        end
        $readmemh({vec_dir, "/a_int8.hex"}, a_mem);
        $readmemh({vec_dir, "/b_int8.hex"}, b_mem);
        $readmemh({vec_dir, "/golden_out.hex"}, golden_mem);

        checks     = 0;
        mismatches = 0;
        rst_n      = 1'b0;
        start      = 1'b0;
        clear_acc  = 1'b0;
        mode       = MODE_QKT;
        k_len      = 7'd0;
        in_valid   = 1'b0;
        a_vec      = '0;
        b_vec      = '0;

        repeat (3) @(negedge clk);
        rst_n = 1'b1;

        // 1. Single-pass unit_mac (8x32 * 32x8 -> 8x8)
        run_array_pass(MODE_QKT, 1'b1, 32, 0, 0, 0);
        check_against_golden("unit_mac_single_pass");

        // 2. 4x K-slice folding (k_len=8, clear_acc=0 on slices 1..3)
        for (sl = 0; sl < 4; sl = sl + 1) begin
            run_array_pass(MODE_QKT, (sl == 0) ? 1'b1 : 1'b0, 8, sl * 8, 0, 0);
        end
        check_against_golden("k_slice_folding_4x8");

        // 3. Mid-stream in_valid=0 bubble tolerance
        run_array_pass(MODE_QKT, 1'b1, 32, 0, 1, 0);
        check_against_golden("in_valid_bubbles");

        // 4. Two-pass byte-sliced PV (MODE_PV_LO + MODE_PV_HI)
        for (r = 0; r < 8; r = r + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                p_mat[r*8 + c] = (r == 0) ? 16'h8000 : ((r == 1 && c == 7) ? 16'h000B : ((r * 4096 + c * 513) & 16'h7FFF));
                v_mat[r*8 + c] = (c == 0) ? -8'sd128 : $signed(8'((r * 29 - c * 17) & 8'hFF));
            end
        end

        run_array_pass(MODE_PV_LO, 1'b1, 8, 0, 0, 1);
        for (r = 0; r < 8; r = r + 1)
            for (c = 0; c < 8; c = c + 1)
                pv_lo[r*8 + c] = get_c(r, c);

        run_array_pass(MODE_PV_HI, 1'b1, 8, 0, 0, 1);
        for (r = 0; r < 8; r = r + 1)
            for (c = 0; c < 8; c = c + 1)
                pv_hi[r*8 + c] = get_c(r, c);

        for (r = 0; r < 8; r = r + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                exp_pv = 64'sd0;
                for (k = 0; k < 8; k = k + 1) begin
                    exp_pv = exp_pv + $signed({48'd0, p_mat[r*8 + k]}) * $signed(v_mat[k*8 + c]);
                end
                got_pv = ($signed(pv_hi[r*8 + c]) <<< 8) + $signed(pv_lo[r*8 + c]);
                checks = checks + 1;
                if (got_pv !== exp_pv) begin
                    $display("FAIL [2pass_pv] [%0d,%0d]: got=%0d exp=%0d", r, c, got_pv, exp_pv);
                    mismatches = mismatches + 1;
                end
            end
        end

        // 5. k_len == 0 boundary check
        run_array_pass(MODE_QKT, 1'b1, 0, 0, 0, 0);
        checks = checks + 1;
        if (^c_mat_out === 1'bx || get_c(0, 0) !== 32'sd0) begin
            $display("FAIL [k_len_0]: expected cleared 0, got %0d", get_c(0, 0));
            mismatches = mismatches + 1;
        end

        if (mismatches == 0) begin
            $display("PASS tb_systolic_array_sv: %0d/%0d checks matched (0 mismatches, 0 X/Z)", checks, checks);
        end else begin
            $display("FAIL tb_systolic_array_sv: %0d mismatches out of %0d", mismatches, checks);
            $finish(1);
        end
        $finish;
    end
endmodule : tb_systolic_array_sv
