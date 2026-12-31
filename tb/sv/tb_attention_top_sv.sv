// Native SystemVerilog testbench for attention_top:
// Runs all 7 exported Phase 1 vector cases, H=2 sequential multi-head,
// DMA ready/valid backpressure, back-to-back runs without reset, and X/Z checks.
module tb_attention_top_sv;
    localparam int HEAD_DIM    = 32;
    localparam int MAX_Q_ELEMS = 4096;
    localparam int MAX_KV_ELEMS = 4096;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic               rst_n;
    logic               start;
    logic [1:0]         cfg_n_heads;
    logic [10:0]        cfg_seq_len_q;
    logic [10:0]        cfg_seq_len_kv;
    logic signed [11:0] cfg_q_offset;
    logic               cfg_causal;
    logic [30:0]        cfg_qk_m0;
    logic [5:0]         cfg_qk_shift;
    logic [30:0]        cfg_out_m0;
    logic [5:0]         cfg_out_shift;
    logic signed [7:0]  cfg_out_zp;

    logic               busy;
    logic               done;
    logic               irq;

    logic               dma_rd_req_valid;
    logic               dma_rd_req_ready;
    logic [1:0]         dma_rd_tensor;
    logic [1:0]         dma_rd_head;
    logic [10:0]        dma_rd_row;
    logic [1:0]         dma_rd_slice;

    logic               dma_rd_valid;
    logic               dma_rd_ready;
    logic [63:0]        dma_rd_data;

    logic               dma_wr_valid;
    logic               dma_wr_ready;
    logic [1:0]         dma_wr_head;
    logic [10:0]        dma_wr_row;
    logic [1:0]         dma_wr_slice;
    logic [63:0]        dma_wr_data;

    attention_top dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (start),
        .cfg_n_heads      (cfg_n_heads),
        .cfg_seq_len_q    (cfg_seq_len_q),
        .cfg_seq_len_kv   (cfg_seq_len_kv),
        .cfg_q_offset     (cfg_q_offset),
        .cfg_causal       (cfg_causal),
        .cfg_qk_m0        (cfg_qk_m0),
        .cfg_qk_shift     (cfg_qk_shift),
        .cfg_out_m0       (cfg_out_m0),
        .cfg_out_shift    (cfg_out_shift),
        .cfg_out_zp       (cfg_out_zp),
        .busy             (busy),
        .done             (done),
        .irq              (irq),
        .dma_rd_req_valid (dma_rd_req_valid),
        .dma_rd_req_ready (dma_rd_req_ready),
        .dma_rd_tensor    (dma_rd_tensor),
        .dma_rd_head      (dma_rd_head),
        .dma_rd_row       (dma_rd_row),
        .dma_rd_slice     (dma_rd_slice),
        .dma_rd_valid     (dma_rd_valid),
        .dma_rd_ready     (dma_rd_ready),
        .dma_rd_data      (dma_rd_data),
        .dma_wr_valid     (dma_wr_valid),
        .dma_wr_ready     (dma_wr_ready),
        .dma_wr_head      (dma_wr_head),
        .dma_wr_row       (dma_wr_row),
        .dma_wr_slice     (dma_wr_slice),
        .dma_wr_data      (dma_wr_data)
    );

    logic signed [7:0]  q_mem   [0:MAX_Q_ELEMS-1];
    logic signed [7:0]  k_mem   [0:MAX_KV_ELEMS-1];
    logic signed [7:0]  v_mem   [0:MAX_KV_ELEMS-1];
    logic signed [7:0]  g_mem   [0:MAX_Q_ELEMS-1];
    logic signed [7:0]  o_mem   [0:MAX_Q_ELEMS-1];
    logic signed [31:0] gm_mem  [0:63];
    logic signed [31:0] gl_mem  [0:63];
    logic signed [31:0] gofp_mem[0:2047];

    // Active dimensions for head-stride addressing in DMA model
    int cur_tq;
    int cur_tk;
    bit bp_enable;
    int bp_cyc;
    string out_dir;
    bit    has_out_dir;

    // Configurable backpressure + 2-stage pipelined DMA read responder
    logic        rd_p1_valid;
    logic [63:0] rd_p1_data;
    logic        xz_fail;

    assign dma_rd_req_ready = (!bp_enable) || ((bp_cyc % 5) != 0);
    assign dma_wr_ready     = (!bp_enable) || ((bp_cyc % 4) != 0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bp_cyc       <= 0;
            rd_p1_valid  <= 1'b0;
            rd_p1_data   <= 64'd0;
            dma_rd_valid <= 1'b0;
            dma_rd_data  <= 64'd0;
        end else begin
            bp_cyc       <= bp_cyc + 1;
            rd_p1_valid  <= dma_rd_req_valid && dma_rd_req_ready;
            dma_rd_valid <= rd_p1_valid;
            dma_rd_data  <= rd_p1_data;

            if (dma_rd_req_valid && dma_rd_req_ready) begin
                for (int c = 0; c < 8; c = c + 1) begin
                    int idx;
                    if (dma_rd_tensor == 2'd0) begin
                        idx = (dma_rd_head * cur_tq + dma_rd_row) * HEAD_DIM + dma_rd_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= q_mem[idx];
                    end else if (dma_rd_tensor == 2'd1) begin
                        idx = (dma_rd_head * cur_tk + dma_rd_row) * HEAD_DIM + dma_rd_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= k_mem[idx];
                    end else begin
                        idx = (dma_rd_head * cur_tk + dma_rd_row) * HEAD_DIM + dma_rd_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= v_mem[idx];
                    end
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (dma_wr_valid && dma_wr_ready) begin
            for (int c = 0; c < 8; c = c + 1) begin
                o_mem[(dma_wr_head * cur_tq + dma_wr_row) * HEAD_DIM + dma_wr_slice * 8 + c] <= dma_wr_data[c*8 +: 8];
            end
        end
    end

    // Continuous X/Z monitor after reset release
    always @(posedge clk) begin
        if (rst_n === 1'b1) begin
            if ((^busy === 1'bx) || (^done === 1'bx) || (^irq === 1'bx) ||
                (^dma_rd_req_valid === 1'bx) || (^dma_rd_ready === 1'bx) || (^dma_wr_valid === 1'bx)) begin
                $display("FAIL: X/Z detected on control outputs at time %0t", $time);
                xz_fail = 1'b1;
                $fatal(1);
            end
            if (dma_rd_req_valid && ((^dma_rd_tensor === 1'bx) || (^dma_rd_head === 1'bx) ||
                (^dma_rd_row === 1'bx) || (^dma_rd_slice === 1'bx))) begin
                $display("FAIL: X/Z detected on dma_rd_req payload at time %0t", $time);
                xz_fail = 1'b1;
                $fatal(1);
            end
            if (dma_wr_valid && ((^dma_wr_head === 1'bx) || (^dma_wr_row === 1'bx) ||
                (^dma_wr_slice === 1'bx) || (^dma_wr_data === 1'bx))) begin
                $display("FAIL: X/Z detected on dma_wr payload at time %0t", $time);
                xz_fail = 1'b1;
                $fatal(1);
            end
        end
    end

    task automatic dump_hex_i8(input string path, input int n_elems);
        int fd;
        fd = $fopen(path, "w");
        if (fd != 0) begin
            for (int i = 0; i < n_elems; i = i + 1) begin
                $fwrite(fd, "%02X\n", o_mem[i] & 8'hFF);
            end
            $fclose(fd);
        end
    endtask

    task automatic dump_internal_states(input string prefix, input int tq);
        int fd_m, fd_l, fd_ofp;
        fd_m   = $fopen({prefix, "_rtl_m.hex"}, "w");
        fd_l   = $fopen({prefix, "_rtl_l.hex"}, "w");
        fd_ofp = $fopen({prefix, "_rtl_ofp.hex"}, "w");
        if (fd_m != 0 && fd_l != 0 && fd_ofp != 0) begin
            for (int r = 0; r < tq; r = r + 1) begin
                logic [63:0] ml_w;
                ml_w = dut.u_bank_ml.mem[r];
                $fwrite(fd_m, "%08X\n", ml_w[31:0]);
                $fwrite(fd_l, "%08X\n", ml_w[63:32]);
                for (int cb = 0; cb < 4; cb = cb + 1) begin
                    logic [319:0] ow;
                    ow = dut.u_bank_oacc.mem[r * 4 + cb];
                    for (int lane = 0; lane < 8; lane = lane + 1) begin
                        $fwrite(fd_ofp, "%08X\n", ow[lane*40 +: 32]);
                    end
                end
            end
        end
        if (fd_m != 0)   $fclose(fd_m);
        if (fd_l != 0)   $fclose(fd_l);
        if (fd_ofp != 0) $fclose(fd_ofp);
    endtask

    task automatic run_single_head_case(
        input string       name,
        input string       dir,
        input int          tq,
        input int          tk,
        input int          q_off,
        input bit          causal,
        input logic [30:0] qk_m0,
        input logic [5:0]  qk_sh,
        input logic [30:0] out_m0,
        input logic [5:0]  out_sh,
        input bit          use_bp
    );
        int errs;
        int cyc;
        int n_q_elems;
        int n_kv_elems;

        n_q_elems  = tq * HEAD_DIM;
        n_kv_elems = tk * HEAD_DIM;
        cur_tq     = tq;
        cur_tk     = tk;
        bp_enable  = use_bp;

        $readmemh({dir, "/q_int8.hex"}, q_mem, 0, n_q_elems - 1);
        $readmemh({dir, "/k_int8.hex"}, k_mem, 0, n_kv_elems - 1);
        $readmemh({dir, "/v_int8.hex"}, v_mem, 0, n_kv_elems - 1);
        $readmemh({dir, "/golden_out.hex"}, g_mem, 0, n_q_elems - 1);
        $readmemh({dir, "/golden_m_int32.hex"}, gm_mem, 0, tq - 1);
        $readmemh({dir, "/golden_l_acc_int32.hex"}, gl_mem, 0, tq - 1);
        $readmemh({dir, "/golden_o_fp_int32.hex"}, gofp_mem, 0, n_q_elems - 1);

        for (int i = 0; i < MAX_Q_ELEMS; i = i + 1) o_mem[i] = 8'sd0;

        @(negedge clk);
        cfg_n_heads    = 2'd1;
        cfg_seq_len_q  = tq[10:0];
        cfg_seq_len_kv = tk[10:0];
        cfg_q_offset   = q_off[11:0];
        cfg_causal     = causal;
        cfg_qk_m0      = qk_m0;
        cfg_qk_shift   = qk_sh;
        cfg_out_m0     = out_m0;
        cfg_out_shift  = out_sh;
        cfg_out_zp     = 8'sd0;
        start          = 1'b1;
        @(negedge clk);
        start          = 1'b0;

        cyc = 0;
        while (!done && cyc < 500000) begin
            @(posedge clk);
            cyc = cyc + 1;
        end
        if (!done) begin
            $display("FAIL: TIMEOUT on %s", name);
            $fatal(1);
        end
        @(posedge clk);

        errs = 0;
        for (int i = 0; i < n_q_elems; i = i + 1) begin
            if (o_mem[i] !== g_mem[i]) begin
                if (errs < 10)
                    $display("MISMATCH %s O_int8[%0d]: got=%0d exp=%0d", name, i, o_mem[i], g_mem[i]);
                errs = errs + 1;
            end
        end
        for (int r = 0; r < tq; r = r + 1) begin
            logic signed [31:0] got_m, got_l;
            got_m = $signed(dut.u_bank_ml.mem[r][31:0]);
            got_l = $signed(dut.u_bank_ml.mem[r][63:32]);
            if (got_m !== gm_mem[r]) begin
                $display("MISMATCH %s m[%0d]: got=%0d exp=%0d", name, r, got_m, gm_mem[r]);
                errs = errs + 1;
            end
            if (got_l !== gl_mem[r]) begin
                $display("MISMATCH %s l_acc[%0d]: got=%0d exp=%0d", name, r, got_l, gl_mem[r]);
                errs = errs + 1;
            end
            for (int cb = 0; cb < 4; cb = cb + 1) begin
                for (int lane = 0; lane < 8; lane = lane + 1) begin
                    logic signed [31:0] got_ofp;
                    int idx;
                    idx = r * HEAD_DIM + cb * 8 + lane;
                    got_ofp = $signed(dut.u_bank_oacc.mem[r * 4 + cb][lane*40 +: 32]);
                    if (got_ofp !== gofp_mem[idx]) begin
                        if (errs < 10)
                            $display("MISMATCH %s O_fp[%0d]: got=%0d exp=%0d", name, idx, got_ofp, gofp_mem[idx]);
                        errs = errs + 1;
                    end
                end
            end
        end

        if (has_out_dir) begin
            dump_hex_i8({out_dir, "/", name, "_rtl_out.hex"}, n_q_elems);
            dump_internal_states({out_dir, "/", name}, tq);
        end

        $display("PASS_CASE %-26s cycles=%0d bp=%0d errs=%0d", name, cyc, use_bp, errs);
        if (errs != 0) $fatal(1);
    endtask

    task automatic run_multihead_h2_case(
        input string name,
        input string dir_h0,
        input string dir_h1,
        input int    tq,
        input int    tk,
        input int    q_off,
        input bit    causal,
        input logic [30:0] qk_m0,
        input logic [5:0]  qk_sh,
        input logic [30:0] out_m0,
        input logic [5:0]  out_sh,
        input bit    use_bp
    );
        int n_q_head, n_kv_head, errs, cyc;
        logic signed [7:0] tmp_q  [0:511];
        logic signed [7:0] tmp_k  [0:511];
        logic signed [7:0] tmp_v  [0:511];
        logic signed [7:0] tmp_g  [0:511];

        n_q_head  = tq * HEAD_DIM;
        n_kv_head = tk * HEAD_DIM;
        cur_tq    = tq;
        cur_tk    = tk;
        bp_enable = use_bp;

        // Head 0
        $readmemh({dir_h0, "/q_int8.hex"}, tmp_q, 0, n_q_head - 1);
        $readmemh({dir_h0, "/k_int8.hex"}, tmp_k, 0, n_kv_head - 1);
        $readmemh({dir_h0, "/v_int8.hex"}, tmp_v, 0, n_kv_head - 1);
        $readmemh({dir_h0, "/golden_out.hex"}, tmp_g, 0, n_q_head - 1);
        for (int i = 0; i < n_q_head; i = i + 1) begin
            q_mem[i] = tmp_q[i];
            g_mem[i] = tmp_g[i];
        end
        for (int i = 0; i < n_kv_head; i = i + 1) begin
            k_mem[i] = tmp_k[i];
            v_mem[i] = tmp_v[i];
        end

        // Head 1
        $readmemh({dir_h1, "/q_int8.hex"}, tmp_q, 0, n_q_head - 1);
        $readmemh({dir_h1, "/k_int8.hex"}, tmp_k, 0, n_kv_head - 1);
        $readmemh({dir_h1, "/v_int8.hex"}, tmp_v, 0, n_kv_head - 1);
        $readmemh({dir_h1, "/golden_out.hex"}, tmp_g, 0, n_q_head - 1);
        for (int i = 0; i < n_q_head; i = i + 1) begin
            q_mem[n_q_head + i] = tmp_q[i];
            g_mem[n_q_head + i] = tmp_g[i];
        end
        for (int i = 0; i < n_kv_head; i = i + 1) begin
            k_mem[n_kv_head + i] = tmp_k[i];
            v_mem[n_kv_head + i] = tmp_v[i];
        end

        for (int i = 0; i < MAX_Q_ELEMS; i = i + 1) o_mem[i] = 8'sd0;

        @(negedge clk);
        cfg_n_heads    = 2'd2;
        cfg_seq_len_q  = tq[10:0];
        cfg_seq_len_kv = tk[10:0];
        cfg_q_offset   = q_off[11:0];
        cfg_causal     = causal;
        cfg_qk_m0      = qk_m0;
        cfg_qk_shift   = qk_sh;
        cfg_out_m0     = out_m0;
        cfg_out_shift  = out_sh;
        cfg_out_zp     = 8'sd0;
        start          = 1'b1;
        @(negedge clk);
        start          = 1'b0;

        cyc = 0;
        while (!done && cyc < 500000) begin
            @(posedge clk);
            cyc = cyc + 1;
        end
        if (!done) begin
            $display("FAIL: TIMEOUT on %s", name);
            $fatal(1);
        end
        @(posedge clk);

        errs = 0;
        for (int i = 0; i < 2 * n_q_head; i = i + 1) begin
            if (o_mem[i] !== g_mem[i]) begin
                if (errs < 10)
                    $display("MISMATCH %s[%0d]: got=%0d exp=%0d", name, i, o_mem[i], g_mem[i]);
                errs = errs + 1;
            end
        end
        if (has_out_dir) begin
            dump_hex_i8({out_dir, "/", name, "_rtl_out.hex"}, 2 * n_q_head);
        end
        $display("PASS_CASE %-26s cycles=%0d bp=%0d errs=%0d", name, cyc, use_bp, errs);
        if (errs != 0) $fatal(1);
    endtask

    initial begin
        xz_fail     = 1'b0;
        has_out_dir = $value$plusargs("OUT_DIR=%s", out_dir);
        rst_n       = 1'b0;
        start       = 1'b0;
        bp_enable   = 1'b0;
        cur_tq      = 1;
        cur_tk      = 1;

        cfg_n_heads    = 2'd1;
        cfg_seq_len_q  = 11'd1;
        cfg_seq_len_kv = 11'd1;
        cfg_q_offset   = 12'sd0;
        cfg_causal     = 1'b1;
        cfg_qk_m0      = 31'd0;
        cfg_qk_shift   = 6'd0;
        cfg_out_m0     = 31'd0;
        cfg_out_shift  = 6'd0;
        cfg_out_zp     = 8'sd0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        // 7 exported Phase 1 cases (run back-to-back without reset; decode & back-to-back with DMA backpressure)
        run_single_head_case("decode_step", "model/vectors/decode_step", 1, 32, 31, 1'b1, 31'd1684590666, 6'd44, 31'd1073741824, 6'd45, 1'b1);
        run_single_head_case("prefill_causal", "model/vectors/prefill_causal", 16, 16, 0, 1'b1, 31'd1829159800, 6'd44, 31'd1073741824, 6'd45, 1'b1);
        run_single_head_case("corner_zeros", "model/vectors/corner_zeros", 8, 16, 8, 1'b1, 31'd1243955405, 6'd37, 31'd1073741824, 6'd45, 1'b0);
        run_single_head_case("corner_minmax", "model/vectors/corner_minmax", 8, 16, 8, 1'b1, 31'd1243955405, 6'd37, 31'd1073741824, 6'd45, 1'b1);
        run_single_head_case("corner_extreme_scores", "model/vectors/corner_extreme_scores", 8, 24, 16, 1'b1, 31'd1243955405, 6'd37, 31'd1073741824, 6'd45, 1'b1);
        run_single_head_case("corner_masked_row", "model/vectors/corner_masked_row", 4, 8, -1, 1'b1, 31'd1243955405, 6'd37, 31'd1073741824, 6'd45, 1'b0);
        run_single_head_case("corner_back_to_back_tiles", "model/vectors/corner_back_to_back_tiles", 11, 21, 10, 1'b1, 31'd1243955405, 6'd37, 31'd1073741824, 6'd45, 1'b1);

        // H=2 sequential multi-head without reset (head 0=minmax, head 1=zeros, then reversed)
        run_multihead_h2_case("multi_head_h2", "model/vectors/corner_minmax", "model/vectors/corner_zeros", 8, 16, 8, 1'b1, 31'd1243955405, 6'd37, 31'd1073741824, 6'd45, 1'b1);
        run_multihead_h2_case("multi_head_h2_rev", "model/vectors/corner_zeros", "model/vectors/corner_minmax", 8, 16, 8, 1'b1, 31'd1243955405, 6'd37, 31'd1073741824, 6'd45, 1'b1);

        // Final back-to-back decode_step after H=2 without reset
        run_single_head_case("decode_post_h2", "model/vectors/decode_step", 1, 32, 31, 1'b1, 31'd1684590666, 6'd44, 31'd1073741824, 6'd45, 1'b1);

        $display("ALL tb_attention_top_sv CASES PASSED (0 mismatches, 0 X/Z)");
        $finish;
    end
endmodule
