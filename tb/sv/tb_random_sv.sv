// Parameterized native SystemVerilog runner for randomized Phase 4 attention vectors.
// Reads q_int8.hex, k_int8.hex, v_int8.hex, golden_out.hex from +CASE_DIR,
// drives attention_top (including back-to-back second pass when +BACK_TO_BACK=1),
// checks 0 X/Z and 0 mismatches, and dumps rtl_out.hex for scripts/compare.py.
module tb_random_sv;
    localparam int HEAD_DIM     = 32;
    localparam int MAX_Q_ELEMS  = 8192;
    localparam int MAX_KV_ELEMS = 16384;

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

    logic signed [7:0] q_mem [0:MAX_Q_ELEMS-1];
    logic signed [7:0] k_mem [0:MAX_KV_ELEMS-1];
    logic signed [7:0] v_mem [0:MAX_KV_ELEMS-1];
    logic signed [7:0] g_mem [0:MAX_Q_ELEMS-1];
    logic signed [7:0] o_mem [0:MAX_Q_ELEMS-1];

    string case_dir;
    string out_hex;
    int    p_n_heads;
    int    p_tq;
    int    p_tk;
    int    p_q_offset;
    int    p_causal;
    longint unsigned p_qk_m0;
    int    p_qk_shift;
    longint unsigned p_out_m0;
    int    p_out_shift;
    int    p_out_zp;
    int    p_bp;
    int    p_seed;
    int    p_b2b;

    logic        rd_p1_valid;
    logic [63:0] rd_p1_data;
    logic [31:0] lfsr_r;

    assign dma_rd_req_ready = (p_bp == 0) || (lfsr_r[2:0] != 3'd0);
    assign dma_wr_ready     = (p_bp == 0) || (lfsr_r[4:3] != 2'd0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lfsr_r       <= (32'hACE1_0001 ^ p_seed) | 32'd1;
            rd_p1_valid  <= 1'b0;
            rd_p1_data   <= 64'd0;
            dma_rd_valid <= 1'b0;
            dma_rd_data  <= 64'd0;
        end else begin
            lfsr_r       <= {lfsr_r[30:0], lfsr_r[31] ^ lfsr_r[21] ^ lfsr_r[1] ^ lfsr_r[0]};
            rd_p1_valid  <= dma_rd_req_valid && dma_rd_req_ready;
            dma_rd_valid <= rd_p1_valid;
            dma_rd_data  <= rd_p1_data;

            if (dma_rd_req_valid && dma_rd_req_ready) begin
                for (int c = 0; c < 8; c = c + 1) begin
                    int idx;
                    if (dma_rd_tensor == 2'd0) begin
                        idx = (dma_rd_head * p_tq + dma_rd_row) * HEAD_DIM + dma_rd_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= q_mem[idx];
                    end else if (dma_rd_tensor == 2'd1) begin
                        idx = (dma_rd_head * p_tk + dma_rd_row) * HEAD_DIM + dma_rd_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= k_mem[idx];
                    end else begin
                        idx = (dma_rd_head * p_tk + dma_rd_row) * HEAD_DIM + dma_rd_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= v_mem[idx];
                    end
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (dma_wr_valid && dma_wr_ready) begin
            for (int c = 0; c < 8; c = c + 1) begin
                o_mem[(dma_wr_head * p_tq + dma_wr_row) * HEAD_DIM + dma_wr_slice * 8 + c] <= dma_wr_data[c*8 +: 8];
            end
        end
    end

    // Continuous X/Z monitor
    always @(posedge clk) begin
        if (rst_n === 1'b1) begin
            if ((^busy === 1'bx) || (^done === 1'bx) || (^irq === 1'bx) ||
                (^dma_rd_req_valid === 1'bx) || (^dma_rd_ready === 1'bx) || (^dma_wr_valid === 1'bx)) begin
                $display("FAIL: X/Z on control outputs at time %0t", $time);
                $fatal(1);
            end
            if (dma_wr_valid && ((^dma_wr_head === 1'bx) || (^dma_wr_row === 1'bx) ||
                (^dma_wr_slice === 1'bx) || (^dma_wr_data === 1'bx))) begin
                $display("FAIL: X/Z on dma_wr at time %0t", $time);
                $fatal(1);
            end
        end
    end

    task automatic execute_and_check(input int pass_id);
        int n_q_elems, cyc, errs, fd;
        n_q_elems = p_n_heads * p_tq * HEAD_DIM;
        for (int i = 0; i < MAX_Q_ELEMS; i = i + 1) o_mem[i] = 8'sd0;

        @(negedge clk);
        cfg_n_heads    = p_n_heads[1:0];
        cfg_seq_len_q  = p_tq[10:0];
        cfg_seq_len_kv = p_tk[10:0];
        cfg_q_offset   = p_q_offset[11:0];
        cfg_causal     = (p_causal != 0);
        cfg_qk_m0      = p_qk_m0[30:0];
        cfg_qk_shift   = p_qk_shift[5:0];
        cfg_out_m0     = p_out_m0[30:0];
        cfg_out_shift  = p_out_shift[5:0];
        cfg_out_zp     = p_out_zp[7:0];
        start          = 1'b1;
        @(negedge clk);
        start          = 1'b0;

        cyc = 0;
        while (!done && cyc < 1000000) begin
            @(posedge clk);
            cyc = cyc + 1;
        end
        if (!done) begin
            $display("FAIL: TIMEOUT on %s pass=%0d", case_dir, pass_id);
            $fatal(1);
        end
        @(posedge clk);

        errs = 0;
        for (int i = 0; i < n_q_elems; i = i + 1) begin
            if (o_mem[i] !== g_mem[i]) begin
                if (errs < 8)
                    $display("MISMATCH %s pass=%0d [%0d]: got=%0d exp=%0d", case_dir, pass_id, i, o_mem[i], g_mem[i]);
                errs = errs + 1;
            end
        end

        if (pass_id == 0) begin
            fd = $fopen(out_hex, "w");
            if (fd == 0) begin
                $display("FAIL: could not open output hex %s", out_hex);
                $fatal(1);
            end
            for (int i = 0; i < n_q_elems; i = i + 1) begin
                $fwrite(fd, "%02X\n", o_mem[i] & 8'hFF);
            end
            $fclose(fd);
        end

        $display("PASS_RANDOM dir=%s pass=%0d H=%0d Tq=%0d Tk=%0d causal=%0d cycles=%0d errs=%0d",
                 case_dir, pass_id, p_n_heads, p_tq, p_tk, p_causal, cyc, errs);
        if (errs != 0) $fatal(1);
    endtask

    initial begin
        int n_q_elems, n_kv_elems;

        if (!$value$plusargs("CASE_DIR=%s", case_dir))   case_dir   = "model/vectors/decode_step";
        if (!$value$plusargs("OUT_HEX=%s", out_hex))     out_hex    = {case_dir, "/rtl_out.hex"};
        if (!$value$plusargs("N_HEADS=%d", p_n_heads))   p_n_heads  = 1;
        if (!$value$plusargs("TQ=%d", p_tq))             p_tq       = 1;
        if (!$value$plusargs("TK=%d", p_tk))             p_tk       = 32;
        if (!$value$plusargs("Q_OFFSET=%d", p_q_offset)) p_q_offset = p_tk - p_tq;
        if (!$value$plusargs("CAUSAL=%d", p_causal))     p_causal   = 1;
        if (!$value$plusargs("QK_M0=%d", p_qk_m0))       p_qk_m0    = 64'd1684590666;
        if (!$value$plusargs("QK_SHIFT=%d", p_qk_shift)) p_qk_shift = 44;
        if (!$value$plusargs("OUT_M0=%d", p_out_m0))     p_out_m0   = 64'd1073741824;
        if (!$value$plusargs("OUT_SHIFT=%d", p_out_shift)) p_out_shift = 45;
        if (!$value$plusargs("OUT_ZP=%d", p_out_zp))     p_out_zp   = 0;
        if (!$value$plusargs("BACKPRESSURE=%d", p_bp))   p_bp       = 1;
        if (!$value$plusargs("SEED=%d", p_seed))         p_seed     = 1;
        if (!$value$plusargs("BACK_TO_BACK=%d", p_b2b))  p_b2b      = 0;

        n_q_elems  = p_n_heads * p_tq * HEAD_DIM;
        n_kv_elems = p_n_heads * p_tk * HEAD_DIM;
        $readmemh({case_dir, "/q_int8.hex"}, q_mem, 0, n_q_elems - 1);
        $readmemh({case_dir, "/k_int8.hex"}, k_mem, 0, n_kv_elems - 1);
        $readmemh({case_dir, "/v_int8.hex"}, v_mem, 0, n_kv_elems - 1);
        $readmemh({case_dir, "/golden_out.hex"}, g_mem, 0, n_q_elems - 1);

        rst_n = 1'b0;
        start = 1'b0;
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

        execute_and_check(0);
        if (p_b2b != 0) begin
            execute_and_check(1);
        end
        $finish;
    end
endmodule
