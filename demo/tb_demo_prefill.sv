// Lightweight demo testbench for EdgeDecode causal prefill (prefill_causal: Tq=16, Tk=16).
// Applies light DMA backpressure and dumps a strictly scoped VCD of key control,
// DMA handshake, systolic array, and softmax signals to demo/out/demo_prefill.vcd.
module tb_demo_prefill;
    localparam int HEAD_DIM     = 32;
    localparam int TQ           = 16;
    localparam int TK           = 16;
    localparam int N_Q_ELEMS    = TQ * HEAD_DIM;
    localparam int N_KV_ELEMS   = TK * HEAD_DIM;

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

    logic signed [7:0]  q_mem   [0:N_Q_ELEMS-1];
    logic signed [7:0]  k_mem   [0:N_KV_ELEMS-1];
    logic signed [7:0]  v_mem   [0:N_KV_ELEMS-1];
    logic signed [7:0]  g_mem   [0:N_Q_ELEMS-1];
    logic signed [7:0]  o_mem   [0:N_Q_ELEMS-1];
    logic signed [31:0] gm_mem  [0:TQ-1];
    logic signed [31:0] gl_mem  [0:TQ-1];
    logic signed [31:0] gofp_mem[0:N_Q_ELEMS-1];

    // Light periodic DMA backpressure (stall 1 cycle every 7 rd reqs, every 5 wr beats)
    int          bp_cyc;
    logic        rd_p1_valid;
    logic [63:0] rd_p1_data;
    string       vcd_path;

    assign dma_rd_req_ready = ((bp_cyc % 7) != 0);
    assign dma_wr_ready     = ((bp_cyc % 5) != 0);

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
                        idx = dma_rd_row * HEAD_DIM + dma_rd_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= q_mem[idx];
                    end else if (dma_rd_tensor == 2'd1) begin
                        idx = dma_rd_row * HEAD_DIM + dma_rd_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= k_mem[idx];
                    end else begin
                        idx = dma_rd_row * HEAD_DIM + dma_rd_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= v_mem[idx];
                    end
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (dma_wr_valid && dma_wr_ready) begin
            for (int c = 0; c < 8; c = c + 1) begin
                o_mem[dma_wr_row * HEAD_DIM + dma_wr_slice * 8 + c] <= dma_wr_data[c*8 +: 8];
            end
        end
    end

    // Continuous X/Z check after reset release
    always @(posedge clk) begin
        if (rst_n === 1'b1) begin
            if ((^busy === 1'bx) || (^done === 1'bx) || (^irq === 1'bx) ||
                (^dma_rd_req_valid === 1'bx) || (^dma_rd_ready === 1'bx) || (^dma_wr_valid === 1'bx)) begin
                $display("FAIL: X/Z detected on control outputs at time %0t", $time);
                $fatal(1);
            end
        end
    end

    initial begin
        int cyc;
        int errs;

        if (!$value$plusargs("VCD_PATH=%s", vcd_path)) begin
            vcd_path = "demo/out/demo_prefill.vcd";
        end

        $dumpfile(vcd_path);
        $dumpvars(0,
            clk,
            rst_n,
            start,
            dut.u_ctrl.state,
            dut.state_dbg,
            dma_rd_req_valid,
            dma_rd_req_ready,
            dma_rd_valid,
            dma_rd_ready,
            dma_wr_valid,
            dma_wr_ready,
            dut.sa_mode,
            dut.sa_start,
            dut.sa_done,
            dut.sm_start,
            dut.sm_done,
            done
        );

        $readmemh("model/vectors/prefill_causal/q_int8.hex", q_mem, 0, N_Q_ELEMS - 1);
        $readmemh("model/vectors/prefill_causal/k_int8.hex", k_mem, 0, N_KV_ELEMS - 1);
        $readmemh("model/vectors/prefill_causal/v_int8.hex", v_mem, 0, N_KV_ELEMS - 1);
        $readmemh("model/vectors/prefill_causal/golden_out.hex", g_mem, 0, N_Q_ELEMS - 1);
        $readmemh("model/vectors/prefill_causal/golden_m_int32.hex", gm_mem, 0, TQ - 1);
        $readmemh("model/vectors/prefill_causal/golden_l_acc_int32.hex", gl_mem, 0, TQ - 1);
        $readmemh("model/vectors/prefill_causal/golden_o_fp_int32.hex", gofp_mem, 0, N_Q_ELEMS - 1);
        for (int i = 0; i < N_Q_ELEMS; i = i + 1) o_mem[i] = 8'sd0;

        rst_n          = 1'b0;
        start          = 1'b0;
        cfg_n_heads    = 2'd1;
        cfg_seq_len_q  = TQ[10:0];
        cfg_seq_len_kv = TK[10:0];
        cfg_q_offset   = 12'sd0;
        cfg_causal     = 1'b1;
        cfg_qk_m0      = 31'd1829159800;
        cfg_qk_shift   = 6'd44;
        cfg_out_m0     = 31'd1073741824;
        cfg_out_shift  = 6'd45;
        cfg_out_zp     = 8'sd0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (3) @(posedge clk);

        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        cyc = 0;
        while (!done && cyc < 500000) begin
            @(posedge clk);
            cyc = cyc + 1;
        end
        if (!done) begin
            $display("FAIL: TIMEOUT on prefill_causal");
            $fatal(1);
        end
        repeat (4) @(posedge clk);

        errs = 0;
        for (int i = 0; i < N_Q_ELEMS; i = i + 1) begin
            if (o_mem[i] !== g_mem[i]) begin
                if (errs < 10)
                    $display("MISMATCH prefill_causal O_int8[%0d]: got=%0d exp=%0d", i, o_mem[i], g_mem[i]);
                errs = errs + 1;
            end
        end
        for (int r = 0; r < TQ; r = r + 1) begin
            logic signed [31:0] got_m, got_l;
            got_m = $signed(dut.u_bank_ml.mem[r][31:0]);
            got_l = $signed(dut.u_bank_ml.mem[r][63:32]);
            if (got_m !== gm_mem[r]) errs = errs + 1;
            if (got_l !== gl_mem[r]) errs = errs + 1;
            for (int cb = 0; cb < 4; cb = cb + 1) begin
                for (int lane = 0; lane < 8; lane = lane + 1) begin
                    logic signed [31:0] got_ofp;
                    got_ofp = $signed(dut.u_bank_oacc.mem[r * 4 + cb][lane*40 +: 32]);
                    if (got_ofp !== gofp_mem[r * HEAD_DIM + cb * 8 + lane]) errs = errs + 1;
                end
            end
        end

        $display("PASS_DEMO prefill_causal cycles=%0d errs=%0d vcd=%s", cyc, errs, vcd_path);
        if (errs != 0) $fatal(1);
        $finish;
    end
endmodule
