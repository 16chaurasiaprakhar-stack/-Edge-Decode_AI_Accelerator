// Host-style native SystemVerilog testbench for rtl/attention_axis_wrapper.sv.
// Programs CSR registers, serves Q/K/V over AXI-Stream read channels with
// backpressure, captures O over AXI-Stream write channel (checking tlast),
// and checks bit-exact parity against golden hex files for decode_step and
// prefill_causal.
module tb_axis_wrapper_sv;
    localparam int HEAD_DIM     = 32;
    localparam int MAX_Q_ELEMS  = 1024;
    localparam int MAX_KV_ELEMS = 2048;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic        rst_n;

    // CSR interface
    logic        cfg_wr_en;
    logic [3:0]  cfg_wr_addr;
    logic [31:0] cfg_wr_data;
    logic        cfg_rd_en;
    logic [3:0]  cfg_rd_addr;
    logic [31:0] cfg_rd_data;
    logic        irq;

    // AXI-Stream read request
    logic        m_axis_rd_req_tvalid;
    logic        m_axis_rd_req_tready;
    logic [31:0] m_axis_rd_req_tdata;
    logic        m_axis_rd_req_tlast;

    // AXI-Stream read data
    logic        s_axis_rd_tvalid;
    logic        s_axis_rd_tready;
    logic [63:0] s_axis_rd_tdata;
    logic        s_axis_rd_tlast;

    // AXI-Stream write data
    logic        m_axis_wr_tvalid;
    logic        m_axis_wr_tready;
    logic [63:0] m_axis_wr_tdata;
    logic [14:0] m_axis_wr_tuser;
    logic        m_axis_wr_tlast;

    attention_axis_wrapper dut (
        .aclk                 (clk),
        .aresetn              (rst_n),
        .cfg_wr_en            (cfg_wr_en),
        .cfg_wr_addr          (cfg_wr_addr),
        .cfg_wr_data          (cfg_wr_data),
        .cfg_rd_en            (cfg_rd_en),
        .cfg_rd_addr          (cfg_rd_addr),
        .cfg_rd_data          (cfg_rd_data),
        .irq                  (irq),
        .m_axis_rd_req_tvalid (m_axis_rd_req_tvalid),
        .m_axis_rd_req_tready (m_axis_rd_req_tready),
        .m_axis_rd_req_tdata  (m_axis_rd_req_tdata),
        .m_axis_rd_req_tlast  (m_axis_rd_req_tlast),
        .s_axis_rd_tvalid     (s_axis_rd_tvalid),
        .s_axis_rd_tready     (s_axis_rd_tready),
        .s_axis_rd_tdata      (s_axis_rd_tdata),
        .s_axis_rd_tlast      (s_axis_rd_tlast),
        .m_axis_wr_tvalid     (m_axis_wr_tvalid),
        .m_axis_wr_tready     (m_axis_wr_tready),
        .m_axis_wr_tdata      (m_axis_wr_tdata),
        .m_axis_wr_tuser      (m_axis_wr_tuser),
        .m_axis_wr_tlast      (m_axis_wr_tlast)
    );

    logic signed [7:0] q_mem [0:MAX_Q_ELEMS-1];
    logic signed [7:0] k_mem [0:MAX_KV_ELEMS-1];
    logic signed [7:0] v_mem [0:MAX_KV_ELEMS-1];
    logic signed [7:0] g_mem [0:MAX_Q_ELEMS-1];
    logic signed [7:0] o_mem [0:MAX_Q_ELEMS-1];

    int  cur_tq;
    int  cur_tk;
    int  bp_cyc;
    int  wr_beats_seen;
    int  tlast_count;
    bit  tlast_on_final_ok;
    int  expected_wr_beats;

    // 2-stage pipelined AXI-Stream read responder with backpressure
    logic        rd_p1_valid;
    logic [63:0] rd_p1_data;
    logic [1:0]  req_tensor;
    logic [1:0]  req_head;
    logic [10:0] req_row;
    logic [1:0]  req_slice;
    logic [1:0]  wr_head;
    logic [10:0] wr_row;
    logic [1:0]  wr_slice;

    assign req_tensor = m_axis_rd_req_tdata[16:15];
    assign req_head   = m_axis_rd_req_tdata[14:13];
    assign req_row    = m_axis_rd_req_tdata[12:2];
    assign req_slice  = m_axis_rd_req_tdata[1:0];

    assign wr_head    = m_axis_wr_tuser[14:13];
    assign wr_row     = m_axis_wr_tuser[12:2];
    assign wr_slice   = m_axis_wr_tuser[1:0];

    assign m_axis_rd_req_tready = ((bp_cyc % 5) != 0);
    assign m_axis_wr_tready     = ((bp_cyc % 4) != 0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bp_cyc           <= 0;
            rd_p1_valid      <= 1'b0;
            rd_p1_data       <= 64'd0;
            s_axis_rd_tvalid <= 1'b0;
            s_axis_rd_tdata  <= 64'd0;
            s_axis_rd_tlast  <= 1'b0;
        end else begin
            bp_cyc           <= bp_cyc + 1;
            rd_p1_valid      <= m_axis_rd_req_tvalid && m_axis_rd_req_tready;
            s_axis_rd_tvalid <= rd_p1_valid;
            s_axis_rd_tdata  <= rd_p1_data;
            s_axis_rd_tlast  <= rd_p1_valid;

            if (m_axis_rd_req_tvalid && m_axis_rd_req_tready) begin
                for (int c = 0; c < 8; c = c + 1) begin
                    int idx;
                    if (req_tensor == 2'd0) begin
                        idx = (req_head * cur_tq + req_row) * HEAD_DIM + req_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= q_mem[idx];
                    end else if (req_tensor == 2'd1) begin
                        idx = (req_head * cur_tk + req_row) * HEAD_DIM + req_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= k_mem[idx];
                    end else begin
                        idx = (req_head * cur_tk + req_row) * HEAD_DIM + req_slice * 8 + c;
                        rd_p1_data[c*8 +: 8] <= v_mem[idx];
                    end
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst_n && m_axis_wr_tvalid && m_axis_wr_tready) begin
            for (int c = 0; c < 8; c = c + 1) begin
                o_mem[(wr_head * cur_tq + wr_row) * HEAD_DIM + wr_slice * 8 + c] <= m_axis_wr_tdata[c*8 +: 8];
            end
            if (m_axis_wr_tlast) begin
                tlast_count <= tlast_count + 1;
                if ((wr_beats_seen + 1) == expected_wr_beats) begin
                    tlast_on_final_ok <= 1'b1;
                end
            end
            wr_beats_seen <= wr_beats_seen + 1;
        end
    end

    // X/Z protocol monitor after reset
    always @(posedge clk) begin
        if (rst_n === 1'b1) begin
            if ((^m_axis_rd_req_tvalid === 1'bx) || (^m_axis_wr_tvalid === 1'bx) ||
                (^s_axis_rd_tready === 1'bx) || (^irq === 1'bx)) begin
                $display("FAIL: X/Z on AXI-Stream control at time %0t", $time);
                $fatal(1);
            end
            if (m_axis_rd_req_tvalid && ((^m_axis_rd_req_tdata === 1'bx) || (^m_axis_rd_req_tlast === 1'bx))) begin
                $display("FAIL: X/Z on m_axis_rd_req payload at time %0t", $time);
                $fatal(1);
            end
            if (m_axis_wr_tvalid && ((^m_axis_wr_tdata === 1'bx) || (^m_axis_wr_tuser === 1'bx) || (^m_axis_wr_tlast === 1'bx))) begin
                $display("FAIL: X/Z on m_axis_wr payload at time %0t", $time);
                $fatal(1);
            end
        end
    end

    task automatic csr_write(input logic [3:0] addr, input logic [31:0] data);
        begin
            @(negedge clk);
            cfg_wr_en   = 1'b1;
            cfg_wr_addr = addr;
            cfg_wr_data = data;
            @(posedge clk);
            @(negedge clk);
            cfg_wr_en   = 1'b0;
        end
    endtask

    task automatic csr_read(input logic [3:0] addr, output logic [31:0] data);
        begin
            @(negedge clk);
            cfg_rd_en   = 1'b1;
            cfg_rd_addr = addr;
            @(posedge clk);
            #1;
            data = cfg_rd_data;
            @(negedge clk);
            cfg_rd_en   = 1'b0;
        end
    endtask

    task automatic run_axis_case(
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
        input int          max_cycles,
        output int         case_errs
    );
        int          n_q_elems;
        int          n_kv_elems;
        int          cyc;
        logic [31:0] geom_word;
        logic [31:0] status_word;
        logic [31:0] rd_back;

        n_q_elems         = tq * HEAD_DIM;
        n_kv_elems        = tk * HEAD_DIM;
        cur_tq            = tq;
        cur_tk            = tk;
        expected_wr_beats = tq * 4;
        wr_beats_seen     = 0;
        tlast_count       = 0;
        tlast_on_final_ok = 1'b0;
        case_errs         = 0;

        $readmemh({dir, "/q_int8.hex"}, q_mem, 0, n_q_elems - 1);
        $readmemh({dir, "/k_int8.hex"}, k_mem, 0, n_kv_elems - 1);
        $readmemh({dir, "/v_int8.hex"}, v_mem, 0, n_kv_elems - 1);
        $readmemh({dir, "/golden_out.hex"}, g_mem, 0, n_q_elems - 1);
        for (int i = 0; i < MAX_Q_ELEMS; i = i + 1) o_mem[i] = 8'sd0;

        // Program CSR registers (1..7)
        geom_word = {5'd0, causal, tk[10:0], tq[10:0], 2'd0, 2'd1};
        csr_write(4'h1, geom_word);
        csr_write(4'h2, {{20{q_off[11]}}, q_off[11:0]});
        csr_write(4'h3, {1'b0, qk_m0});
        csr_write(4'h4, {26'd0, qk_sh});
        csr_write(4'h5, {1'b0, out_m0});
        csr_write(4'h6, {26'd0, out_sh});
        csr_write(4'h7, 32'd0);

        // Quick readback check on geometry CSR
        csr_read(4'h1, rd_back);
        if (rd_back !== geom_word) begin
            $display("FAIL %s: CSR geom readback got=0x%08h exp=0x%08h", name, rd_back, geom_word);
            case_errs = case_errs + 1;
        end

        // Launch run via CTRL.start (bit 0)
        csr_write(4'h0, 32'h0000_0001);

        // Verify mid-run CSR write-protection (attempt corrupting GEOMETRY/Q_OFFSET/M0/shift/zp while busy)
        repeat (4) @(posedge clk);
        csr_read(4'h0, status_word);
        if (status_word[0]) begin
            csr_write(4'h1, {5'd0, ~causal, 11'd1, 11'd2, 2'd0, 2'd2});
            csr_write(4'h2, 32'h0000_07FF);
            csr_write(4'h3, 32'h0000_0001);
            csr_write(4'h4, 32'h0000_0001);
            csr_write(4'h5, 32'h0000_0001);
            csr_write(4'h6, 32'h0000_0001);
            csr_write(4'h7, 32'h0000_007F);
            csr_read(4'h1, rd_back);
            if (rd_back !== geom_word) begin
                $display("FAIL %s: CSR geom mutated while busy! got=0x%08h exp=0x%08h", name, rd_back, geom_word);
                case_errs = case_errs + 1;
            end
        end

        // Poll status register (0x0) bit[1] = done_sticky
        cyc = 0;
        status_word = 32'd0;
        while (!status_word[1] && cyc < max_cycles) begin
            csr_read(4'h0, status_word);
            cyc = cyc + 2;
        end

        if (!status_word[1]) begin
            $display("FAIL %s: timed out after %0d cycles", name, cyc);
            case_errs = case_errs + 1;
        end

        if (!irq) begin
            $display("FAIL %s: sticky irq not asserted on completion", name);
            case_errs = case_errs + 1;
        end

        if (wr_beats_seen !== expected_wr_beats) begin
            $display("FAIL %s: wr_beats got=%0d exp=%0d", name, wr_beats_seen, expected_wr_beats);
            case_errs = case_errs + 1;
        end

        if (tlast_count !== 1 || !tlast_on_final_ok) begin
            $display("FAIL %s: m_axis_wr_tlast count=%0d on_final_ok=%0d", name, tlast_count, tlast_on_final_ok);
            case_errs = case_errs + 1;
        end

        // Bit-exact output comparison against golden_out.hex
        for (int i = 0; i < n_q_elems; i = i + 1) begin
            if ((^o_mem[i] === 1'bx) || (o_mem[i] !== g_mem[i])) begin
                $display("FAIL %s: O[%0d] got=%02h (%0d) exp=%02h (%0d)",
                         name, i, o_mem[i] & 8'hFF, o_mem[i], g_mem[i] & 8'hFF, g_mem[i]);
                case_errs = case_errs + 1;
            end
        end

        // Clear sticky done/irq via W1C (bit 1)
        csr_write(4'h0, 32'h0000_0002);
        csr_read(4'h0, status_word);
        if (status_word[1] !== 1'b0 || status_word[2] !== 1'b0 || irq !== 1'b0) begin
            $display("FAIL %s: W1C clear failed (status=0x%08h irq=%0b)", name, status_word, irq);
            case_errs = case_errs + 1;
        end

        if (case_errs == 0) begin
            $display("PASS %s (%0d elems, %0d wr beats, tlast OK, ~%0d cyc)",
                     name, n_q_elems, wr_beats_seen, cyc);
        end
    endtask

    initial begin
        int total_errs;
        int c_errs;

        rst_n       = 1'b0;
        cfg_wr_en   = 1'b0;
        cfg_wr_addr = 4'd0;
        cfg_wr_data = 32'd0;
        cfg_rd_en   = 1'b0;
        cfg_rd_addr = 4'd0;
        cur_tq      = 1;
        cur_tk      = 1;
        expected_wr_beats = 0;
        wr_beats_seen     = 0;
        tlast_count       = 0;
        tlast_on_final_ok = 1'b0;
        total_errs        = 0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        run_axis_case(
            "decode_step",
            "model/vectors/decode_step",
            1, 32, 31, 1'b1,
            31'd1684590666, 6'd44,
            31'd1073741824, 6'd45,
            40000, c_errs
        );
        total_errs = total_errs + c_errs;

        run_axis_case(
            "prefill_causal",
            "model/vectors/prefill_causal",
            16, 16, 0, 1'b1,
            31'd1829159800, 6'd44,
            31'd1073741824, 6'd45,
            200000, c_errs
        );
        total_errs = total_errs + c_errs;

        if (total_errs == 0) begin
            $display("tb_axis_wrapper_sv PASSED (2/2 cases, 0 errors, 0 X/Z)");
        end else begin
            $display("tb_axis_wrapper_sv FAILED (%0d errors)", total_errs);
            $fatal(1);
        end
        $finish;
    end
endmodule : tb_axis_wrapper_sv
