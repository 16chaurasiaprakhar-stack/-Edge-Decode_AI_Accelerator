// AXI-Stream + simple CSR register wrapper around attention_top.
// Leaves attention_top.sv unmodified and maps:
//   - Config/status ports -> word-addressed CSR interface (addr 0x0..0x7)
//   - DMA read request    -> 32-bit AXI-Stream master (m_axis_rd_req_*)
//   - DMA read data (64b) -> 64-bit AXI-Stream slave  (s_axis_rd_*)
//   - DMA write data (64b)-> 64-bit AXI-Stream master (m_axis_wr_*)
//
// CSR Register Map (word address):
//   0x0 RW  CTRL / STATUS:
//             Write: bit[0] = start (accepted when !busy && !done)
//                    bit[1] = clear done_sticky (W1C)
//             Read : bit[0] = busy, bit[1] = done_sticky,
//                    bit[2] = irq_sticky, bit[3] = start_pending
//   0x1 RW  GEOMETRY:
//             [1:0]   = cfg_n_heads
//             [14:4]  = cfg_seq_len_q
//             [25:15] = cfg_seq_len_kv
//             [26]    = cfg_causal
//   0x2 RW  Q_OFFSET: [11:0]  = signed cfg_q_offset
//   0x3 RW  QK_M0:    [30:0]  = cfg_qk_m0
//   0x4 RW  QK_SHIFT: [5:0]   = cfg_qk_shift
//   0x5 RW  OUT_M0:   [30:0]  = cfg_out_m0
//   0x6 RW  OUT_SHIFT:[5:0]   = cfg_out_shift
//   0x7 RW  OUT_ZP:   [7:0]   = signed cfg_out_zp
//
// AXI-Stream Sideband Payload Formats:
//   m_axis_rd_req_tdata[31:0] = {15'd0, tensor[1:0], head[1:0], row[10:0], slice[1:0]}
//   m_axis_wr_tuser[14:0]     = {head[1:0], row[10:0], slice[1:0]}
module attention_axis_wrapper #(
    parameter bit SYNC_START = 1'b0
) (
    input  logic        aclk,
    input  logic        aresetn,

    // Simple word-addressed CSR register interface
    input  logic        cfg_wr_en,
    input  logic [3:0]  cfg_wr_addr,
    input  logic [31:0] cfg_wr_data,
    input  logic        cfg_rd_en,
    input  logic [3:0]  cfg_rd_addr,
    output logic [31:0] cfg_rd_data,

    // Status interrupt output
    output logic        irq,

    // AXI-Stream Master: 32-bit Read Request descriptor (1 beat per 64-bit tensor slice)
    output logic        m_axis_rd_req_tvalid,
    input  logic        m_axis_rd_req_tready,
    output logic [31:0] m_axis_rd_req_tdata,
    output logic        m_axis_rd_req_tlast,

    // AXI-Stream Slave: 64-bit Read Data (8 x int8 elements per beat)
    input  logic        s_axis_rd_tvalid,
    output logic        s_axis_rd_tready,
    input  logic [63:0] s_axis_rd_tdata,
    input  logic        s_axis_rd_tlast,

    // AXI-Stream Master: 64-bit Write Data (8 x int8 O elements per beat)
    output logic        m_axis_wr_tvalid,
    input  logic        m_axis_wr_tready,
    output logic [63:0] m_axis_wr_tdata,
    output logic [14:0] m_axis_wr_tuser,
    output logic        m_axis_wr_tlast
);
    import pkg_params::*;

    // CSR configuration registers
    logic [1:0]               reg_n_heads;
    logic [10:0]              reg_seq_len_q;
    logic [10:0]              reg_seq_len_kv;
    logic signed [11:0]       reg_q_offset;
    logic                     reg_causal;
    logic [DYADIC_M0_BITS-1:0]    reg_qk_m0;
    logic [DYADIC_SHIFT_BITS-1:0] reg_qk_shift;
    logic [DYADIC_M0_BITS-1:0]    reg_out_m0;
    logic [DYADIC_SHIFT_BITS-1:0] reg_out_shift;
    logic signed [DATA_WIDTH-1:0] reg_out_zp;

    logic start_r;
    logic done_sticky_r;
    logic irq_sticky_r;

    // Write-stream beat counter for m_axis_wr_tlast generation
    // Max beats for T <= 1984, H <= 2, HEAD_DIM = 32 (4 beats/row): 2 * 1984 * 4 = 15,872 (14 bits)
    logic [13:0] total_wr_beats_r;
    logic [13:0] wr_beat_cnt_r;

    // Core wires
    logic        core_busy;
    logic        core_done;
    logic        core_irq;
    logic [1:0]  dma_rd_tensor;
    logic [1:0]  dma_rd_head;
    logic [10:0] dma_rd_row;
    logic [1:0]  dma_rd_slice;
    logic [1:0]  dma_wr_head;
    logic [10:0] dma_wr_row;
    logic [1:0]  dma_wr_slice;

    // Unused sideband consumer sink to avoid lint warnings on s_axis_rd_tlast
    logic _unused_rd_tlast;
    assign _unused_rd_tlast = s_axis_rd_tlast;

    // CSR write & handshake control
    // Note: aresetn must deassert synchronously to aclk (standard AXI-Stream contract),
    // matching the wrapper CSR domain with u_core's internal 2-FF rst_sync_ff1/ff2.
    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            reg_n_heads      <= 2'd0;
            reg_seq_len_q    <= 11'd0;
            reg_seq_len_kv   <= 11'd0;
            reg_q_offset     <= 12'sd0;
            reg_causal       <= 1'b0;
            reg_qk_m0        <= '0;
            reg_qk_shift     <= '0;
            reg_out_m0       <= '0;
            reg_out_shift    <= '0;
            reg_out_zp       <= '0;
            start_r          <= 1'b0;
            done_sticky_r    <= 1'b0;
            irq_sticky_r     <= 1'b0;
            total_wr_beats_r <= 14'd0;
            wr_beat_cnt_r    <= 14'd0;
        end else begin
            // Auto-deassert start once core accepts it so ST_DONE returns cleanly to ST_IDLE
            if (start_r && (core_busy || core_done)) begin
                start_r <= 1'b0;
            end

            if (core_done) begin
                done_sticky_r <= 1'b1;
            end
            if (core_irq) begin
                irq_sticky_r <= 1'b1;
            end

            if (m_axis_wr_tvalid && m_axis_wr_tready) begin
                wr_beat_cnt_r <= wr_beat_cnt_r + 14'd1;
            end

            if (cfg_wr_en) begin
                case (cfg_wr_addr)
                    4'h0: begin
                        if (cfg_wr_data[1]) begin
                            done_sticky_r <= 1'b0;
                            irq_sticky_r  <= 1'b0;
                        end
                        if (cfg_wr_data[0] && !core_busy && !core_done && !start_r) begin
                            start_r          <= 1'b1;
                            done_sticky_r    <= 1'b0;
                            irq_sticky_r     <= 1'b0;
                            wr_beat_cnt_r    <= 14'd0;
                            total_wr_beats_r <= ({12'd0, reg_n_heads} * {3'd0, reg_seq_len_q}) << 2;
                        end
                    end
                    4'h1: if (!core_busy && !core_done && !start_r) begin
                        reg_n_heads    <= cfg_wr_data[1:0];
                        reg_seq_len_q  <= cfg_wr_data[14:4];
                        reg_seq_len_kv <= cfg_wr_data[25:15];
                        reg_causal     <= cfg_wr_data[26];
                    end
                    4'h2: if (!core_busy && !core_done && !start_r) reg_q_offset  <= $signed(cfg_wr_data[11:0]);
                    4'h3: if (!core_busy && !core_done && !start_r) reg_qk_m0     <= cfg_wr_data[DYADIC_M0_BITS-1:0];
                    4'h4: if (!core_busy && !core_done && !start_r) reg_qk_shift  <= cfg_wr_data[DYADIC_SHIFT_BITS-1:0];
                    4'h5: if (!core_busy && !core_done && !start_r) reg_out_m0    <= cfg_wr_data[DYADIC_M0_BITS-1:0];
                    4'h6: if (!core_busy && !core_done && !start_r) reg_out_shift <= cfg_wr_data[DYADIC_SHIFT_BITS-1:0];
                    4'h7: if (!core_busy && !core_done && !start_r) reg_out_zp    <= $signed(cfg_wr_data[DATA_WIDTH-1:0]);
                    default: ;
                endcase
            end
        end
    end

    // CSR readback (registered on cfg_rd_en)
    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            cfg_rd_data <= 32'd0;
        end else if (cfg_rd_en) begin
            case (cfg_rd_addr)
                4'h0: cfg_rd_data <= {28'd0, start_r, irq_sticky_r, done_sticky_r, core_busy};
                4'h1: cfg_rd_data <= {5'd0, reg_causal, reg_seq_len_kv, reg_seq_len_q, 2'd0, reg_n_heads};
                4'h2: cfg_rd_data <= {{20{reg_q_offset[11]}}, reg_q_offset};
                4'h3: cfg_rd_data <= {1'b0, reg_qk_m0};
                4'h4: cfg_rd_data <= {26'd0, reg_qk_shift};
                4'h5: cfg_rd_data <= {1'b0, reg_out_m0};
                4'h6: cfg_rd_data <= {26'd0, reg_out_shift};
                4'h7: cfg_rd_data <= {{24{reg_out_zp[DATA_WIDTH-1]}}, reg_out_zp};
                default: cfg_rd_data <= 32'd0;
            endcase
        end
    end

    assign irq = irq_sticky_r;

    // AXI-Stream read request descriptor output
    assign m_axis_rd_req_tdata = {15'd0, dma_rd_tensor, dma_rd_head, dma_rd_row, dma_rd_slice};
    assign m_axis_rd_req_tlast = m_axis_rd_req_tvalid;

    // AXI-Stream write sideband metadata & tlast
    assign m_axis_wr_tuser = {dma_wr_head, dma_wr_row, dma_wr_slice};
    assign m_axis_wr_tlast = m_axis_wr_tvalid && (total_wr_beats_r != 14'd0) &&
                             ((wr_beat_cnt_r + 14'd1) == total_wr_beats_r);

    // Core instantiation (attention_top.sv unchanged)
    attention_top #(
        .SYNC_START (SYNC_START)
    ) u_core (
        .clk              (aclk),
        .rst_n            (aresetn),
        .start            (start_r),
        .cfg_n_heads      (reg_n_heads),
        .cfg_seq_len_q    (reg_seq_len_q),
        .cfg_seq_len_kv   (reg_seq_len_kv),
        .cfg_q_offset     (reg_q_offset),
        .cfg_causal       (reg_causal),
        .cfg_qk_m0        (reg_qk_m0),
        .cfg_qk_shift     (reg_qk_shift),
        .cfg_out_m0       (reg_out_m0),
        .cfg_out_shift    (reg_out_shift),
        .cfg_out_zp       (reg_out_zp),
        .busy             (core_busy),
        .done             (core_done),
        .irq              (core_irq),
        .dma_rd_req_valid (m_axis_rd_req_tvalid),
        .dma_rd_req_ready (m_axis_rd_req_tready),
        .dma_rd_tensor    (dma_rd_tensor),
        .dma_rd_head      (dma_rd_head),
        .dma_rd_row       (dma_rd_row),
        .dma_rd_slice     (dma_rd_slice),
        .dma_rd_valid     (s_axis_rd_tvalid),
        .dma_rd_ready     (s_axis_rd_tready),
        .dma_rd_data      (s_axis_rd_tdata),
        .dma_wr_valid     (m_axis_wr_tvalid),
        .dma_wr_ready     (m_axis_wr_tready),
        .dma_wr_head      (dma_wr_head),
        .dma_wr_row       (dma_wr_row),
        .dma_wr_slice     (dma_wr_slice),
        .dma_wr_data      (m_axis_wr_tdata)
    );

endmodule : attention_axis_wrapper
