// Top-level EdgeDecode tiled INT8 online-Softmax attention accelerator.
// Integrates 2-FF reset/start synchronizers, ping-pong dual-port SRAM banks,
// 15-state tile_controller, 8x8 OS systolic_array, softmax_unit, and requant.
module attention_top #(
    parameter bit SYNC_START = 1'b0
) (
    input  logic                                            clk,
    input  logic                                            rst_n,

    // Host CSR & execution handshake
    input  logic                                            start,
    input  logic [1:0]                                      cfg_n_heads,
    input  logic [10:0]                                     cfg_seq_len_q,
    input  logic [10:0]                                     cfg_seq_len_kv,
    input  logic signed [11:0]                              cfg_q_offset,
    input  logic                                            cfg_causal,
    input  logic [pkg_params::DYADIC_M0_BITS-1:0]           cfg_qk_m0,
    input  logic [pkg_params::DYADIC_SHIFT_BITS-1:0]        cfg_qk_shift,
    input  logic [pkg_params::DYADIC_M0_BITS-1:0]           cfg_out_m0,
    input  logic [pkg_params::DYADIC_SHIFT_BITS-1:0]        cfg_out_shift,
    input  logic signed [pkg_params::DATA_WIDTH-1:0]        cfg_out_zp,

    output logic                                     busy,
    output logic                                     done,
    output logic                                     irq,

    // External DRAM Read DMA (64-bit = 8 x int8 elements per beat)
    output logic                                     dma_rd_req_valid,
    input  logic                                     dma_rd_req_ready,
    output logic [1:0]                               dma_rd_tensor,  // 0=Q, 1=K, 2=V
    output logic [1:0]                               dma_rd_head,
    output logic [10:0]                              dma_rd_row,
    output logic [1:0]                               dma_rd_slice,

    input  logic                                     dma_rd_valid,
    output logic                                     dma_rd_ready,
    input  logic [63:0]                              dma_rd_data,

    // External DRAM Write DMA (64-bit = 8 x int8 O_int8 elements per beat)
    output logic                                     dma_wr_valid,
    input  logic                                     dma_wr_ready,
    output logic [1:0]                               dma_wr_head,
    output logic [10:0]                              dma_wr_row,
    output logic [1:0]                               dma_wr_slice,
    output logic [63:0]                              dma_wr_data
);
    import pkg_params::*;

    // -------------------------------------------------------------------------
    // 1. Reset Synchronizer (async-assert, sync-deassert) & Optional Start Sync
    // -------------------------------------------------------------------------
    logic rst_sync_ff1;
    logic rst_sync_ff2;
    logic rst_n_sync;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rst_sync_ff1 <= 1'b0;
            rst_sync_ff2 <= 1'b0;
        end else begin
            rst_sync_ff1 <= 1'b1;
            rst_sync_ff2 <= rst_sync_ff1;
        end
    end
    assign rst_n_sync = rst_sync_ff2;

    logic start_sync_ff1;
    logic start_sync_ff2;
    logic start_eff;

    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            start_sync_ff1 <= 1'b0;
            start_sync_ff2 <= 1'b0;
        end else begin
            start_sync_ff1 <= start;
            start_sync_ff2 <= start_sync_ff1;
        end
    end
    assign start_eff = SYNC_START ? start_sync_ff2 : start;

    // Latch dyadic CSR and mask-geometry parameters on accepted start
    logic [DYADIC_M0_BITS-1:0]    lat_qk_m0;
    logic [DYADIC_SHIFT_BITS-1:0] lat_qk_shift;
    logic [DYADIC_M0_BITS-1:0]    lat_out_m0;
    logic [DYADIC_SHIFT_BITS-1:0] lat_out_shift;
    logic signed [DATA_WIDTH-1:0] lat_out_zp;
    logic [10:0]                  lat_seq_len_kv;
    logic                         lat_causal;

    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            lat_qk_m0      <= '0;
            lat_qk_shift   <= '0;
            lat_out_m0     <= '0;
            lat_out_shift  <= '0;
            lat_out_zp     <= '0;
            lat_seq_len_kv <= 11'd0;
            lat_causal     <= 1'b0;
        end else if (start_eff && !busy && !done) begin
            lat_qk_m0      <= cfg_qk_m0;
            lat_qk_shift   <= cfg_qk_shift;
            lat_out_m0     <= cfg_out_m0;
            lat_out_shift  <= cfg_out_shift;
            lat_out_zp     <= cfg_out_zp;
            lat_seq_len_kv <= (cfg_seq_len_kv > 11'd2040) ? 11'd2040 : cfg_seq_len_kv;
            lat_causal     <= cfg_causal;
        end
    end

    // -------------------------------------------------------------------------
    // 2. Master Tile Controller Instantiation
    // -------------------------------------------------------------------------
    ctrl_state_e        state_dbg;
    logic [1:0]         cur_head;
    logic [4:0]         cur_q_blk;
    logic [7:0]         cur_kv_tile;
    logic [6:0]         cur_br_eff;
    logic [3:0]         cur_n_sub;
    logic [7:0]         cur_n_kv_tiles;
    logic [3:0]         cur_kv_len;
    logic signed [12:0] cur_q_blk_pos;

    logic               q_bank_sel;
    logic               kv_bank_sel;
    logic               s_bank_sel;

    logic               cmd_load_q_start;
    logic               cmd_load_q_done;
    logic               cmd_load_kv_start;
    logic [7:0]         cmd_load_kv_tile;
    logic               cmd_load_kv_bank;
    logic [3:0]         cmd_load_kv_len;
    logic               cmd_load_kv_done;
    logic               cmd_qkt_start;
    logic               cmd_qkt_done;
    logic               cmd_req_qk_start;
    logic               cmd_req_qk_done;
    logic               cmd_sm_start;
    logic               cmd_sm_done;
    logic               cmd_resc_start;
    logic               cmd_resc_done;
    logic               cmd_pv_start;
    logic               cmd_pv_done;
    logic               cmd_div_start;
    logic               cmd_div_done;
    logic               cmd_req_out_start;
    logic               cmd_req_out_done;
    logic               cmd_store_o_start;
    logic               cmd_store_o_done;

    tile_controller u_ctrl (
        .clk               (clk),
        .rst_n             (rst_n_sync),
        .start             (start_eff),
        .cfg_n_heads       (cfg_n_heads),
        .cfg_seq_len_q     (cfg_seq_len_q),
        .cfg_seq_len_kv    (cfg_seq_len_kv),
        .cfg_q_offset      (cfg_q_offset),
        .cfg_causal        (cfg_causal),
        .busy              (busy),
        .done              (done),
        .irq               (irq),
        .state_dbg         (state_dbg),
        .cur_head          (cur_head),
        .cur_q_blk         (cur_q_blk),
        .cur_kv_tile       (cur_kv_tile),
        .cur_br_eff        (cur_br_eff),
        .cur_n_sub         (cur_n_sub),
        .cur_n_kv_tiles    (cur_n_kv_tiles),
        .cur_kv_len        (cur_kv_len),
        .cur_q_blk_pos     (cur_q_blk_pos),
        .q_bank_sel        (q_bank_sel),
        .kv_bank_sel       (kv_bank_sel),
        .s_bank_sel        (s_bank_sel),
        .cmd_load_q_start  (cmd_load_q_start),
        .cmd_load_q_done   (cmd_load_q_done),
        .cmd_load_kv_start (cmd_load_kv_start),
        .cmd_load_kv_tile  (cmd_load_kv_tile),
        .cmd_load_kv_bank  (cmd_load_kv_bank),
        .cmd_load_kv_len   (cmd_load_kv_len),
        .cmd_load_kv_done  (cmd_load_kv_done),
        .cmd_qkt_start     (cmd_qkt_start),
        .cmd_qkt_done      (cmd_qkt_done),
        .cmd_req_qk_start  (cmd_req_qk_start),
        .cmd_req_qk_done   (cmd_req_qk_done),
        .cmd_sm_start      (cmd_sm_start),
        .cmd_sm_done       (cmd_sm_done),
        .cmd_resc_start    (cmd_resc_start),
        .cmd_resc_done     (cmd_resc_done),
        .cmd_pv_start      (cmd_pv_start),
        .cmd_pv_done       (cmd_pv_done),
        .cmd_div_start     (cmd_div_start),
        .cmd_div_done      (cmd_div_done),
        .cmd_req_out_start (cmd_req_out_start),
        .cmd_req_out_done  (cmd_req_out_done),
        .cmd_store_o_start (cmd_store_o_start),
        .cmd_store_o_done  (cmd_store_o_done)
    );

    // -------------------------------------------------------------------------
    // 3. On-Chip SRAM Banks (1-Cycle Synchronous 1R1W)
    // -------------------------------------------------------------------------
    // BANK_Q[0:1]: 2 x 256 x 64b (64 rows x 4 slices of 8 int8) = 4,096 B
    logic        q_wr_en    [0:1];
    logic [7:0]  q_wr_addr  [0:1];
    logic [63:0] q_wr_data  [0:1];
    logic        q_rd_en    [0:1];
    logic [7:0]  q_rd_addr  [0:1];
    logic [63:0] q_rd_data  [0:1];
    logic        q_rd_valid [0:1];

    // BANK_K[0:1]: 2 x 32 x 64b (8 rows x 4 slices of 8 int8) = 512 B
    logic        k_wr_en    [0:1];
    logic [4:0]  k_wr_addr  [0:1];
    logic [63:0] k_wr_data  [0:1];
    logic        k_rd_en    [0:1];
    logic [4:0]  k_rd_addr  [0:1];
    logic [63:0] k_rd_data  [0:1];
    logic        k_rd_valid [0:1];

    // BANK_V[0:1]: 2 x 32 x 64b (8 rows x 4 col-blocks of 8 int8) = 512 B
    logic        v_wr_en    [0:1];
    logic [4:0]  v_wr_addr  [0:1];
    logic [63:0] v_wr_data  [0:1];
    logic        v_rd_en    [0:1];
    logic [4:0]  v_rd_addr  [0:1];
    logic [63:0] v_rd_data  [0:1];
    logic        v_rd_valid [0:1];

    // BANK_S[0:1]: 2 x 64 x 256b (64 rows x 8 int32) = 4,096 B
    logic         s_wr_en    [0:1];
    logic [5:0]   s_wr_addr  [0:1];
    logic [255:0] s_wr_data  [0:1];
    logic         s_rd_en    [0:1];
    logic [5:0]   s_rd_addr  [0:1];
    logic [255:0] s_rd_data  [0:1];
    logic         s_rd_valid [0:1];

    // BANK_P: 64 x 128b (64 rows x 8 uint16 UQ1.15) = 1,024 B
    logic         p_wr_en;
    logic [5:0]   p_wr_addr;
    logic [127:0] p_wr_data;
    logic         p_rd_en;
    logic [5:0]   p_rd_addr;
    logic [127:0] p_rd_data;
    logic         p_rd_valid;

    // BANK_ML: 64 x 64b ({l_acc[31:0], m[31:0]}) = 512 B
    logic        ml_wr_en;
    logic [5:0]  ml_wr_addr;
    logic [63:0] ml_wr_data;
    logic        ml_rd_en;
    logic [5:0]  ml_rd_addr;
    logic [63:0] ml_rd_data;
    logic        ml_rd_valid;

    // BANK_OACC: 256 x 320b (64 rows x 4 col-blocks x 8 x int40) = 10,240 B
    logic         oacc_wr_en;
    logic [7:0]   oacc_wr_addr;
    logic [319:0] oacc_wr_data;
    logic         oacc_rd_en;
    logic [7:0]   oacc_rd_addr;
    logic [319:0] oacc_rd_data;
    logic         oacc_rd_valid;

    genvar b;
    generate
        for (b = 0; b < 2; b = b + 1) begin : gen_pp_sram
            sram_buffer #(.DATA_WIDTH(64), .DEPTH(256), .ADDR_WIDTH(8)) u_bank_q (
                .clk      (clk),
                .rst_n    (rst_n_sync),
                .wr_en    (q_wr_en[b]),
                .wr_addr  (q_wr_addr[b]),
                .wr_data  (q_wr_data[b]),
                .rd_en    (q_rd_en[b]),
                .rd_addr  (q_rd_addr[b]),
                .rd_data  (q_rd_data[b]),
                .rd_valid (q_rd_valid[b])
            );

            sram_buffer #(.DATA_WIDTH(64), .DEPTH(32), .ADDR_WIDTH(5)) u_bank_k (
                .clk      (clk),
                .rst_n    (rst_n_sync),
                .wr_en    (k_wr_en[b]),
                .wr_addr  (k_wr_addr[b]),
                .wr_data  (k_wr_data[b]),
                .rd_en    (k_rd_en[b]),
                .rd_addr  (k_rd_addr[b]),
                .rd_data  (k_rd_data[b]),
                .rd_valid (k_rd_valid[b])
            );

            sram_buffer #(.DATA_WIDTH(64), .DEPTH(32), .ADDR_WIDTH(5)) u_bank_v (
                .clk      (clk),
                .rst_n    (rst_n_sync),
                .wr_en    (v_wr_en[b]),
                .wr_addr  (v_wr_addr[b]),
                .wr_data  (v_wr_data[b]),
                .rd_en    (v_rd_en[b]),
                .rd_addr  (v_rd_addr[b]),
                .rd_data  (v_rd_data[b]),
                .rd_valid (v_rd_valid[b])
            );

            sram_buffer #(.DATA_WIDTH(256), .DEPTH(64), .ADDR_WIDTH(6)) u_bank_s (
                .clk      (clk),
                .rst_n    (rst_n_sync),
                .wr_en    (s_wr_en[b]),
                .wr_addr  (s_wr_addr[b]),
                .wr_data  (s_wr_data[b]),
                .rd_en    (s_rd_en[b]),
                .rd_addr  (s_rd_addr[b]),
                .rd_data  (s_rd_data[b]),
                .rd_valid (s_rd_valid[b])
            );
        end
    endgenerate

    sram_buffer #(.DATA_WIDTH(128), .DEPTH(64), .ADDR_WIDTH(6)) u_bank_p (
        .clk      (clk),
        .rst_n    (rst_n_sync),
        .wr_en    (p_wr_en),
        .wr_addr  (p_wr_addr),
        .wr_data  (p_wr_data),
        .rd_en    (p_rd_en),
        .rd_addr  (p_rd_addr),
        .rd_data  (p_rd_data),
        .rd_valid (p_rd_valid)
    );

    sram_buffer #(.DATA_WIDTH(64), .DEPTH(64), .ADDR_WIDTH(6)) u_bank_ml (
        .clk      (clk),
        .rst_n    (rst_n_sync),
        .wr_en    (ml_wr_en),
        .wr_addr  (ml_wr_addr),
        .wr_data  (ml_wr_data),
        .rd_en    (ml_rd_en),
        .rd_addr  (ml_rd_addr),
        .rd_data  (ml_rd_data),
        .rd_valid (ml_rd_valid)
    );

    sram_buffer #(.DATA_WIDTH(320), .DEPTH(256), .ADDR_WIDTH(8)) u_bank_oacc (
        .clk      (clk),
        .rst_n    (rst_n_sync),
        .wr_en    (oacc_wr_en),
        .wr_addr  (oacc_wr_addr),
        .wr_data  (oacc_wr_data),
        .rd_en    (oacc_rd_en),
        .rd_addr  (oacc_rd_addr),
        .rd_data  (oacc_rd_data),
        .rd_valid (oacc_rd_valid)
    );

    // -------------------------------------------------------------------------
    // 4. Compute Cores: 8x8 Systolic Array, 8-Lane Requantizer, Online Softmax
    // -------------------------------------------------------------------------
    logic                                  sa_start;
    logic                                  sa_clear_acc;
    systolic_mode_e                        sa_mode;
    logic [6:0]                            sa_k_len;
    logic                                  sa_in_valid;
    logic [ARRAY_SIZE*DATA_WIDTH-1:0]      sa_a_vec;
    logic [ARRAY_SIZE*DATA_WIDTH-1:0]      sa_b_vec;
    logic                                  sa_in_ready;
    logic                                  sa_busy;
    logic                                  sa_done;
    logic [ARRAY_SIZE*ARRAY_SIZE*ACC_WIDTH-1:0] sa_c_mat_out;

    systolic_array u_systolic (
        .clk       (clk),
        .rst_n     (rst_n_sync),
        .start     (sa_start),
        .clear_acc (sa_clear_acc),
        .mode      (sa_mode),
        .k_len     (sa_k_len),
        .in_valid  (sa_in_valid),
        .a_vec     (sa_a_vec),
        .b_vec     (sa_b_vec),
        .in_ready  (sa_in_ready),
        .busy      (sa_busy),
        .done      (sa_done),
        .c_mat_out (sa_c_mat_out)
    );

    logic                                  req_valid_in;
    logic [ARRAY_SIZE*ACC_WIDTH-1:0]       req_val_in;
    logic [DYADIC_M0_BITS-1:0]             req_m0;
    logic [DYADIC_SHIFT_BITS-1:0]          req_shift;
    logic signed [DATA_WIDTH-1:0]          req_zp;
    logic                                  req_clip_en;
    logic                                  req_valid_out;
    logic [ARRAY_SIZE*ACC_WIDTH-1:0]       req_out_int32;
    logic [ARRAY_SIZE*DATA_WIDTH-1:0]      req_out_int8;

    requant #(.LANES(ARRAY_SIZE)) u_requant (
        .clk        (clk),
        .rst_n      (rst_n_sync),
        .valid_in   (req_valid_in),
        .val_in     (req_val_in),
        .m0         (req_m0),
        .shift      (req_shift),
        .zero_point (req_zp),
        .clip_en    (req_clip_en),
        .valid_out  (req_valid_out),
        .out_int32  (req_out_int32),
        .out_int8   (req_out_int8)
    );

    logic                                  sm_start;
    logic [TILE_BC-1:0]                    sm_valid_mask;
    logic [TILE_BC*ACC_WIDTH-1:0]          sm_s_fp_flat;
    logic signed [ACC_WIDTH-1:0]           sm_m_old;
    logic signed [ACC_WIDTH-1:0]           sm_l_old;
    logic                                  sm_done;
    logic signed [ACC_WIDTH-1:0]           sm_m_new;
    logic [EXP_OUT_BITS-1:0]               sm_alpha_fp;
    logic [TILE_BC*EXP_OUT_BITS-1:0]       sm_p_fp_flat;
    logic signed [ACC_WIDTH-1:0]           sm_l_new;

    logic                                  resc_start;
    logic [EXP_OUT_BITS-1:0]               resc_alpha_fp;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]     resc_o_in_flat;
    logic                                  resc_done;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]     resc_o_out_flat;

    logic                                  accum_start;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]     accum_o_in_flat;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]     accum_pv_in_flat;
    logic                                  accum_done;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0]     accum_o_out_flat;

    logic                                  div_start;
    logic signed [O_ACC_WIDTH-1:0]         div_o_acc;
    logic signed [ACC_WIDTH-1:0]           div_l_acc;
    logic                                  div_busy;
    logic                                  div_done;
    logic signed [ACC_WIDTH-1:0]           div_o_fp;

    softmax_unit #(
        .O_LANES (ARRAY_SIZE)
    ) u_softmax (
        .clk              (clk),
        .rst_n            (rst_n_sync),
        .sm_start         (sm_start),
        .sm_valid_mask    (sm_valid_mask),
        .s_fp_flat        (sm_s_fp_flat),
        .m_old            (sm_m_old),
        .l_old            (sm_l_old),
        .sm_done          (sm_done),
        .m_new            (sm_m_new),
        .alpha_fp         (sm_alpha_fp),
        .p_fp_flat        (sm_p_fp_flat),
        .l_new            (sm_l_new),
        .resc_start       (resc_start),
        .resc_alpha_fp    (resc_alpha_fp),
        .o_acc_in_flat    (resc_o_in_flat),
        .resc_done        (resc_done),
        .o_acc_resc_flat  (resc_o_out_flat),
        .accum_start      (accum_start),
        .accum_o_in_flat  (accum_o_in_flat),
        .accum_pv_in_flat (accum_pv_in_flat),
        .accum_done       (accum_done),
        .o_acc_accum_flat (accum_o_out_flat),
        .div_start        (div_start),
        .div_o_acc        (div_o_acc),
        .div_l_acc        (div_l_acc),
        .div_busy         (div_busy),
        .div_done         (div_done),
        .div_o_fp         (div_o_fp)
    );

    // -------------------------------------------------------------------------
    // 5. DMA Engines (Q Block Load, K/V Tile Ping-Pong Load, O Block Store)
    // -------------------------------------------------------------------------
    // 5A. Q Block Load + BANK_ML / BANK_OACC Initialization
    logic       lq_active;
    logic [8:0] lq_total_beats;
    logic [8:0] lq_req_cnt;
    logic [8:0] lq_resp_cnt;
    logic       lq_init_active;
    logic [8:0] lq_init_cnt;
    logic       lq_wr_en;
    logic [7:0] lq_wr_addr;
    logic [63:0] lq_wr_data;
    logic       lq_ml_init_wr;
    logic [5:0] lq_ml_init_addr;
    logic       lq_oacc_init_wr;
    logic [7:0] lq_oacc_init_addr;

    assign lq_wr_en         = lq_active && dma_rd_valid && (lq_resp_cnt < lq_total_beats);
    assign lq_wr_addr       = lq_resp_cnt[7:0];
    assign lq_wr_data       = dma_rd_data;
    assign lq_ml_init_wr    = lq_init_active && (lq_init_cnt[1:0] == 2'd0) && ({1'b0, lq_init_cnt[7:2]} < cur_br_eff);
    assign lq_ml_init_addr  = lq_init_cnt[7:2];
    assign lq_oacc_init_wr  = lq_init_active && (lq_init_cnt < lq_total_beats);
    assign lq_oacc_init_addr = lq_init_cnt[7:0];

    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            lq_active       <= 1'b0;
            lq_total_beats  <= 9'd0;
            lq_req_cnt      <= 9'd0;
            lq_resp_cnt     <= 9'd0;
            lq_init_active  <= 1'b0;
            lq_init_cnt     <= 9'd0;
            cmd_load_q_done <= 1'b0;
        end else begin
            cmd_load_q_done <= 1'b0;
            if (cmd_load_q_start) begin
                lq_active      <= 1'b1;
                lq_total_beats <= {cur_br_eff, 2'd0};
                lq_req_cnt     <= 9'd0;
                lq_resp_cnt    <= 9'd0;
                lq_init_active <= 1'b1;
                lq_init_cnt    <= 9'd0;
            end else begin
                if (lq_init_active) begin
                    if (lq_init_cnt + 9'd1 >= lq_total_beats) begin
                        lq_init_active <= 1'b0;
                    end else begin
                        lq_init_cnt <= lq_init_cnt + 9'd1;
                    end
                end

                if (lq_active) begin
                    if (dma_rd_req_valid && dma_rd_req_ready && (dma_rd_tensor == 2'd0)) begin
                        lq_req_cnt <= lq_req_cnt + 9'd1;
                    end
                    if (dma_rd_valid && dma_rd_ready) begin
                        lq_resp_cnt <= lq_resp_cnt + 9'd1;
                    end
                    if ((lq_resp_cnt + ((dma_rd_valid && dma_rd_ready) ? 9'd1 : 9'd0) >= lq_total_beats) && !lq_init_active) begin
                        lq_active       <= 1'b0;
                        cmd_load_q_done <= 1'b1;
                    end
                end
            end
        end
    end

    // 5B. K/V Tile Load into target ping-pong bank (zeroes unused tail rows if len < 8)
    logic       lkv_active;
    logic [7:0] lkv_tile_r;
    logic       lkv_bank_r;
    logic [3:0] lkv_len_r;
    logic [5:0] lkv_half_beats;   // lkv_len_r * 4
    logic [6:0] lkv_total_beats;  // lkv_len_r * 8
    logic [6:0] lkv_req_cnt;
    logic [6:0] lkv_resp_cnt;
    logic       lkv_pad_active;
    logic [4:0] lkv_pad_addr;

    logic       lkv_wr_k_en;
    logic [4:0] lkv_wr_k_addr;
    logic [63:0] lkv_wr_k_data;
    logic       lkv_wr_v_en;
    logic [4:0] lkv_wr_v_addr;
    logic [63:0] lkv_wr_v_data;

    logic       lkv_resp_is_k;
    logic [5:0] lkv_resp_v_off;

    assign lkv_resp_is_k  = ({1'b0, lkv_resp_cnt} < {2'd0, lkv_half_beats});
    assign lkv_resp_v_off = lkv_resp_cnt[5:0] - lkv_half_beats;

    assign lkv_wr_k_en   = (lkv_active && !lkv_pad_active && dma_rd_valid && lkv_resp_is_k) || lkv_pad_active;
    assign lkv_wr_k_addr = lkv_pad_active ? lkv_pad_addr : lkv_resp_cnt[4:0];
    assign lkv_wr_k_data = lkv_pad_active ? 64'd0 : dma_rd_data;

    assign lkv_wr_v_en   = (lkv_active && !lkv_pad_active && dma_rd_valid && !lkv_resp_is_k && (lkv_resp_cnt < lkv_total_beats)) || lkv_pad_active;
    assign lkv_wr_v_addr = lkv_pad_active ? lkv_pad_addr : lkv_resp_v_off[4:0];
    assign lkv_wr_v_data = lkv_pad_active ? 64'd0 : dma_rd_data;

    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            lkv_active       <= 1'b0;
            lkv_tile_r       <= 8'd0;
            lkv_bank_r       <= 1'b0;
            lkv_len_r        <= 4'd0;
            lkv_half_beats   <= 6'd0;
            lkv_total_beats  <= 7'd0;
            lkv_req_cnt      <= 7'd0;
            lkv_resp_cnt     <= 7'd0;
            lkv_pad_active   <= 1'b0;
            lkv_pad_addr     <= 5'd0;
            cmd_load_kv_done <= 1'b0;
        end else begin
            cmd_load_kv_done <= 1'b0;
            if (cmd_load_kv_start) begin
                lkv_active      <= 1'b1;
                lkv_tile_r      <= cmd_load_kv_tile;
                lkv_bank_r      <= cmd_load_kv_bank;
                lkv_len_r       <= cmd_load_kv_len;
                lkv_half_beats  <= {cmd_load_kv_len, 2'd0};
                lkv_total_beats <= {cmd_load_kv_len, 3'd0};
                lkv_req_cnt     <= 7'd0;
                lkv_resp_cnt    <= 7'd0;
                lkv_pad_active  <= 1'b0;
                lkv_pad_addr    <= {cmd_load_kv_len[2:0], 2'd0};
            end else if (lkv_pad_active) begin
                if (lkv_pad_addr == 5'd31) begin
                    lkv_pad_active   <= 1'b0;
                    lkv_active       <= 1'b0;
                    cmd_load_kv_done <= 1'b1;
                end else begin
                    lkv_pad_addr <= lkv_pad_addr + 5'd1;
                end
            end else if (lkv_active) begin
                if (dma_rd_req_valid && dma_rd_req_ready && (dma_rd_tensor != 2'd0)) begin
                    lkv_req_cnt <= lkv_req_cnt + 7'd1;
                end
                if (dma_rd_valid && dma_rd_ready) begin
                    lkv_resp_cnt <= lkv_resp_cnt + 7'd1;
                end
                if (lkv_resp_cnt + ((dma_rd_valid && dma_rd_ready) ? 7'd1 : 7'd0) >= lkv_total_beats) begin
                    if (lkv_len_r < 4'd8) begin
                        lkv_pad_active <= 1'b1;
                        lkv_pad_addr   <= {lkv_len_r[2:0], 2'd0};
                    end else begin
                        lkv_active       <= 1'b0;
                        cmd_load_kv_done <= 1'b1;
                    end
                end
            end
        end
    end

    // Multiplex DMA Read Request & Ready between Q load (exclusive) and KV load
    logic       lq_need_req;
    logic       lkv_need_req;
    logic       lkv_req_is_k;
    logic [5:0] lkv_req_v_off;

    assign lq_need_req   = lq_active && (lq_req_cnt < lq_total_beats);
    assign lkv_need_req  = lkv_active && !lkv_pad_active && (lkv_req_cnt < lkv_total_beats);
    assign lkv_req_is_k  = ({1'b0, lkv_req_cnt} < {2'd0, lkv_half_beats});
    assign lkv_req_v_off = lkv_req_cnt[5:0] - lkv_half_beats;

    assign dma_rd_req_valid = lq_need_req || lkv_need_req;
    assign dma_rd_ready     = (lq_active && (lq_resp_cnt < lq_total_beats))
                            || (lkv_active && !lkv_pad_active && (lkv_resp_cnt < lkv_total_beats));
    assign dma_rd_head      = cur_head;
    assign dma_rd_tensor    = lq_need_req ? 2'd0 : (lkv_req_is_k ? 2'd1 : 2'd2);
    assign dma_rd_row       = lq_need_req
                            ? ({cur_q_blk, 6'd0} + {4'd0, lq_req_cnt[8:2]})
                            : ({lkv_tile_r, 3'd0} + (lkv_req_is_k ? {8'd0, lkv_req_cnt[4:2]} : {8'd0, lkv_req_v_off[4:2]}));
    assign dma_rd_slice     = lq_need_req
                            ? lq_req_cnt[1:0]
                            : (lkv_req_is_k ? lkv_req_cnt[1:0] : lkv_req_v_off[1:0]);

    // -------------------------------------------------------------------------
    // 6. QK^T Sub-Engine (4 K-slices overlapped SRAM feed + 8x8 Systolic)
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        QKT_IDLE      = 3'd0,
        QKT_PRELOAD   = 3'd1,
        QKT_PRE_WAIT  = 3'd2,
        QKT_SA_START  = 3'd3,
        QKT_SA_FEED   = 3'd4,
        QKT_SA_WAIT   = 3'd5,
        QKT_DRAIN_S   = 3'd6
    } qkt_fsm_e;

    qkt_fsm_e    qkt_state;
    logic [3:0]  qkt_sub_idx;
    logic [2:0]  qkt_pre_cnt;
    logic [4:0]  qkt_feed_step;
    logic [2:0]  qkt_drain_row;
    logic [63:0] q_slice_a [0:7];
    logic [63:0] q_slice_b [0:7];
    logic [63:0] k_slice_a [0:7];
    logic [63:0] k_slice_b [0:7];
    logic [ARRAY_SIZE*ARRAY_SIZE*ACC_WIDTH-1:0] qkt_mat_lat;

    logic        qkt_rd_en;
    logic [7:0]  qkt_q_rd_addr;
    logic [4:0]  qkt_k_rd_addr;
    logic        qkt_s_wr_en;
    logic [5:0]  qkt_s_wr_addr;
    logic [255:0] qkt_s_wr_data;
    logic [3:0]  qkt_rows_in_sub;
    logic [6:0]  qkt_rows_rem;

    // Pre-fetch addressing for next K-slice inside QKT_SA_START / QKT_SA_FEED
    logic [1:0]  qkt_cur_slice;
    logic [2:0]  qkt_cur_k;
    logic        qkt_use_b;
    logic [1:0]  qkt_next_slice;
    logic [2:0]  qkt_next_r;
    logic        qkt_prefetch_rd;
    logic        qkt_prefetch_to_b;
    logic [2:0]  qkt_wr_slot_q;
    logic        qkt_wr_to_b_r;
    logic [2:0]  qkt_wr_slot_r;
    logic        qkt_preload_rd_r;

    assign qkt_rows_rem    = cur_br_eff - {qkt_sub_idx[2:0], 3'd0};
    assign qkt_rows_in_sub = (qkt_rows_rem >= 7'd8) ? 4'd8 : qkt_rows_rem[3:0];

    assign qkt_cur_slice   = qkt_feed_step[4:3];
    assign qkt_cur_k       = qkt_feed_step[2:0];
    assign qkt_use_b       = qkt_cur_slice[0];

    logic [2:0] qkt_sub_lo;
    assign qkt_sub_lo = qkt_sub_idx[2:0];

    // On SA_START, issue (slice=1, r=0); on k_step 0..6 of slices 0,1,2 issue (slice+1, k+1);
    // on k_step=7 of slices 0,1 issue (slice+2, r=0)
    always_comb begin
        qkt_rd_en         = 1'b0;
        qkt_q_rd_addr     = 8'd0;
        qkt_k_rd_addr     = 5'd0;
        qkt_prefetch_rd   = 1'b0;
        qkt_prefetch_to_b = 1'b0;
        qkt_next_slice    = 2'd0;
        qkt_next_r        = 3'd0;

        if (qkt_state == QKT_PRELOAD) begin
            qkt_rd_en     = 1'b1;
            qkt_q_rd_addr = {qkt_sub_lo, qkt_pre_cnt, 2'd0};
            qkt_k_rd_addr = {qkt_pre_cnt, 2'd0};
        end else if (qkt_state == QKT_SA_START) begin
            qkt_rd_en         = 1'b1;
            qkt_prefetch_rd   = 1'b1;
            qkt_prefetch_to_b = 1'b1;
            qkt_next_slice    = 2'd1;
            qkt_next_r        = 3'd0;
            qkt_q_rd_addr     = {qkt_sub_lo, 3'd0, 2'd1};
            qkt_k_rd_addr     = {3'd0, 2'd1};
        end else if (qkt_state == QKT_SA_FEED && sa_in_ready) begin
            if (qkt_cur_slice < 2'd3 && qkt_cur_k < 3'd7) begin
                qkt_rd_en         = 1'b1;
                qkt_prefetch_rd   = 1'b1;
                qkt_next_slice    = qkt_cur_slice + 2'd1;
                qkt_next_r        = qkt_cur_k + 3'd1;
                qkt_prefetch_to_b = (qkt_next_slice == 2'd1) || (qkt_next_slice == 2'd3);
                qkt_q_rd_addr     = {qkt_sub_lo, qkt_next_r, qkt_next_slice};
                qkt_k_rd_addr     = {qkt_next_r, qkt_next_slice};
            end else if (qkt_cur_slice < 2'd2 && qkt_cur_k == 3'd7) begin
                qkt_rd_en         = 1'b1;
                qkt_prefetch_rd   = 1'b1;
                qkt_next_slice    = qkt_cur_slice + 2'd2;
                qkt_next_r        = 3'd0;
                qkt_prefetch_to_b = (qkt_next_slice == 2'd1) || (qkt_next_slice == 2'd3);
                qkt_q_rd_addr     = {qkt_sub_lo, 3'd0, qkt_next_slice};
                qkt_k_rd_addr     = {3'd0, qkt_next_slice};
            end
        end
    end

    assign qkt_s_wr_en   = (qkt_state == QKT_DRAIN_S);
    assign qkt_s_wr_addr = {qkt_sub_idx[2:0], qkt_drain_row};
    assign qkt_s_wr_data = qkt_mat_lat[(qkt_drain_row * 256) +: 256];

    logic [ARRAY_SIZE*DATA_WIDTH-1:0] qkt_a_vec;
    logic [ARRAY_SIZE*DATA_WIDTH-1:0] qkt_b_vec;

    genvar qr;
    generate
        for (qr = 0; qr < ARRAY_SIZE; qr = qr + 1) begin : gen_qkt_vec
            logic [63:0] q_row_w;
            logic [63:0] k_row_w;
            assign q_row_w = qkt_use_b ? q_slice_b[qr] : q_slice_a[qr];
            assign k_row_w = qkt_use_b ? k_slice_b[qr] : k_slice_a[qr];
            assign qkt_a_vec[qr*8 +: 8] = q_row_w[qkt_cur_k*8 +: 8];
            assign qkt_b_vec[qr*8 +: 8] = k_row_w[qkt_cur_k*8 +: 8];
        end
    endgenerate

    integer qi;
    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            qkt_state        <= QKT_IDLE;
            qkt_sub_idx      <= 4'd0;
            qkt_pre_cnt      <= 3'd0;
            qkt_feed_step    <= 5'd0;
            qkt_drain_row    <= 3'd0;
            qkt_mat_lat      <= '0;
            qkt_wr_to_b_r    <= 1'b0;
            qkt_wr_slot_q    <= 3'd0;
            qkt_wr_slot_r    <= 3'd0;
            qkt_preload_rd_r <= 1'b0;
            cmd_qkt_done     <= 1'b0;
            for (qi = 0; qi < 8; qi = qi + 1) begin
                q_slice_a[qi] <= 64'd0;
                q_slice_b[qi] <= 64'd0;
                k_slice_a[qi] <= 64'd0;
                k_slice_b[qi] <= 64'd0;
            end
        end else begin
            cmd_qkt_done     <= 1'b0;
            qkt_preload_rd_r <= (qkt_state == QKT_PRELOAD);
            qkt_wr_slot_q    <= qkt_pre_cnt;

            if (qkt_preload_rd_r && q_rd_valid[q_bank_sel]) begin
                q_slice_a[qkt_wr_slot_q] <= q_rd_data[q_bank_sel];
                k_slice_a[qkt_wr_slot_q] <= k_rd_data[kv_bank_sel];
            end
            if (qkt_prefetch_rd) begin
                qkt_wr_to_b_r <= qkt_prefetch_to_b;
                qkt_wr_slot_r <= qkt_next_r;
            end
            if ((qkt_state == QKT_SA_FEED || qkt_state == QKT_SA_WAIT) && q_rd_valid[q_bank_sel] && !qkt_preload_rd_r) begin
                if (qkt_wr_to_b_r) begin
                    q_slice_b[qkt_wr_slot_r] <= q_rd_data[q_bank_sel];
                    k_slice_b[qkt_wr_slot_r] <= k_rd_data[kv_bank_sel];
                end else begin
                    q_slice_a[qkt_wr_slot_r] <= q_rd_data[q_bank_sel];
                    k_slice_a[qkt_wr_slot_r] <= k_rd_data[kv_bank_sel];
                end
            end

            case (qkt_state)
                QKT_IDLE: begin
                    if (cmd_qkt_start) begin
                        qkt_sub_idx <= 4'd0;
                        qkt_pre_cnt <= 3'd0;
                        qkt_state   <= QKT_PRELOAD;
                    end
                end

                QKT_PRELOAD: begin
                    if (qkt_pre_cnt == 3'd7) begin
                        qkt_state <= QKT_PRE_WAIT;
                    end else begin
                        qkt_pre_cnt <= qkt_pre_cnt + 3'd1;
                    end
                end

                QKT_PRE_WAIT: begin
                    qkt_state <= QKT_SA_START;
                end

                QKT_SA_START: begin
                    qkt_feed_step <= 5'd0;
                    qkt_state     <= QKT_SA_FEED;
                end

                QKT_SA_FEED: begin
                    if (sa_in_ready) begin
                        if (qkt_feed_step == 5'd31) begin
                            qkt_state <= QKT_SA_WAIT;
                        end else begin
                            qkt_feed_step <= qkt_feed_step + 5'd1;
                        end
                    end
                end

                QKT_SA_WAIT: begin
                    if (sa_done) begin
                        qkt_mat_lat   <= sa_c_mat_out;
                        qkt_drain_row <= 3'd0;
                        qkt_state     <= QKT_DRAIN_S;
                    end
                end

                QKT_DRAIN_S: begin
                    if ({1'b0, qkt_drain_row} + 4'd1 >= qkt_rows_in_sub) begin
                        if (qkt_sub_idx + 4'd1 >= cur_n_sub) begin
                            qkt_state    <= QKT_IDLE;
                            cmd_qkt_done <= 1'b1;
                        end else begin
                            qkt_sub_idx <= qkt_sub_idx + 4'd1;
                            qkt_pre_cnt <= 3'd0;
                            qkt_state   <= QKT_PRELOAD;
                        end
                    end else begin
                        qkt_drain_row <= qkt_drain_row + 3'd1;
                    end
                end

                default: qkt_state <= QKT_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 7. Requant QK^T Sub-Engine (BANK_S[~s_bank_sel] -> BANK_S[s_bank_sel])
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        RQK_IDLE = 2'd0,
        RQK_READ = 2'd1,
        RQK_REQ  = 2'd2,
        RQK_WAIT = 2'd3
    } rqk_fsm_e;

    rqk_fsm_e   rqk_state;
    logic [6:0] rqk_row;

    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            rqk_state        <= RQK_IDLE;
            rqk_row          <= 7'd0;
            cmd_req_qk_done  <= 1'b0;
        end else begin
            cmd_req_qk_done <= 1'b0;
            case (rqk_state)
                RQK_IDLE: begin
                    if (cmd_req_qk_start) begin
                        rqk_row   <= 7'd0;
                        rqk_state <= RQK_READ;
                    end
                end
                RQK_READ: begin
                    rqk_state <= RQK_REQ;
                end
                RQK_REQ: begin
                    rqk_state <= RQK_WAIT;
                end
                RQK_WAIT: begin
                    if (req_valid_out) begin
                        if (rqk_row + 7'd1 >= cur_br_eff) begin
                            rqk_state       <= RQK_IDLE;
                            cmd_req_qk_done <= 1'b1;
                        end else begin
                            rqk_row   <= rqk_row + 7'd1;
                            rqk_state <= RQK_READ;
                        end
                    end
                end
                default: rqk_state <= RQK_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 8. Softmax Update Sub-Engine (BANK_S + BANK_ML -> BANK_P + BANK_ML + alpha_buf)
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        SMF_IDLE = 2'd0,
        SMF_READ = 2'd1,
        SMF_RUN  = 2'd2,
        SMF_WAIT = 2'd3
    } smf_fsm_e;

    smf_fsm_e                smf_state;
    logic [6:0]              smf_row;
    logic [EXP_OUT_BITS-1:0] alpha_buf [0:TILE_BR-1];

    logic signed [12:0] smf_q_pos;
    logic [TILE_BC-1:0] smf_mask_comb;

    assign smf_q_pos = cur_q_blk_pos + $signed({6'd0, smf_row});

    genvar mc;
    generate
        for (mc = 0; mc < TILE_BC; mc = mc + 1) begin : gen_sm_mask
            logic [10:0] k_glob;
            logic signed [12:0] k_glob_s;
            assign k_glob   = {cur_kv_tile, 3'd0} + mc[10:0];
            assign k_glob_s = $signed({2'd0, k_glob});
            assign smf_mask_comb[mc] = (k_glob < lat_seq_len_kv) && (!lat_causal || (k_glob_s <= smf_q_pos));
        end
    endgenerate

    assign sm_start      = (smf_state == SMF_RUN);
    assign sm_valid_mask = smf_mask_comb;
    assign sm_s_fp_flat  = s_rd_data[s_bank_sel];
    assign sm_m_old      = $signed(ml_rd_data[31:0]);
    assign sm_l_old      = $signed(ml_rd_data[63:32]);

    integer ai;
    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            smf_state   <= SMF_IDLE;
            smf_row     <= 7'd0;
            cmd_sm_done <= 1'b0;
            for (ai = 0; ai < TILE_BR; ai = ai + 1) begin
                alpha_buf[ai] <= '0;
            end
        end else begin
            cmd_sm_done <= 1'b0;
            case (smf_state)
                SMF_IDLE: begin
                    if (cmd_sm_start) begin
                        smf_row   <= 7'd0;
                        smf_state <= SMF_READ;
                    end
                end
                SMF_READ: begin
                    smf_state <= SMF_RUN;
                end
                SMF_RUN: begin
                    smf_state <= SMF_WAIT;
                end
                SMF_WAIT: begin
                    if (sm_done) begin
                        alpha_buf[smf_row[5:0]] <= sm_alpha_fp;
                        if (smf_row + 7'd1 >= cur_br_eff) begin
                            smf_state   <= SMF_IDLE;
                            cmd_sm_done <= 1'b1;
                        end else begin
                            smf_row   <= smf_row + 7'd1;
                            smf_state <= SMF_READ;
                        end
                    end
                end
                default: smf_state <= SMF_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 9. Rescale O_acc Sub-Engine (j > 0)
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        RSC_IDLE = 2'd0,
        RSC_READ = 2'd1,
        RSC_RUN  = 2'd2,
        RSC_WAIT = 2'd3
    } rsc_fsm_e;

    rsc_fsm_e   rsc_state;
    logic [8:0] rsc_idx;
    logic [8:0] rsc_total;

    assign rsc_total      = {cur_br_eff, 2'd0};
    assign resc_start     = (rsc_state == RSC_RUN);
    assign resc_alpha_fp  = alpha_buf[rsc_idx[7:2]];
    assign resc_o_in_flat = oacc_rd_data;

    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            rsc_state     <= RSC_IDLE;
            rsc_idx       <= 9'd0;
            cmd_resc_done <= 1'b0;
        end else begin
            cmd_resc_done <= 1'b0;
            case (rsc_state)
                RSC_IDLE: begin
                    if (cmd_resc_start) begin
                        rsc_idx   <= 9'd0;
                        rsc_state <= RSC_READ;
                    end
                end
                RSC_READ: rsc_state <= RSC_RUN;
                RSC_RUN:  rsc_state <= RSC_WAIT;
                RSC_WAIT: begin
                    if (resc_done) begin
                        if (rsc_idx + 9'd1 >= rsc_total) begin
                            rsc_state     <= RSC_IDLE;
                            cmd_resc_done <= 1'b1;
                        end else begin
                            rsc_idx   <= rsc_idx + 9'd1;
                            rsc_state <= RSC_READ;
                        end
                    end
                end
                default: rsc_state <= RSC_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 10. PV Systolic + O_acc Accumulation Sub-Engine
    // -------------------------------------------------------------------------
    typedef enum logic [3:0] {
        PV_IDLE      = 4'd0,
        PV_LOAD_P    = 4'd1,
        PV_LOAD_P_W  = 4'd2,
        PV_LO_START  = 4'd3,
        PV_LO_FEED   = 4'd4,
        PV_LO_WAIT   = 4'd5,
        PV_HI_START  = 4'd6,
        PV_HI_FEED   = 4'd7,
        PV_HI_WAIT   = 4'd8,
        PV_ACC_READ  = 4'd9,
        PV_ACC_RUN   = 4'd10,
        PV_ACC_WAIT  = 4'd11
    } pv_fsm_e;

    pv_fsm_e      pv_state;
    logic [3:0]   pv_sub_idx;
    logic [1:0]   pv_cb_idx;
    logic [2:0]   pv_p_cnt;
    logic [2:0]   pv_p_wr_slot;
    logic         pv_p_rd_r;
    logic [2:0]   pv_k_step;
    logic [2:0]   pv_acc_row;
    logic [127:0] pv_p_buf [0:7];
    logic [ARRAY_SIZE*ARRAY_SIZE*ACC_WIDTH-1:0] pv_lo_mat;
    logic [ARRAY_SIZE*ARRAY_SIZE*ACC_WIDTH-1:0] pv_hi_mat;
    logic [3:0]   pv_rows_in_sub;
    logic [6:0]   pv_rows_rem;

    assign pv_rows_rem    = cur_br_eff - {pv_sub_idx[2:0], 3'd0};
    assign pv_rows_in_sub = (pv_rows_rem >= 7'd8) ? 4'd8 : pv_rows_rem[3:0];

    logic [ARRAY_SIZE*DATA_WIDTH-1:0] pv_a_vec_lo;
    logic [ARRAY_SIZE*DATA_WIDTH-1:0] pv_a_vec_hi;
    logic [ARRAY_SIZE*O_ACC_WIDTH-1:0] pv_tile_row_40;

    genvar pr, pc;
    generate
        for (pr = 0; pr < ARRAY_SIZE; pr = pr + 1) begin : gen_pv_a
            logic [15:0] p_elem;
            assign p_elem = pv_p_buf[pr][pv_k_step*16 +: 16];
            assign pv_a_vec_lo[pr*8 +: 8] = p_elem[7:0];
            assign pv_a_vec_hi[pr*8 +: 8] = p_elem[15:8];
        end
        for (pc = 0; pc < ARRAY_SIZE; pc = pc + 1) begin : gen_pv_comb
            logic signed [31:0] lo_w;
            logic signed [31:0] hi_w;
            logic signed [39:0] lo_40;
            logic signed [39:0] hi_40;
            assign lo_w  = $signed(pv_lo_mat[((pv_acc_row * ARRAY_SIZE + pc) * 32) +: 32]);
            assign hi_w  = $signed(pv_hi_mat[((pv_acc_row * ARRAY_SIZE + pc) * 32) +: 32]);
            assign lo_40 = {{8{lo_w[31]}}, lo_w};
            assign hi_40 = {{8{hi_w[31]}}, hi_w};
            assign pv_tile_row_40[pc*40 +: 40] = (hi_40 <<< 8) + lo_40;
        end
    endgenerate

    assign accum_start      = (pv_state == PV_ACC_RUN);
    assign accum_o_in_flat  = oacc_rd_data;
    assign accum_pv_in_flat = pv_tile_row_40;

    integer pvi;
    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            pv_state     <= PV_IDLE;
            pv_sub_idx   <= 4'd0;
            pv_cb_idx    <= 2'd0;
            pv_p_cnt     <= 3'd0;
            pv_p_wr_slot <= 3'd0;
            pv_p_rd_r    <= 1'b0;
            pv_k_step    <= 3'd0;
            pv_acc_row   <= 3'd0;
            pv_lo_mat    <= '0;
            pv_hi_mat    <= '0;
            cmd_pv_done  <= 1'b0;
            for (pvi = 0; pvi < 8; pvi = pvi + 1) begin
                pv_p_buf[pvi] <= 128'd0;
            end
        end else begin
            cmd_pv_done  <= 1'b0;
            pv_p_rd_r    <= (pv_state == PV_LOAD_P);
            pv_p_wr_slot <= pv_p_cnt;

            if (pv_p_rd_r && p_rd_valid) begin
                pv_p_buf[pv_p_wr_slot] <= p_rd_data;
            end

            case (pv_state)
                PV_IDLE: begin
                    if (cmd_pv_start) begin
                        pv_sub_idx <= 4'd0;
                        pv_cb_idx  <= 2'd0;
                        pv_p_cnt   <= 3'd0;
                        pv_state   <= PV_LOAD_P;
                    end
                end

                PV_LOAD_P: begin
                    if (pv_p_cnt == 3'd7) begin
                        pv_state <= PV_LOAD_P_W;
                    end else begin
                        pv_p_cnt <= pv_p_cnt + 3'd1;
                    end
                end

                PV_LOAD_P_W: pv_state <= PV_LO_START;

                PV_LO_START: begin
                    pv_k_step <= 3'd0;
                    pv_state  <= PV_LO_FEED;
                end

                PV_LO_FEED: begin
                    if (sa_in_ready) begin
                        if (pv_k_step == 3'd7) begin
                            pv_state <= PV_LO_WAIT;
                        end else begin
                            pv_k_step <= pv_k_step + 3'd1;
                        end
                    end
                end

                PV_LO_WAIT: begin
                    if (sa_done) begin
                        pv_lo_mat <= sa_c_mat_out;
                        pv_state  <= PV_HI_START;
                    end
                end

                PV_HI_START: begin
                    pv_k_step <= 3'd0;
                    pv_state  <= PV_HI_FEED;
                end

                PV_HI_FEED: begin
                    if (sa_in_ready) begin
                        if (pv_k_step == 3'd7) begin
                            pv_state <= PV_HI_WAIT;
                        end else begin
                            pv_k_step <= pv_k_step + 3'd1;
                        end
                    end
                end

                PV_HI_WAIT: begin
                    if (sa_done) begin
                        pv_hi_mat  <= sa_c_mat_out;
                        pv_acc_row <= 3'd0;
                        pv_state   <= PV_ACC_READ;
                    end
                end

                PV_ACC_READ: pv_state <= PV_ACC_RUN;
                PV_ACC_RUN:  pv_state <= PV_ACC_WAIT;

                PV_ACC_WAIT: begin
                    if (accum_done) begin
                        if ({1'b0, pv_acc_row} + 4'd1 >= pv_rows_in_sub) begin
                            if (pv_cb_idx == 2'd3) begin
                                if (pv_sub_idx + 4'd1 >= cur_n_sub) begin
                                    pv_state    <= PV_IDLE;
                                    cmd_pv_done <= 1'b1;
                                end else begin
                                    pv_sub_idx <= pv_sub_idx + 4'd1;
                                    pv_cb_idx  <= 2'd0;
                                    pv_p_cnt   <= 3'd0;
                                    pv_state   <= PV_LOAD_P;
                                end
                            end else begin
                                pv_cb_idx <= pv_cb_idx + 2'd1;
                                pv_state  <= PV_LO_START;
                            end
                        end else begin
                            pv_acc_row <= pv_acc_row + 3'd1;
                            pv_state   <= PV_ACC_READ;
                        end
                    end
                end

                default: pv_state <= PV_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 11. Final Division Sub-Engine (BANK_OACC in-place O_acc -> O_fp)
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        FDV_IDLE  = 3'd0,
        FDV_READ  = 3'd1,
        FDV_LATCH = 3'd2,
        FDV_START = 3'd3,
        FDV_WAIT  = 3'd4,
        FDV_WRITE = 3'd5
    } fdv_fsm_e;

    fdv_fsm_e              fdv_state;
    logic [8:0]            fdv_idx;
    logic [8:0]            fdv_total;
    logic [2:0]            fdv_lane;
    logic [319:0]          fdv_oacc_r;
    logic signed [31:0]    fdv_l_acc_r;
    logic [319:0]          fdv_ofp_word_r;

    assign fdv_total = {cur_br_eff, 2'd0};
    assign div_start = (fdv_state == FDV_START);
    assign div_o_acc = $signed(fdv_oacc_r[(fdv_lane * 40) +: 40]);
    assign div_l_acc = fdv_l_acc_r;

    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            fdv_state      <= FDV_IDLE;
            fdv_idx        <= 9'd0;
            fdv_lane       <= 3'd0;
            fdv_oacc_r     <= '0;
            fdv_l_acc_r    <= 32'sd0;
            fdv_ofp_word_r <= '0;
            cmd_div_done   <= 1'b0;
        end else begin
            cmd_div_done <= 1'b0;
            case (fdv_state)
                FDV_IDLE: begin
                    if (cmd_div_start) begin
                        fdv_idx   <= 9'd0;
                        fdv_state <= FDV_READ;
                    end
                end
                FDV_READ: fdv_state <= FDV_LATCH;
                FDV_LATCH: begin
                    fdv_oacc_r     <= oacc_rd_data;
                    fdv_l_acc_r    <= $signed(ml_rd_data[63:32]);
                    fdv_ofp_word_r <= '0;
                    fdv_lane       <= 3'd0;
                    fdv_state      <= FDV_START;
                end
                FDV_START: fdv_state <= FDV_WAIT;
                FDV_WAIT: begin
                    if (div_done) begin
                        fdv_ofp_word_r[(fdv_lane * 40) +: 40] <= {{8{div_o_fp[31]}}, div_o_fp};
                        if (fdv_lane == 3'd7) begin
                            fdv_state <= FDV_WRITE;
                        end else begin
                            fdv_lane  <= fdv_lane + 3'd1;
                            fdv_state <= FDV_START;
                        end
                    end
                end
                FDV_WRITE: begin
                    if (fdv_idx + 9'd1 >= fdv_total) begin
                        fdv_state    <= FDV_IDLE;
                        cmd_div_done <= 1'b1;
                    end else begin
                        fdv_idx   <= fdv_idx + 9'd1;
                        fdv_state <= FDV_READ;
                    end
                end
                default: fdv_state <= FDV_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 12. Requant Out Sub-Engine (BANK_OACC O_fp -> requant -> BANK_Q[q_bank_sel])
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        ROU_IDLE = 2'd0,
        ROU_READ = 2'd1,
        ROU_REQ  = 2'd2,
        ROU_WAIT = 2'd3
    } rou_fsm_e;

    rou_fsm_e   rou_state;
    logic [8:0] rou_idx;
    logic [8:0] rou_total;

    assign rou_total = {cur_br_eff, 2'd0};

    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            rou_state        <= ROU_IDLE;
            rou_idx          <= 9'd0;
            cmd_req_out_done <= 1'b0;
        end else begin
            cmd_req_out_done <= 1'b0;
            case (rou_state)
                ROU_IDLE: begin
                    if (cmd_req_out_start) begin
                        rou_idx   <= 9'd0;
                        rou_state <= ROU_READ;
                    end
                end
                ROU_READ: rou_state <= ROU_REQ;
                ROU_REQ:  rou_state <= ROU_WAIT;
                ROU_WAIT: begin
                    if (req_valid_out) begin
                        if (rou_idx + 9'd1 >= rou_total) begin
                            rou_state        <= ROU_IDLE;
                            cmd_req_out_done <= 1'b1;
                        end else begin
                            rou_idx   <= rou_idx + 9'd1;
                            rou_state <= ROU_READ;
                        end
                    end
                end
                default: rou_state <= ROU_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 13. Store O Block Sub-Engine (BANK_Q[q_bank_sel] -> DMA Write)
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        STO_IDLE = 2'd0,
        STO_READ = 2'd1,
        STO_LATCH = 2'd2,
        STO_SEND = 2'd3
    } sto_fsm_e;

    sto_fsm_e    sto_state;
    logic [8:0]  sto_idx;
    logic [8:0]  sto_total;
    logic [63:0] sto_data_r;

    assign sto_total    = {cur_br_eff, 2'd0};
    assign dma_wr_valid = (sto_state == STO_SEND);
    assign dma_wr_head  = cur_head;
    assign dma_wr_row   = {cur_q_blk, 6'd0} + {5'd0, sto_idx[7:2]};
    assign dma_wr_slice = sto_idx[1:0];
    assign dma_wr_data  = sto_data_r;

    always_ff @(posedge clk or negedge rst_n_sync) begin
        if (!rst_n_sync) begin
            sto_state         <= STO_IDLE;
            sto_idx           <= 9'd0;
            sto_data_r        <= 64'd0;
            cmd_store_o_done  <= 1'b0;
        end else begin
            cmd_store_o_done <= 1'b0;
            case (sto_state)
                STO_IDLE: begin
                    if (cmd_store_o_start) begin
                        sto_idx   <= 9'd0;
                        sto_state <= STO_READ;
                    end
                end
                STO_READ: sto_state <= STO_LATCH;
                STO_LATCH: begin
                    sto_data_r <= q_rd_data[q_bank_sel];
                    sto_state  <= STO_SEND;
                end
                STO_SEND: begin
                    if (dma_wr_ready) begin
                        if (sto_idx + 9'd1 >= sto_total) begin
                            sto_state        <= STO_IDLE;
                            cmd_store_o_done <= 1'b1;
                        end else begin
                            sto_idx   <= sto_idx + 9'd1;
                            sto_state <= STO_READ;
                        end
                    end
                end
                default: sto_state <= STO_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 14. Systolic Array & Requantizer Muxing
    // -------------------------------------------------------------------------
    logic                            pv_feeding_lo;
    logic                            pv_feeding_hi;
    logic [ARRAY_SIZE*ACC_WIDTH-1:0] rou_val_packed;
    logic [63:0]                     v_rd_data_active;
    logic [255:0]                    s_rd_data_scratch;
    logic [7:0]                      rou_idx_lo;
    logic [7:0]                      sto_idx_lo;
    logic [5:0]                      rqk_row_lo;
    logic [5:0]                      smf_row_lo;
    logic [2:0]                      pv_sub_lo;
    logic [5:0]                      fdv_row_lo;
    logic [7:0]                      fdv_idx_lo;
    logic [7:0]                      rsc_idx_lo;

    assign pv_feeding_lo     = (pv_state == PV_LO_FEED);
    assign pv_feeding_hi     = (pv_state == PV_HI_FEED);
    assign v_rd_data_active  = kv_bank_sel ? v_rd_data[1] : v_rd_data[0];
    assign s_rd_data_scratch = s_bank_sel  ? s_rd_data[0] : s_rd_data[1];
    assign rou_idx_lo        = rou_idx[7:0];
    assign sto_idx_lo        = sto_idx[7:0];
    assign rqk_row_lo        = rqk_row[5:0];
    assign smf_row_lo        = smf_row[5:0];
    assign pv_sub_lo         = pv_sub_idx[2:0];
    assign fdv_row_lo        = fdv_idx[7:2];
    assign fdv_idx_lo        = fdv_idx[7:0];
    assign rsc_idx_lo        = rsc_idx[7:0];

    always_comb begin
        sa_start     = 1'b0;
        sa_clear_acc = 1'b1;
        sa_mode      = MODE_QKT;
        sa_k_len     = 7'd32;
        sa_in_valid  = 1'b0;
        sa_a_vec     = '0;
        sa_b_vec     = '0;

        if (qkt_state == QKT_SA_START) begin
            sa_start     = 1'b1;
            sa_clear_acc = 1'b1;
            sa_mode      = MODE_QKT;
            sa_k_len     = 7'd32;
        end else if (qkt_state == QKT_SA_FEED) begin
            sa_in_valid = 1'b1;
            sa_a_vec    = qkt_a_vec;
            sa_b_vec    = qkt_b_vec;
        end else if (pv_state == PV_LO_START) begin
            sa_start     = 1'b1;
            sa_clear_acc = 1'b1;
            sa_mode      = MODE_PV_LO;
            sa_k_len     = 7'd8;
        end else if (pv_state == PV_HI_START) begin
            sa_start     = 1'b1;
            sa_clear_acc = 1'b1;
            sa_mode      = MODE_PV_HI;
            sa_k_len     = 7'd8;
        end else if (pv_feeding_lo || pv_feeding_hi) begin
            sa_in_valid = 1'b1;
            sa_a_vec    = pv_feeding_lo ? pv_a_vec_lo : pv_a_vec_hi;
            sa_b_vec    = v_rd_data_active;
        end
    end

    genvar ri;
    generate
        for (ri = 0; ri < ARRAY_SIZE; ri = ri + 1) begin : gen_rou_pack
            assign rou_val_packed[ri*32 +: 32] = oacc_rd_data[ri*40 +: 32];
        end
    endgenerate

    always_comb begin
        req_valid_in = 1'b0;
        req_val_in   = '0;
        req_m0       = lat_qk_m0;
        req_shift    = lat_qk_shift;
        req_zp       = '0;
        req_clip_en  = 1'b0;

        if (rqk_state == RQK_REQ) begin
            req_valid_in = 1'b1;
            req_val_in   = s_rd_data_scratch;
            req_m0       = lat_qk_m0;
            req_shift    = lat_qk_shift;
            req_zp       = '0;
            req_clip_en  = 1'b0;
        end else if (rou_state == ROU_REQ) begin
            req_valid_in = 1'b1;
            req_val_in   = rou_val_packed;
            req_m0       = lat_out_m0;
            req_shift    = lat_out_shift;
            req_zp       = lat_out_zp;
            req_clip_en  = 1'b1;
        end
    end

    // -------------------------------------------------------------------------
    // 15. SRAM Port Arbitration (Strictly Disjoint Per-State Ownership)
    // -------------------------------------------------------------------------
    // BANK_Q[0:1]
    always_comb begin
        q_wr_en[0]   = 1'b0;
        q_wr_addr[0] = 8'd0;
        q_wr_data[0] = 64'd0;
        q_wr_en[1]   = 1'b0;
        q_wr_addr[1] = 8'd0;
        q_wr_data[1] = 64'd0;
        q_rd_en[0]   = 1'b0;
        q_rd_addr[0] = 8'd0;
        q_rd_en[1]   = 1'b0;
        q_rd_addr[1] = 8'd0;

        if (lq_wr_en) begin
            if (!q_bank_sel) begin
                q_wr_en[0]   = 1'b1;
                q_wr_addr[0] = lq_wr_addr;
                q_wr_data[0] = lq_wr_data;
            end else begin
                q_wr_en[1]   = 1'b1;
                q_wr_addr[1] = lq_wr_addr;
                q_wr_data[1] = lq_wr_data;
            end
        end else if (rou_state == ROU_WAIT && req_valid_out) begin
            if (!q_bank_sel) begin
                q_wr_en[0]   = 1'b1;
                q_wr_addr[0] = rou_idx_lo;
                q_wr_data[0] = req_out_int8;
            end else begin
                q_wr_en[1]   = 1'b1;
                q_wr_addr[1] = rou_idx_lo;
                q_wr_data[1] = req_out_int8;
            end
        end

        if (qkt_rd_en) begin
            if (!q_bank_sel) begin
                q_rd_en[0]   = 1'b1;
                q_rd_addr[0] = qkt_q_rd_addr;
            end else begin
                q_rd_en[1]   = 1'b1;
                q_rd_addr[1] = qkt_q_rd_addr;
            end
        end else if (sto_state == STO_READ) begin
            if (!q_bank_sel) begin
                q_rd_en[0]   = 1'b1;
                q_rd_addr[0] = sto_idx_lo;
            end else begin
                q_rd_en[1]   = 1'b1;
                q_rd_addr[1] = sto_idx_lo;
            end
        end
    end

    // BANK_K[0:1] & BANK_V[0:1]
    logic       pv_v_rd_en;
    logic [4:0] pv_v_rd_addr;

    always_comb begin
        pv_v_rd_en   = 1'b0;
        pv_v_rd_addr = 5'd0;
        if (pv_state == PV_LO_START || pv_state == PV_HI_START) begin
            pv_v_rd_en   = 1'b1;
            pv_v_rd_addr = {3'd0, pv_cb_idx};
        end else if ((pv_state == PV_LO_FEED || pv_state == PV_HI_FEED) && sa_in_ready && (pv_k_step < 3'd7)) begin
            pv_v_rd_en   = 1'b1;
            pv_v_rd_addr = {(pv_k_step + 3'd1), pv_cb_idx};
        end
    end

    always_comb begin
        k_wr_en[0]   = 1'b0;
        k_wr_addr[0] = 5'd0;
        k_wr_data[0] = 64'd0;
        k_wr_en[1]   = 1'b0;
        k_wr_addr[1] = 5'd0;
        k_wr_data[1] = 64'd0;
        k_rd_en[0]   = 1'b0;
        k_rd_addr[0] = 5'd0;
        k_rd_en[1]   = 1'b0;
        k_rd_addr[1] = 5'd0;

        v_wr_en[0]   = 1'b0;
        v_wr_addr[0] = 5'd0;
        v_wr_data[0] = 64'd0;
        v_wr_en[1]   = 1'b0;
        v_wr_addr[1] = 5'd0;
        v_wr_data[1] = 64'd0;
        v_rd_en[0]   = 1'b0;
        v_rd_addr[0] = 5'd0;
        v_rd_en[1]   = 1'b0;
        v_rd_addr[1] = 5'd0;

        if (lkv_wr_k_en) begin
            if (!lkv_bank_r) begin
                k_wr_en[0]   = 1'b1;
                k_wr_addr[0] = lkv_wr_k_addr;
                k_wr_data[0] = lkv_wr_k_data;
            end else begin
                k_wr_en[1]   = 1'b1;
                k_wr_addr[1] = lkv_wr_k_addr;
                k_wr_data[1] = lkv_wr_k_data;
            end
        end
        if (lkv_wr_v_en) begin
            if (!lkv_bank_r) begin
                v_wr_en[0]   = 1'b1;
                v_wr_addr[0] = lkv_wr_v_addr;
                v_wr_data[0] = lkv_wr_v_data;
            end else begin
                v_wr_en[1]   = 1'b1;
                v_wr_addr[1] = lkv_wr_v_addr;
                v_wr_data[1] = lkv_wr_v_data;
            end
        end

        if (qkt_rd_en) begin
            if (!kv_bank_sel) begin
                k_rd_en[0]   = 1'b1;
                k_rd_addr[0] = qkt_k_rd_addr;
            end else begin
                k_rd_en[1]   = 1'b1;
                k_rd_addr[1] = qkt_k_rd_addr;
            end
        end

        if (pv_v_rd_en) begin
            if (!kv_bank_sel) begin
                v_rd_en[0]   = 1'b1;
                v_rd_addr[0] = pv_v_rd_addr;
            end else begin
                v_rd_en[1]   = 1'b1;
                v_rd_addr[1] = pv_v_rd_addr;
            end
        end
    end

    // BANK_S[0:1]
    always_comb begin
        s_wr_en[0]   = 1'b0;
        s_wr_addr[0] = 6'd0;
        s_wr_data[0] = 256'd0;
        s_wr_en[1]   = 1'b0;
        s_wr_addr[1] = 6'd0;
        s_wr_data[1] = 256'd0;
        s_rd_en[0]   = 1'b0;
        s_rd_addr[0] = 6'd0;
        s_rd_en[1]   = 1'b0;
        s_rd_addr[1] = 6'd0;

        if (qkt_s_wr_en) begin
            // Write raw S_int32 to scratch bank ~s_bank_sel
            if (s_bank_sel) begin
                s_wr_en[0]   = 1'b1;
                s_wr_addr[0] = qkt_s_wr_addr;
                s_wr_data[0] = qkt_s_wr_data;
            end else begin
                s_wr_en[1]   = 1'b1;
                s_wr_addr[1] = qkt_s_wr_addr;
                s_wr_data[1] = qkt_s_wr_data;
            end
        end else if (rqk_state == RQK_WAIT && req_valid_out) begin
            // Write scaled S_fp to active bank s_bank_sel
            if (!s_bank_sel) begin
                s_wr_en[0]   = 1'b1;
                s_wr_addr[0] = rqk_row_lo;
                s_wr_data[0] = req_out_int32;
            end else begin
                s_wr_en[1]   = 1'b1;
                s_wr_addr[1] = rqk_row_lo;
                s_wr_data[1] = req_out_int32;
            end
        end

        if (rqk_state == RQK_READ) begin
            if (s_bank_sel) begin
                s_rd_en[0]   = 1'b1;
                s_rd_addr[0] = rqk_row_lo;
            end else begin
                s_rd_en[1]   = 1'b1;
                s_rd_addr[1] = rqk_row_lo;
            end
        end else if (smf_state == SMF_READ) begin
            if (!s_bank_sel) begin
                s_rd_en[0]   = 1'b1;
                s_rd_addr[0] = smf_row_lo;
            end else begin
                s_rd_en[1]   = 1'b1;
                s_rd_addr[1] = smf_row_lo;
            end
        end
    end

    // BANK_P
    always_comb begin
        p_wr_en   = (smf_state == SMF_WAIT) && sm_done;
        p_wr_addr = smf_row_lo;
        p_wr_data = sm_p_fp_flat;
        p_rd_en   = (pv_state == PV_LOAD_P);
        p_rd_addr = {pv_sub_lo, pv_p_cnt};
    end

    // BANK_ML
    always_comb begin
        ml_wr_en   = 1'b0;
        ml_wr_addr = 6'd0;
        ml_wr_data = 64'd0;
        ml_rd_en   = 1'b0;
        ml_rd_addr = 6'd0;

        if (lq_ml_init_wr) begin
            ml_wr_en   = 1'b1;
            ml_wr_addr = lq_ml_init_addr;
            ml_wr_data = {32'd0, NEG_INF_INT32};
        end else if (smf_state == SMF_WAIT && sm_done) begin
            ml_wr_en   = 1'b1;
            ml_wr_addr = smf_row_lo;
            ml_wr_data = {sm_l_new, sm_m_new};
        end

        if (smf_state == SMF_READ) begin
            ml_rd_en   = 1'b1;
            ml_rd_addr = smf_row_lo;
        end else if (fdv_state == FDV_READ) begin
            ml_rd_en   = 1'b1;
            ml_rd_addr = fdv_row_lo;
        end
    end

    // BANK_OACC
    always_comb begin
        oacc_wr_en   = 1'b0;
        oacc_wr_addr = 8'd0;
        oacc_wr_data = 320'd0;
        oacc_rd_en   = 1'b0;
        oacc_rd_addr = 8'd0;

        if (lq_oacc_init_wr) begin
            oacc_wr_en   = 1'b1;
            oacc_wr_addr = lq_oacc_init_addr;
            oacc_wr_data = 320'd0;
        end else if (rsc_state == RSC_WAIT && resc_done) begin
            oacc_wr_en   = 1'b1;
            oacc_wr_addr = rsc_idx_lo;
            oacc_wr_data = resc_o_out_flat;
        end else if (pv_state == PV_ACC_WAIT && accum_done) begin
            oacc_wr_en   = 1'b1;
            oacc_wr_addr = {pv_sub_lo, pv_acc_row, pv_cb_idx};
            oacc_wr_data = accum_o_out_flat;
        end else if (fdv_state == FDV_WRITE) begin
            oacc_wr_en   = 1'b1;
            oacc_wr_addr = fdv_idx_lo;
            oacc_wr_data = fdv_ofp_word_r;
        end

        if (rsc_state == RSC_READ) begin
            oacc_rd_en   = 1'b1;
            oacc_rd_addr = rsc_idx_lo;
        end else if (pv_state == PV_ACC_READ) begin
            oacc_rd_en   = 1'b1;
            oacc_rd_addr = {pv_sub_lo, pv_acc_row, pv_cb_idx};
        end else if (fdv_state == FDV_READ) begin
            oacc_rd_en   = 1'b1;
            oacc_rd_addr = fdv_idx_lo;
        end else if (rou_state == ROU_READ) begin
            oacc_rd_en   = 1'b1;
            oacc_rd_addr = rou_idx_lo;
        end
    end

endmodule : attention_top
