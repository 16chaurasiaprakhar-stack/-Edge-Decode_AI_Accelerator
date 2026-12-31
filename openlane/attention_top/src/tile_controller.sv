// Master 15-state FSM controller for EdgeDecode attention accelerator.
// Sequences heads (0..n_heads-1), query blocks (Br=64/1), and K/V tiles (Bc=8)
// with causal tile skip, j==0 O_acc rescale bypass, and ping-pong bank control.
module tile_controller
    import pkg_params::*;
(
    input  logic                            clk,
    input  logic                            rst_n,

    // Host CSR & handshake (already synchronized to clk)
    input  logic                            start,
    input  logic [1:0]                      cfg_n_heads,
    input  logic [10:0]                     cfg_seq_len_q,
    input  logic [10:0]                     cfg_seq_len_kv,
    input  logic signed [11:0]              cfg_q_offset,
    input  logic                            cfg_causal,

    output logic                            busy,
    output logic                            done,
    output logic                            irq,
    output ctrl_state_e                     state_dbg,

    // Latched geometry & loop indices for datapath
    output logic [1:0]                      cur_head,
    output logic [4:0]                      cur_q_blk,
    output logic [7:0]                      cur_kv_tile,
    output logic [6:0]                      cur_br_eff,
    output logic [3:0]                      cur_n_sub,
    output logic [7:0]                      cur_n_kv_tiles,
    output logic [3:0]                      cur_kv_len,
    output logic signed [12:0]              cur_q_blk_pos,

    // Ping-pong bank selectors
    output logic                            q_bank_sel,
    output logic                            kv_bank_sel,
    output logic                            s_bank_sel,

    // Sub-block execution start/done handshakes to attention_top datapath
    output logic                            cmd_load_q_start,
    input  logic                            cmd_load_q_done,

    output logic                            cmd_load_kv_start,
    output logic [7:0]                      cmd_load_kv_tile,
    output logic                            cmd_load_kv_bank,
    output logic [3:0]                      cmd_load_kv_len,
    input  logic                            cmd_load_kv_done,

    output logic                            cmd_qkt_start,
    input  logic                            cmd_qkt_done,

    output logic                            cmd_req_qk_start,
    input  logic                            cmd_req_qk_done,

    output logic                            cmd_sm_start,
    input  logic                            cmd_sm_done,

    output logic                            cmd_resc_start,
    input  logic                            cmd_resc_done,

    output logic                            cmd_pv_start,
    input  logic                            cmd_pv_done,

    output logic                            cmd_div_start,
    input  logic                            cmd_div_done,

    output logic                            cmd_req_out_start,
    input  logic                            cmd_req_out_done,

    output logic                            cmd_store_o_start,
    input  logic                            cmd_store_o_done
);

    ctrl_state_e state;

    logic [1:0]         lat_n_heads;
    logic [10:0]        lat_seq_q;
    logic [10:0]        lat_seq_kv;
    logic signed [11:0] lat_q_offset;
    logic               lat_causal;

    logic [4:0]         n_q_blocks;
    logic [7:0]         n_kv_tiles;
    logic [1:0]         h_cnt;
    logic [4:0]         i_blk;
    logic [7:0]         j_tile;

    // Ping-pong K/V prefetch tracker
    logic               kv_dma_active;
    logic [7:0]         kv_dma_tile;
    logic               kv_dma_bank;
    logic               kv_prefetch_ready;
    logic [7:0]         kv_prefetch_tile;
    logic               kv_prefetch_bank;

    // Current block/tile effective dimensions (continuous assign avoids iverilog always_comb slice sorry)
    logic [10:0]        q_rem;
    logic [6:0]         br_eff_comb;
    logic [6:0]         br_eff_p7;
    logic [3:0]         n_sub_comb;
    logic [10:0]        kv_rem;
    logic [3:0]         kv_len_comb;
    logic [11:0]        q_blk_sum12;
    logic [11:0]        kv_tile_sum12;
    logic signed [12:0] cur_q_blk_pos_r;
    logic signed [12:0] r_end_pos_comb;
    logic signed [12:0] k_start_pos_comb;
    logic               causal_skip_cur;

    // Next-tile prefetch eligibility
    logic [7:0]         j_next;
    logic [10:0]        kv_next_rem;
    logic [3:0]         kv_next_len;
    logic signed [12:0] k_next_pos;
    logic               can_prefetch_next;

    // Sub-operation issued pulse guard inside wait states
    logic               sub_started;

    assign state_dbg        = state;
    assign busy             = (state != ST_IDLE) && (state != ST_DONE);
    assign done             = (state == ST_DONE);
    assign irq              = (state == ST_DONE);

    assign cur_head         = h_cnt;
    assign cur_q_blk        = i_blk;
    assign cur_kv_tile      = j_tile;
    assign cur_n_kv_tiles   = n_kv_tiles;

    assign q_rem            = lat_seq_q - ({6'd0, i_blk} * 11'd64);
    assign br_eff_comb      = (q_rem >= 11'd64) ? 7'd64 : q_rem[6:0];
    assign br_eff_p7        = br_eff_comb + 7'd7;
    assign n_sub_comb       = br_eff_p7[6:3];

    assign q_blk_sum12      = {1'b0, cfg_seq_len_q} + 12'd63;
    assign kv_tile_sum12    = {1'b0, cfg_seq_len_kv} + 12'd7;

    assign kv_rem           = lat_seq_kv - ({3'd0, j_tile} * 11'd8);
    assign kv_len_comb      = (kv_rem >= 11'd8) ? 4'd8 : kv_rem[3:0];

    // cur_q_blk_pos_r is registered on block/head boundaries to keep u_ctrl -> u_softmax off the critical path
    assign r_end_pos_comb   = cur_q_blk_pos_r + $signed({6'd0, br_eff_comb}) - 13'sd1;
    assign k_start_pos_comb = $signed({2'd0, j_tile, 3'd0});
    assign causal_skip_cur  = lat_causal && (k_start_pos_comb > r_end_pos_comb);

    assign cur_br_eff       = br_eff_comb;
    assign cur_n_sub        = n_sub_comb;
    assign cur_kv_len       = kv_len_comb;
    assign cur_q_blk_pos    = cur_q_blk_pos_r;

    assign j_next            = j_tile + 8'd1;
    assign kv_next_rem       = lat_seq_kv - ({3'd0, j_next} * 11'd8);
    assign kv_next_len       = (kv_next_rem >= 11'd8) ? 4'd8 : kv_next_rem[3:0];
    assign k_next_pos        = $signed({2'd0, j_next, 3'd0});
    assign can_prefetch_next = (j_next < n_kv_tiles) && (!lat_causal || (k_next_pos <= r_end_pos_comb));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= ST_IDLE;
            lat_n_heads       <= 2'd0;
            lat_seq_q         <= 11'd0;
            lat_seq_kv        <= 11'd0;
            lat_q_offset      <= 12'sd0;
            lat_causal        <= 1'b0;
            n_q_blocks        <= 5'd0;
            n_kv_tiles        <= 8'd0;
            h_cnt             <= 2'd0;
            i_blk             <= 5'd0;
            j_tile            <= 8'd0;
            cur_q_blk_pos_r   <= 13'sd0;
            q_bank_sel        <= 1'b0;
            kv_bank_sel       <= 1'b0;
            s_bank_sel        <= 1'b0;
            kv_dma_active     <= 1'b0;
            kv_dma_tile       <= 8'd0;
            kv_dma_bank       <= 1'b0;
            kv_prefetch_ready <= 1'b0;
            kv_prefetch_tile  <= 8'd0;
            kv_prefetch_bank  <= 1'b0;
            sub_started       <= 1'b0;
            cmd_load_q_start  <= 1'b0;
            cmd_load_kv_start <= 1'b0;
            cmd_load_kv_tile  <= 8'd0;
            cmd_load_kv_bank  <= 1'b0;
            cmd_load_kv_len   <= 4'd0;
            cmd_qkt_start     <= 1'b0;
            cmd_req_qk_start  <= 1'b0;
            cmd_sm_start      <= 1'b0;
            cmd_resc_start    <= 1'b0;
            cmd_pv_start      <= 1'b0;
            cmd_div_start     <= 1'b0;
            cmd_req_out_start <= 1'b0;
            cmd_store_o_start <= 1'b0;
        end else begin
            // Clear 1-cycle command strobes by default
            cmd_load_q_start  <= 1'b0;
            cmd_load_kv_start <= 1'b0;
            cmd_qkt_start     <= 1'b0;
            cmd_req_qk_start  <= 1'b0;
            cmd_sm_start      <= 1'b0;
            cmd_resc_start    <= 1'b0;
            cmd_pv_start      <= 1'b0;
            cmd_div_start     <= 1'b0;
            cmd_req_out_start <= 1'b0;
            cmd_store_o_start <= 1'b0;

            // Track background K/V DMA completion independent of compute FSM
            if (kv_dma_active && cmd_load_kv_done) begin
                kv_dma_active     <= 1'b0;
                kv_prefetch_ready <= 1'b1;
                kv_prefetch_tile  <= kv_dma_tile;
                kv_prefetch_bank  <= kv_dma_bank;
            end

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        lat_n_heads       <= cfg_n_heads;
                        lat_seq_q         <= (cfg_seq_len_q > 11'd1984) ? 11'd1984 : cfg_seq_len_q;
                        lat_seq_kv        <= (cfg_seq_len_kv > 11'd2040) ? 11'd2040 : cfg_seq_len_kv;
                        lat_q_offset      <= cfg_q_offset;
                        lat_causal        <= cfg_causal;
                        n_q_blocks        <= (cfg_seq_len_q > 11'd1984) ? 5'd31 : q_blk_sum12[10:6];
                        n_kv_tiles        <= (cfg_seq_len_kv > 11'd2040) ? 8'd255 : kv_tile_sum12[10:3];
                        h_cnt             <= 2'd0;
                        i_blk             <= 5'd0;
                        j_tile            <= 8'd0;
                        cur_q_blk_pos_r   <= $signed({cfg_q_offset[11], cfg_q_offset});
                        q_bank_sel        <= 1'b0;
                        kv_bank_sel       <= 1'b0;
                        s_bank_sel        <= 1'b0;
                        kv_dma_active     <= 1'b0;
                        kv_prefetch_ready <= 1'b0;
                        sub_started       <= 1'b0;

                        if (cfg_n_heads == 2'd0 || cfg_seq_len_q == 11'd0 || cfg_seq_len_kv == 11'd0) begin
                            state <= ST_DONE;
                        end else begin
                            state <= ST_INIT_HEAD;
                        end
                    end
                end

                ST_INIT_HEAD: begin
                    i_blk             <= 5'd0;
                    j_tile            <= 8'd0;
                    cur_q_blk_pos_r   <= $signed({lat_q_offset[11], lat_q_offset});
                    kv_prefetch_ready <= 1'b0;
                    sub_started       <= 1'b0;
                    state             <= ST_LOAD_Q_BLOCK;
                end

                ST_LOAD_Q_BLOCK: begin
                    if (!sub_started) begin
                        cmd_load_q_start  <= 1'b1;
                        sub_started       <= 1'b1;
                        j_tile            <= 8'd0;
                        kv_prefetch_ready <= 1'b0;
                    end else if (cmd_load_q_done) begin
                        sub_started <= 1'b0;
                        state       <= ST_CHECK_CAUSAL;
                    end
                end

                ST_CHECK_CAUSAL: begin
                    sub_started <= 1'b0;
                    if (causal_skip_cur) begin
                        state <= ST_NEXT_KV_TILE;
                    end else begin
                        state <= ST_LOAD_KV_TILE;
                    end
                end

                ST_LOAD_KV_TILE: begin
                    if (kv_prefetch_ready && (kv_prefetch_tile == j_tile)) begin
                        // Prefetched tile already sits in kv_prefetch_bank; swap active bank
                        kv_bank_sel       <= kv_prefetch_bank;
                        kv_prefetch_ready <= 1'b0;
                        sub_started       <= 1'b0;
                        state             <= ST_SYSTOLIC_QKT;

                        // Launch background prefetch for j_tile + 1 into the freed bank
                        if (can_prefetch_next && !kv_dma_active) begin
                            cmd_load_kv_start <= 1'b1;
                            cmd_load_kv_tile  <= j_next;
                            cmd_load_kv_bank  <= ~kv_prefetch_bank;
                            cmd_load_kv_len   <= kv_next_len;
                            kv_dma_active     <= 1'b1;
                            kv_dma_tile       <= j_next;
                            kv_dma_bank       <= ~kv_prefetch_bank;
                        end
                    end else if (!kv_dma_active && !sub_started) begin
                        // Start blocking K/V load into kv_bank_sel
                        cmd_load_kv_start <= 1'b1;
                        cmd_load_kv_tile  <= j_tile;
                        cmd_load_kv_bank  <= kv_bank_sel;
                        cmd_load_kv_len   <= kv_len_comb;
                        kv_dma_active     <= 1'b1;
                        kv_dma_tile       <= j_tile;
                        kv_dma_bank       <= kv_bank_sel;
                        sub_started       <= 1'b1;
                    end
                end

                ST_SYSTOLIC_QKT: begin
                    if (!sub_started) begin
                        cmd_qkt_start <= 1'b1;
                        sub_started   <= 1'b1;
                        // Ensure next-tile prefetch starts if it wasn't triggered on transition
                        if (can_prefetch_next && !kv_dma_active && !kv_prefetch_ready) begin
                            cmd_load_kv_start <= 1'b1;
                            cmd_load_kv_tile  <= j_next;
                            cmd_load_kv_bank  <= ~kv_bank_sel;
                            cmd_load_kv_len   <= kv_next_len;
                            kv_dma_active     <= 1'b1;
                            kv_dma_tile       <= j_next;
                            kv_dma_bank       <= ~kv_bank_sel;
                        end
                    end else if (cmd_qkt_done) begin
                        sub_started <= 1'b0;
                        state       <= ST_REQUANT_QK;
                    end
                end

                ST_REQUANT_QK: begin
                    if (!sub_started) begin
                        cmd_req_qk_start <= 1'b1;
                        sub_started      <= 1'b1;
                    end else if (cmd_req_qk_done) begin
                        sub_started <= 1'b0;
                        state       <= ST_SOFTMAX_UPDATE;
                    end
                end

                ST_SOFTMAX_UPDATE: begin
                    if (!sub_started) begin
                        cmd_sm_start <= 1'b1;
                        sub_started  <= 1'b1;
                    end else if (cmd_sm_done) begin
                        sub_started <= 1'b0;
                        if (j_tile == 8'd0) begin
                            // First K/V tile: O_acc starts at zero, bypass O_acc rescale
                            state <= ST_SYSTOLIC_PV;
                        end else begin
                            state <= ST_RESCALE_O;
                        end
                    end
                end

                ST_RESCALE_O: begin
                    if (!sub_started) begin
                        cmd_resc_start <= 1'b1;
                        sub_started    <= 1'b1;
                    end else if (cmd_resc_done) begin
                        sub_started <= 1'b0;
                        state       <= ST_SYSTOLIC_PV;
                    end
                end

                ST_SYSTOLIC_PV: begin
                    if (!sub_started) begin
                        cmd_pv_start <= 1'b1;
                        sub_started  <= 1'b1;
                    end else if (cmd_pv_done) begin
                        sub_started <= 1'b0;
                        state       <= ST_NEXT_KV_TILE;
                    end
                end

                ST_NEXT_KV_TILE: begin
                    s_bank_sel <= ~s_bank_sel;
                    if (j_tile + 8'd1 < n_kv_tiles) begin
                        j_tile <= j_tile + 8'd1;
                        state  <= ST_CHECK_CAUSAL;
                    end else begin
                        state  <= ST_FINAL_DIV;
                    end
                end

                ST_FINAL_DIV: begin
                    if (!sub_started) begin
                        cmd_div_start <= 1'b1;
                        sub_started   <= 1'b1;
                    end else if (cmd_div_done) begin
                        sub_started <= 1'b0;
                        state       <= ST_REQUANT_OUT;
                    end
                end

                ST_REQUANT_OUT: begin
                    if (!sub_started) begin
                        cmd_req_out_start <= 1'b1;
                        sub_started       <= 1'b1;
                    end else if (cmd_req_out_done) begin
                        sub_started <= 1'b0;
                        state       <= ST_STORE_O_BLOCK;
                    end
                end

                ST_STORE_O_BLOCK: begin
                    if (!sub_started) begin
                        cmd_store_o_start <= 1'b1;
                        sub_started       <= 1'b1;
                    end else if (cmd_store_o_done) begin
                        sub_started <= 1'b0;
                        q_bank_sel  <= ~q_bank_sel;
                        if (i_blk + 5'd1 < n_q_blocks) begin
                            i_blk           <= i_blk + 5'd1;
                            cur_q_blk_pos_r <= cur_q_blk_pos_r + 13'sd64;
                            state           <= ST_LOAD_Q_BLOCK;
                        end else if (h_cnt + 2'd1 < lat_n_heads) begin
                            h_cnt <= h_cnt + 2'd1;
                            state <= ST_INIT_HEAD;
                        end else begin
                            state <= ST_DONE;
                        end
                    end
                end

                ST_DONE: begin
                    if (!start) begin
                        state <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule : tile_controller
