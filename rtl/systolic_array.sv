// 8x8 Output-Stationary systolic array with 0..7 cycle input skew and K-slice accumulation.
module systolic_array
    import pkg_params::*;
(
    input  logic                                            clk,
    input  logic                                            rst_n,
    input  logic                                            start,
    input  logic                                            clear_acc,
    input  systolic_mode_e                                  mode,
    input  logic [6:0]                                      k_len,
    input  logic                                            in_valid,
    input  logic [ARRAY_SIZE*DATA_WIDTH-1:0]                a_vec,
    input  logic [ARRAY_SIZE*DATA_WIDTH-1:0]                b_vec,
    output logic                                            in_ready,
    output logic                                            busy,
    output logic                                            done,
    output logic [ARRAY_SIZE*ARRAY_SIZE*ACC_WIDTH-1:0]      c_mat_out
);
    localparam int FLUSH_CYCLES = 2 * (ARRAY_SIZE - 1) + 1;  // 1-cycle input reg + 14 mesh hops

    typedef enum logic [1:0] {
        SA_IDLE  = 2'd0,
        SA_FEED  = 2'd1,
        SA_FLUSH = 2'd2,
        SA_DONE  = 2'd3
    } sa_state_e;

    sa_state_e state;
    systolic_mode_e mode_reg;
    logic [6:0] k_len_reg;
    logic [6:0] feed_cnt;
    logic [4:0] flush_cnt;

    logic a_unsigned;
    logic pe_clear_acc;
    logic pe_en;
    logic start_accepted;

    // Input skew shift registers: lane i is delayed by (i + 1) cycles total before PE[i,0] / PE[0,i]
    logic [DATA_WIDTH-1:0]        a_skew [0:ARRAY_SIZE-1][0:ARRAY_SIZE-1];
    logic signed [DATA_WIDTH-1:0] b_skew [0:ARRAY_SIZE-1][0:ARRAY_SIZE-1];

    // Mesh interconnect wires
    logic [DATA_WIDTH-1:0]        a_mesh [0:ARRAY_SIZE-1][0:ARRAY_SIZE];
    logic signed [DATA_WIDTH-1:0] b_mesh [0:ARRAY_SIZE][0:ARRAY_SIZE-1];
    logic signed [ACC_WIDTH-1:0]  pe_acc [0:ARRAY_SIZE-1][0:ARRAY_SIZE-1];

    always_comb begin
        start_accepted = start && (state == SA_IDLE || state == SA_DONE);
        a_unsigned     = (mode_reg != MODE_QKT);
        pe_clear_acc   = start_accepted && clear_acc;
        pe_en          = (state == SA_FEED) || (state == SA_FLUSH);
        in_ready       = (state == SA_FEED);
        busy           = (state == SA_FEED) || (state == SA_FLUSH);
        done           = (state == SA_DONE);
    end

    // Drive West and North mesh boundaries from skew taps
    genvar r, c;
    generate
        for (r = 0; r < ARRAY_SIZE; r = r + 1) begin : gen_row_in
            assign a_mesh[r][0] = a_skew[r][r];
        end
        for (c = 0; c < ARRAY_SIZE; c = c + 1) begin : gen_col_in
            assign b_mesh[0][c] = b_skew[c][c];
        end
    endgenerate

    // Instantiate 8x8 PE grid and pack output matrix in row-major order
    generate
        for (r = 0; r < ARRAY_SIZE; r = r + 1) begin : gen_pe_row
            for (c = 0; c < ARRAY_SIZE; c = c + 1) begin : gen_pe_col
                pe u_pe (
                    .clk        (clk),
                    .rst_n      (rst_n),
                    .clear_acc  (pe_clear_acc),
                    .en         (pe_en),
                    .a_unsigned (a_unsigned),
                    .a_in       (a_mesh[r][c]),
                    .b_in       (b_mesh[r][c]),
                    .a_out      (a_mesh[r][c+1]),
                    .b_out      (b_mesh[r+1][c]),
                    .acc_out    (pe_acc[r][c])
                );

                assign c_mat_out[((r * ARRAY_SIZE + c) * ACC_WIDTH) +: ACC_WIDTH] = pe_acc[r][c];
            end
        end
    endgenerate

    // Control FSM and input skew pipelines
    integer i, d;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= SA_IDLE;
            mode_reg  <= MODE_QKT;
            k_len_reg <= '0;
            feed_cnt  <= '0;
            flush_cnt <= '0;
            for (i = 0; i < ARRAY_SIZE; i = i + 1) begin
                for (d = 0; d < ARRAY_SIZE; d = d + 1) begin
                    a_skew[i][d] <= '0;
                    b_skew[i][d] <= '0;
                end
            end
        end else begin
            case (state)
                SA_IDLE, SA_DONE: begin
                    if (start) begin
                        mode_reg  <= mode;
                        k_len_reg <= k_len;
                        feed_cnt  <= '0;
                        flush_cnt <= '0;
                        for (i = 0; i < ARRAY_SIZE; i = i + 1) begin
                            for (d = 0; d < ARRAY_SIZE; d = d + 1) begin
                                a_skew[i][d] <= '0;
                                b_skew[i][d] <= '0;
                            end
                        end
                        if (k_len == 7'd0) begin
                            state <= SA_DONE;
                        end else begin
                            state <= SA_FEED;
                        end
                    end else if (state == SA_DONE) begin
                        state <= SA_IDLE;
                    end
                end

                SA_FEED: begin
                    for (i = 0; i < ARRAY_SIZE; i = i + 1) begin
                        if (in_valid) begin
                            a_skew[i][0] <= a_vec[(i * DATA_WIDTH) +: DATA_WIDTH];
                            b_skew[i][0] <= $signed(b_vec[(i * DATA_WIDTH) +: DATA_WIDTH]);
                        end else begin
                            a_skew[i][0] <= '0;
                            b_skew[i][0] <= '0;
                        end
                        for (d = 1; d < ARRAY_SIZE; d = d + 1) begin
                            a_skew[i][d] <= a_skew[i][d-1];
                            b_skew[i][d] <= b_skew[i][d-1];
                        end
                    end

                    if (in_valid) begin
                        if (feed_cnt + 7'd1 >= k_len_reg) begin
                            feed_cnt  <= '0;
                            flush_cnt <= 5'd1;
                            state     <= SA_FLUSH;
                        end else begin
                            feed_cnt <= feed_cnt + 7'd1;
                        end
                    end
                end

                SA_FLUSH: begin
                    for (i = 0; i < ARRAY_SIZE; i = i + 1) begin
                        a_skew[i][0] <= '0;
                        b_skew[i][0] <= '0;
                        for (d = 1; d < ARRAY_SIZE; d = d + 1) begin
                            a_skew[i][d] <= a_skew[i][d-1];
                            b_skew[i][d] <= b_skew[i][d-1];
                        end
                    end

                    if (flush_cnt >= FLUSH_CYCLES[4:0]) begin
                        flush_cnt <= '0;
                        state     <= SA_DONE;
                    end else begin
                        flush_cnt <= flush_cnt + 5'd1;
                    end
                end

                default: begin
                    state <= SA_IDLE;
                end
            endcase
        end
    end
endmodule : systolic_array
