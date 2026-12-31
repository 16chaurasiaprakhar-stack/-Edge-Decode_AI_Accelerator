// Parameterized 1-cycle synchronous simple dual-port (1R1W) SRAM bank.
// Port A handles synchronous writes; Port B registers rd_data and rd_valid
// with strict 1-cycle read latency (no combinational read-through).
module sram_buffer #(
    parameter int DATA_WIDTH = 8,
    parameter int DEPTH      = 256,
    parameter int ADDR_WIDTH = (DEPTH > 1) ? $clog2(DEPTH) : 1,
    parameter bit INIT_ZERO  = 1'b1
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Port A: synchronous write
    input  logic                    wr_en,
    input  logic [ADDR_WIDTH-1:0]   wr_addr,
    input  logic [DATA_WIDTH-1:0]   wr_data,

    // Port B: synchronous 1-cycle read
    input  logic                    rd_en,
    input  logic [ADDR_WIDTH-1:0]   rd_addr,
    output logic [DATA_WIDTH-1:0]   rd_data,
    output logic                    rd_valid
);

    logic [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    // NOTE: mem is intentionally not reset. This initial zero-fill applies only
    // to RTL simulation and FPGA BRAM bitstreams; an ASIC flow (e.g. Sky130)
    // must not rely on initial blocks, and attention_top explicitly zeroes
    // BANK_ML and BANK_OACC in hardware during ST_LOAD_Q_BLOCK (lq_init_active).
    integer init_idx;
    initial begin
        if (INIT_ZERO) begin
            for (init_idx = 0; init_idx < DEPTH; init_idx = init_idx + 1) begin
                mem[init_idx] = '0;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (wr_en) begin
            mem[wr_addr] <= wr_data;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_data  <= '0;
            rd_valid <= 1'b0;
        end else if (rd_en) begin
            rd_data  <= mem[rd_addr];
            rd_valid <= 1'b1;
        end else begin
            rd_valid <= 1'b0;
        end
    end

endmodule : sram_buffer
