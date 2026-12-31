// Unified 9x9 signed/unsigned MAC unit for QK^T (int8*int8) and byte-sliced PV (uint8*int8).
module mac_unit
    import pkg_params::*;
(
    input  logic [DATA_WIDTH-1:0]         a_in,
    input  logic signed [DATA_WIDTH-1:0]  b_in,
    input  logic                          a_unsigned,
    input  logic signed [ACC_WIDTH-1:0]   acc_in,
    output logic signed [ACC_WIDTH-1:0]   acc_out
);
    logic signed [DATA_WIDTH:0]     a_ext;
    logic signed [DATA_WIDTH:0]     b_ext;
    logic signed [2*DATA_WIDTH+1:0] prod;
    logic signed [ACC_WIDTH-1:0]    prod_ext;

    assign a_ext    = a_unsigned ? $signed({1'b0, a_in}) : $signed({a_in[DATA_WIDTH-1], a_in});
    assign b_ext    = $signed({b_in[DATA_WIDTH-1], b_in});
    assign prod     = a_ext * b_ext;
    assign prod_ext = {{(ACC_WIDTH - (2*DATA_WIDTH + 2)){prod[2*DATA_WIDTH+1]}}, prod};
    assign acc_out  = acc_in + prod_ext;
endmodule : mac_unit
