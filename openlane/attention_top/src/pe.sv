// Output-stationary systolic processing element with registered West-to-East / North-to-South pass-through.
module pe
    import pkg_params::*;
(
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_acc,
    input  logic                         en,
    input  logic                         a_unsigned,
    input  logic [DATA_WIDTH-1:0]        a_in,
    input  logic signed [DATA_WIDTH-1:0] b_in,
    output logic [DATA_WIDTH-1:0]        a_out,
    output logic signed [DATA_WIDTH-1:0] b_out,
    output logic signed [ACC_WIDTH-1:0]  acc_out
);
    logic signed [ACC_WIDTH-1:0] mac_acc_next;

    mac_unit u_mac (
        .a_in       (a_in),
        .b_in       (b_in),
        .a_unsigned (a_unsigned),
        .acc_in     (acc_out),
        .acc_out    (mac_acc_next)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out   <= '0;
            b_out   <= '0;
            acc_out <= '0;
        end else if (clear_acc) begin
            a_out   <= '0;
            b_out   <= '0;
            acc_out <= '0;
        end else if (en) begin
            a_out   <= a_in;
            b_out   <= b_in;
            acc_out <= mac_acc_next;
        end
    end
endmodule : pe
