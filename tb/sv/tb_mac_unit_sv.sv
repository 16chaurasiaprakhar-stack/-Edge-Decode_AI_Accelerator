// Self-checking native SystemVerilog testbench for mac_unit.
module tb_mac_unit_sv;
    import pkg_params::*;

    logic [DATA_WIDTH-1:0]        a_in;
    logic signed [DATA_WIDTH-1:0] b_in;
    logic                         a_unsigned;
    logic signed [ACC_WIDTH-1:0]  acc_in;
    logic signed [ACC_WIDTH-1:0]  acc_out;

    mac_unit dut (
        .a_in       (a_in),
        .b_in       (b_in),
        .a_unsigned (a_unsigned),
        .acc_in     (acc_in),
        .acc_out    (acc_out)
    );

    int checks;
    int mismatches;

    task automatic check_mac(
        input logic [DATA_WIDTH-1:0]        a_val,
        input logic signed [DATA_WIDTH-1:0] b_val,
        input logic                         uns_val,
        input logic signed [ACC_WIDTH-1:0]  acc_val
    );
        logic signed [63:0] a_sw;
        logic signed [63:0] b_sw;
        logic signed [31:0] exp_out;
        begin
            a_in       = a_val;
            b_in       = b_val;
            a_unsigned = uns_val;
            acc_in     = acc_val;
            #1;

            a_sw    = uns_val ? $signed({56'd0, a_val}) : $signed({{56{a_val[7]}}, a_val});
            b_sw    = $signed({{56{b_val[7]}}, b_val});
            exp_out = $signed(acc_val) + 32'(a_sw * b_sw);

            checks = checks + 1;
            if (^acc_out === 1'bx || acc_out !== exp_out) begin
                $display("FAIL mac_unit a=0x%02x b=%0d uns=%0d acc_in=%0d: got=%0d exp=%0d",
                         a_val, b_val, uns_val, acc_val, acc_out, exp_out);
                mismatches = mismatches + 1;
            end
        end
    endtask

    int seed;
    int idx;
    logic [7:0]  rand_a;
    logic signed [7:0] rand_b;
    logic signed [31:0] rand_acc;

    initial begin
        checks     = 0;
        mismatches = 0;
        seed       = 32'h1357_2468;

        // Signed int8*int8 extremes
        check_mac(8'h80, -8'sd128, 1'b0, 32'sd0);
        check_mac(8'h80, -8'sd128, 1'b0, 32'sh7FFF_BFFF);
        check_mac(8'h7F, -8'sd128, 1'b0, -32'sd100000);
        check_mac(8'h7F,  8'sd127, 1'b0, 32'sd0);
        check_mac(8'h00, -8'sd128, 1'b0, -32'sh7FFF_FFFF);

        // Unsigned uint8*int8 extremes (2-pass PV slices)
        check_mac(8'hFF, -8'sd128, 1'b1, 32'sd0);
        check_mac(8'h80, -8'sd128, 1'b1, 32'sd0);
        check_mac(8'hFF,  8'sd127, 1'b1, 32'sd123456);
        check_mac(8'h00,  8'sd127, 1'b1, -32'sd524288);

        // Randomized coverage across signed and unsigned modes
        for (idx = 0; idx < 200; idx = idx + 1) begin
            rand_a   = $urandom(seed) & 8'hFF;
            rand_b   = $signed($urandom(seed) & 8'hFF);
            rand_acc = $signed($urandom(seed)) >>> 4;
            check_mac(rand_a, rand_b, idx[0], rand_acc);
        end

        if (mismatches == 0) begin
            $display("PASS tb_mac_unit_sv: %0d/%0d checks matched (0 mismatches, 0 X/Z)", checks, checks);
        end else begin
            $display("FAIL tb_mac_unit_sv: %0d mismatches out of %0d", mismatches, checks);
            $finish(1);
        end
        $finish;
    end
endmodule : tb_mac_unit_sv
