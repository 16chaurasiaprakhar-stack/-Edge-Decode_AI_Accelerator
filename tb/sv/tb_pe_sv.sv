// Self-checking native SystemVerilog testbench for pe.
module tb_pe_sv;
    import pkg_params::*;

    logic                         clk;
    logic                         rst_n;
    logic                         clear_acc;
    logic                         en;
    logic                         a_unsigned;
    logic [DATA_WIDTH-1:0]        a_in;
    logic signed [DATA_WIDTH-1:0] b_in;
    logic [DATA_WIDTH-1:0]        a_out;
    logic signed [DATA_WIDTH-1:0] b_out;
    logic signed [ACC_WIDTH-1:0]  acc_out;

    pe dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .clear_acc  (clear_acc),
        .en         (en),
        .a_unsigned (a_unsigned),
        .a_in       (a_in),
        .b_in       (b_in),
        .a_out      (a_out),
        .b_out      (b_out),
        .acc_out    (acc_out)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    int checks;
    int mismatches;

    task automatic check_outputs(
        input logic [DATA_WIDTH-1:0]        exp_a,
        input logic signed [DATA_WIDTH-1:0] exp_b,
        input logic signed [ACC_WIDTH-1:0]  exp_acc,
        input string                        tag
    );
        begin
            checks = checks + 1;
            if (^a_out === 1'bx || ^b_out === 1'bx || ^acc_out === 1'bx ||
                a_out !== exp_a || b_out !== exp_b || acc_out !== exp_acc) begin
                $display("FAIL pe [%s]: got=(a=0x%02x b=%0d acc=%0d) exp=(a=0x%02x b=%0d acc=%0d)",
                         tag, a_out, b_out, acc_out, exp_a, exp_b, exp_acc);
                mismatches = mismatches + 1;
            end
        end
    endtask

    logic signed [31:0] sw_acc;
    logic [7:0]  tv_a [0:7];
    logic signed [7:0] tv_b [0:7];
    int step;

    initial begin
        checks     = 0;
        mismatches = 0;
        rst_n      = 1'b0;
        clear_acc  = 1'b0;
        en         = 1'b0;
        a_unsigned = 1'b0;
        a_in       = 8'h00;
        b_in       = 8'sd0;

        #1;
        check_outputs(8'h00, 8'sd0, 32'sd0, "async_reset");

        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // Signed accumulation stream with 1-cycle pass-through check
        tv_a[0] = 8'h80; tv_b[0] = -8'sd128;  // +16384
        tv_a[1] = 8'h7F; tv_b[1] = -8'sd128;  // -16256
        tv_a[2] = 8'h05; tv_b[2] =  8'sd11;   // +55
        tv_a[3] = 8'hF6; tv_b[3] =  8'sd10;   // -100

        sw_acc     = 32'sd0;
        a_unsigned = 1'b0;
        for (step = 0; step < 4; step = step + 1) begin
            @(negedge clk);
            en   = 1'b1;
            a_in = tv_a[step];
            b_in = tv_b[step];
            @(posedge clk);
            #1;
            sw_acc = sw_acc + $signed({{24{tv_a[step][7]}}, tv_a[step]}) * $signed(tv_b[step]);
            check_outputs(tv_a[step], tv_b[step], sw_acc, "signed_accum");
        end

        // Hold check when en == 0 while inputs change
        @(negedge clk);
        en   = 1'b0;
        a_in = 8'h55;
        b_in = -8'sd42;
        repeat (3) begin
            @(posedge clk);
            #1;
            check_outputs(tv_a[3], tv_b[3], sw_acc, "hold_en0");
        end

        // clear_acc clears accumulator and pass-through outputs
        @(negedge clk);
        clear_acc = 1'b1;
        en        = 1'b1;
        @(posedge clk);
        #1;
        check_outputs(8'h00, 8'sd0, 32'sd0, "sync_clear");

        // Unsigned mode accumulation (a_unsigned == 1)
        @(negedge clk);
        clear_acc  = 1'b0;
        a_unsigned = 1'b1;
        a_in       = 8'hFF;
        b_in       = -8'sd128;
        @(posedge clk);
        #1;
        check_outputs(8'hFF, -8'sd128, -32'sd32640, "unsigned_step0");

        @(negedge clk);
        a_in = 8'h80;
        b_in = -8'sd128;
        @(posedge clk);
        #1;
        check_outputs(8'h80, -8'sd128, -32'sd49024, "unsigned_step1");

        // Async reset mid-operation
        #2;
        rst_n = 1'b0;
        #1;
        check_outputs(8'h00, 8'sd0, 32'sd0, "mid_op_reset");

        if (mismatches == 0) begin
            $display("PASS tb_pe_sv: %0d/%0d checks matched (0 mismatches, 0 X/Z)", checks, checks);
        end else begin
            $display("FAIL tb_pe_sv: %0d mismatches out of %0d", mismatches, checks);
            $finish(1);
        end
        $finish;
    end
endmodule : tb_pe_sv
