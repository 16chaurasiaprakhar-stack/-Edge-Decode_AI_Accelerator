module mac_unit (
	a_in,
	b_in,
	a_unsigned,
	acc_in,
	acc_out
);
	localparam signed [31:0] pkg_params_DATA_WIDTH = 8;
	input wire [7:0] a_in;
	input wire signed [7:0] b_in;
	input wire a_unsigned;
	localparam signed [31:0] pkg_params_ACC_WIDTH = 32;
	input wire signed [31:0] acc_in;
	output wire signed [31:0] acc_out;
	wire signed [pkg_params_DATA_WIDTH:0] a_ext;
	wire signed [pkg_params_DATA_WIDTH:0] b_ext;
	wire signed [17:0] prod;
	wire signed [31:0] prod_ext;
	assign a_ext = (a_unsigned ? $signed({1'b0, a_in}) : $signed({a_in[7], a_in}));
	assign b_ext = $signed({b_in[7], b_in});
	assign prod = a_ext * b_ext;
	assign prod_ext = {{14 {prod[17]}}, prod};
	assign acc_out = acc_in + prod_ext;
endmodule
module pe (
	clk,
	rst_n,
	clear_acc,
	en,
	a_unsigned,
	a_in,
	b_in,
	a_out,
	b_out,
	acc_out
);
	input wire clk;
	input wire rst_n;
	input wire clear_acc;
	input wire en;
	input wire a_unsigned;
	localparam signed [31:0] pkg_params_DATA_WIDTH = 8;
	input wire [7:0] a_in;
	input wire signed [7:0] b_in;
	output reg [7:0] a_out;
	output reg signed [7:0] b_out;
	localparam signed [31:0] pkg_params_ACC_WIDTH = 32;
	output reg signed [31:0] acc_out;
	wire signed [31:0] mac_acc_next;
	mac_unit u_mac(
		.a_in(a_in),
		.b_in(b_in),
		.a_unsigned(a_unsigned),
		.acc_in(acc_out),
		.acc_out(mac_acc_next)
	);
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			a_out <= 1'sb0;
			b_out <= 1'sb0;
			acc_out <= 1'sb0;
		end
		else if (clear_acc) begin
			a_out <= 1'sb0;
			b_out <= 1'sb0;
			acc_out <= 1'sb0;
		end
		else if (en) begin
			a_out <= a_in;
			b_out <= b_in;
			acc_out <= mac_acc_next;
		end
endmodule
module systolic_array (
	clk,
	rst_n,
	start,
	clear_acc,
	mode,
	k_len,
	in_valid,
	a_vec,
	b_vec,
	in_ready,
	busy,
	done,
	c_mat_out
);
	reg _sv2v_0;
	input wire clk;
	input wire rst_n;
	input wire start;
	input wire clear_acc;
	input wire [1:0] mode;
	input wire [6:0] k_len;
	input wire in_valid;
	localparam signed [31:0] pkg_params_ARRAY_SIZE = 8;
	localparam signed [31:0] pkg_params_DATA_WIDTH = 8;
	input wire [(pkg_params_ARRAY_SIZE * pkg_params_DATA_WIDTH) - 1:0] a_vec;
	input wire [(pkg_params_ARRAY_SIZE * pkg_params_DATA_WIDTH) - 1:0] b_vec;
	output reg in_ready;
	output reg busy;
	output reg done;
	localparam signed [31:0] pkg_params_ACC_WIDTH = 32;
	output wire [((pkg_params_ARRAY_SIZE * pkg_params_ARRAY_SIZE) * pkg_params_ACC_WIDTH) - 1:0] c_mat_out;
	localparam signed [31:0] FLUSH_CYCLES = 15;
	reg [1:0] state;
	reg [1:0] mode_reg;
	reg [6:0] k_len_reg;
	reg [6:0] feed_cnt;
	reg [4:0] flush_cnt;
	reg a_unsigned;
	reg pe_clear_acc;
	reg pe_en;
	reg start_accepted;
	reg [7:0] a_skew [0:7][0:7];
	reg signed [7:0] b_skew [0:7][0:7];
	wire [7:0] a_mesh [0:7][0:pkg_params_ARRAY_SIZE];
	wire signed [7:0] b_mesh [0:pkg_params_ARRAY_SIZE][0:7];
	wire signed [31:0] pe_acc [0:7][0:7];
	always @(*) begin
		if (_sv2v_0)
			;
		start_accepted = start && ((state == 2'd0) || (state == 2'd3));
		a_unsigned = mode_reg != 2'd0;
		pe_clear_acc = start_accepted && clear_acc;
		pe_en = (state == 2'd1) || (state == 2'd2);
		in_ready = state == 2'd1;
		busy = (state == 2'd1) || (state == 2'd2);
		done = state == 2'd3;
	end
	genvar _gv_r_1;
	genvar _gv_c_1;
	generate
		for (_gv_r_1 = 0; _gv_r_1 < pkg_params_ARRAY_SIZE; _gv_r_1 = _gv_r_1 + 1) begin : gen_row_in
			localparam r = _gv_r_1;
			assign a_mesh[r][0] = a_skew[r][r];
		end
		for (_gv_c_1 = 0; _gv_c_1 < pkg_params_ARRAY_SIZE; _gv_c_1 = _gv_c_1 + 1) begin : gen_col_in
			localparam c = _gv_c_1;
			assign b_mesh[0][c] = b_skew[c][c];
		end
		for (_gv_r_1 = 0; _gv_r_1 < pkg_params_ARRAY_SIZE; _gv_r_1 = _gv_r_1 + 1) begin : gen_pe_row
			localparam r = _gv_r_1;
			for (_gv_c_1 = 0; _gv_c_1 < pkg_params_ARRAY_SIZE; _gv_c_1 = _gv_c_1 + 1) begin : gen_pe_col
				localparam c = _gv_c_1;
				pe u_pe(
					.clk(clk),
					.rst_n(rst_n),
					.clear_acc(pe_clear_acc),
					.en(pe_en),
					.a_unsigned(a_unsigned),
					.a_in(a_mesh[r][c]),
					.b_in(b_mesh[r][c]),
					.a_out(a_mesh[r][c + 1]),
					.b_out(b_mesh[r + 1][c]),
					.acc_out(pe_acc[r][c])
				);
				assign c_mat_out[((r * pkg_params_ARRAY_SIZE) + c) * pkg_params_ACC_WIDTH+:pkg_params_ACC_WIDTH] = pe_acc[r][c];
			end
		end
	endgenerate
	integer i;
	integer d;
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			state <= 2'd0;
			mode_reg <= 2'd0;
			k_len_reg <= 1'sb0;
			feed_cnt <= 1'sb0;
			flush_cnt <= 1'sb0;
			for (i = 0; i < pkg_params_ARRAY_SIZE; i = i + 1)
				for (d = 0; d < pkg_params_ARRAY_SIZE; d = d + 1)
					begin
						a_skew[i][d] <= 1'sb0;
						b_skew[i][d] <= 1'sb0;
					end
		end
		else
			case (state)
				2'd0, 2'd3:
					if (start) begin
						mode_reg <= mode;
						k_len_reg <= k_len;
						feed_cnt <= 1'sb0;
						flush_cnt <= 1'sb0;
						for (i = 0; i < pkg_params_ARRAY_SIZE; i = i + 1)
							for (d = 0; d < pkg_params_ARRAY_SIZE; d = d + 1)
								begin
									a_skew[i][d] <= 1'sb0;
									b_skew[i][d] <= 1'sb0;
								end
						if (k_len == 7'd0)
							state <= 2'd3;
						else
							state <= 2'd1;
					end
					else if (state == 2'd3)
						state <= 2'd0;
				2'd1: begin
					for (i = 0; i < pkg_params_ARRAY_SIZE; i = i + 1)
						begin
							if (in_valid) begin
								a_skew[i][0] <= a_vec[i * pkg_params_DATA_WIDTH+:pkg_params_DATA_WIDTH];
								b_skew[i][0] <= $signed(b_vec[i * pkg_params_DATA_WIDTH+:pkg_params_DATA_WIDTH]);
							end
							else begin
								a_skew[i][0] <= 1'sb0;
								b_skew[i][0] <= 1'sb0;
							end
							for (d = 1; d < pkg_params_ARRAY_SIZE; d = d + 1)
								begin
									a_skew[i][d] <= a_skew[i][d - 1];
									b_skew[i][d] <= b_skew[i][d - 1];
								end
						end
					if (in_valid) begin
						if ((feed_cnt + 7'd1) >= k_len_reg) begin
							feed_cnt <= 1'sb0;
							flush_cnt <= 5'd1;
							state <= 2'd2;
						end
						else
							feed_cnt <= feed_cnt + 7'd1;
					end
				end
				2'd2: begin
					for (i = 0; i < pkg_params_ARRAY_SIZE; i = i + 1)
						begin
							a_skew[i][0] <= 1'sb0;
							b_skew[i][0] <= 1'sb0;
							for (d = 1; d < pkg_params_ARRAY_SIZE; d = d + 1)
								begin
									a_skew[i][d] <= a_skew[i][d - 1];
									b_skew[i][d] <= b_skew[i][d - 1];
								end
						end
					if (flush_cnt >= FLUSH_CYCLES[4:0]) begin
						flush_cnt <= 1'sb0;
						state <= 2'd3;
					end
					else
						flush_cnt <= flush_cnt + 5'd1;
				end
				default: state <= 2'd0;
			endcase
	initial _sv2v_0 = 0;
endmodule
module sram_buffer (
	clk,
	rst_n,
	wr_en,
	wr_addr,
	wr_data,
	rd_en,
	rd_addr,
	rd_data,
	rd_valid
);
	parameter signed [31:0] DATA_WIDTH = 8;
	parameter signed [31:0] DEPTH = 256;
	parameter signed [31:0] ADDR_WIDTH = (DEPTH > 1 ? $clog2(DEPTH) : 1);
	parameter [0:0] INIT_ZERO = 1'b1;
	input wire clk;
	input wire rst_n;
	input wire wr_en;
	input wire [ADDR_WIDTH - 1:0] wr_addr;
	input wire [DATA_WIDTH - 1:0] wr_data;
	input wire rd_en;
	input wire [ADDR_WIDTH - 1:0] rd_addr;
	output reg [DATA_WIDTH - 1:0] rd_data;
	output reg rd_valid;
	reg [DATA_WIDTH - 1:0] mem [0:DEPTH - 1];
	integer init_idx;
	initial if (INIT_ZERO)
		for (init_idx = 0; init_idx < DEPTH; init_idx = init_idx + 1)
			mem[init_idx] = 1'sb0;
	always @(posedge clk)
		if (wr_en)
			mem[wr_addr] <= wr_data;
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			rd_data <= 1'sb0;
			rd_valid <= 1'b0;
		end
		else if (rd_en) begin
			rd_data <= mem[rd_addr];
			rd_valid <= 1'b1;
		end
		else
			rd_valid <= 1'b0;
endmodule
module requant (
	clk,
	rst_n,
	valid_in,
	val_in,
	m0,
	shift,
	zero_point,
	clip_en,
	valid_out,
	out_int32,
	out_int8
);
	reg _sv2v_0;
	parameter signed [31:0] LANES = 1;
	input wire clk;
	input wire rst_n;
	input wire valid_in;
	localparam signed [31:0] pkg_params_ACC_WIDTH = 32;
	input wire [(LANES * pkg_params_ACC_WIDTH) - 1:0] val_in;
	localparam signed [31:0] pkg_params_DYADIC_M0_BITS = 31;
	input wire [30:0] m0;
	localparam signed [31:0] pkg_params_DYADIC_SHIFT_BITS = 6;
	input wire [5:0] shift;
	localparam signed [31:0] pkg_params_DATA_WIDTH = 8;
	input wire signed [7:0] zero_point;
	input wire clip_en;
	output reg valid_out;
	output reg [(LANES * pkg_params_ACC_WIDTH) - 1:0] out_int32;
	output reg [(LANES * pkg_params_DATA_WIDTH) - 1:0] out_int8;
	localparam signed [7:0] pkg_params_INT8_MIN_Q = -8'sd128;
	localparam signed [63:0] MIN_I8_64 = {{56 {pkg_params_INT8_MIN_Q[7]}}, pkg_params_INT8_MIN_Q};
	localparam signed [7:0] pkg_params_INT8_MAX_Q = 8'sd127;
	localparam signed [63:0] MAX_I8_64 = {{56 {pkg_params_INT8_MAX_Q[7]}}, pkg_params_INT8_MAX_Q};
	function automatic signed [63:0] round_shift_64;
		input reg signed [63:0] x;
		input reg [5:0] sh;
		reg signed [63:0] half;
		if (sh == {6 {1'sb0}})
			round_shift_64 = x;
		else begin
			half = 64'sd1 <<< (sh - 6'd1);
			round_shift_64 = $signed(x + half) >>> sh;
		end
	endfunction
	reg valid_s1;
	reg [5:0] shift_s1;
	reg signed [7:0] zp_s1;
	reg clip_en_s1;
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			valid_s1 <= 1'b0;
			shift_s1 <= 1'sb0;
			zp_s1 <= 1'sb0;
			clip_en_s1 <= 1'b0;
		end
		else begin
			valid_s1 <= valid_in;
			if (valid_in) begin
				shift_s1 <= shift;
				zp_s1 <= zero_point;
				clip_en_s1 <= clip_en;
			end
		end
	wire [(LANES * pkg_params_ACC_WIDTH) - 1:0] next_out_int32;
	wire [(LANES * pkg_params_DATA_WIDTH) - 1:0] next_out_int8;
	genvar _gv_i_1;
	generate
		for (_gv_i_1 = 0; _gv_i_1 < LANES; _gv_i_1 = _gv_i_1 + 1) begin : gen_lane
			localparam i = _gv_i_1;
			wire signed [31:0] lane_val;
			wire signed [63:0] val_64;
			wire signed [63:0] m0_64;
			wire signed [63:0] prod_64;
			reg signed [63:0] prod_64_r;
			wire signed [63:0] zp_64;
			reg signed [63:0] shifted_64;
			reg signed [63:0] biased_64;
			wire signed [7:0] biased_8;
			reg signed [7:0] clipped_8;
			assign lane_val = $signed(val_in[i * pkg_params_ACC_WIDTH+:pkg_params_ACC_WIDTH]);
			assign val_64 = {{32 {lane_val[31]}}, lane_val};
			assign m0_64 = $signed({{33 {1'b0}}, m0});
			assign prod_64 = val_64 * m0_64;
			always @(posedge clk or negedge rst_n)
				if (!rst_n)
					prod_64_r <= 64'sd0;
				else if (valid_in)
					prod_64_r <= prod_64;
			assign zp_64 = {{56 {zp_s1[7]}}, zp_s1};
			assign biased_8 = biased_64[7:0];
			always @(*) begin
				if (_sv2v_0)
					;
				shifted_64 = round_shift_64(prod_64_r, shift_s1);
				biased_64 = shifted_64 + zp_64;
				if (clip_en_s1) begin
					if (biased_64 < MIN_I8_64)
						clipped_8 = pkg_params_INT8_MIN_Q;
					else if (biased_64 > MAX_I8_64)
						clipped_8 = pkg_params_INT8_MAX_Q;
					else
						clipped_8 = biased_8;
				end
				else
					clipped_8 = biased_8;
			end
			assign next_out_int32[i * pkg_params_ACC_WIDTH+:pkg_params_ACC_WIDTH] = biased_64[31:0];
			assign next_out_int8[i * pkg_params_DATA_WIDTH+:pkg_params_DATA_WIDTH] = clipped_8;
		end
	endgenerate
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			valid_out <= 1'b0;
			out_int32 <= 1'sb0;
			out_int8 <= 1'sb0;
		end
		else begin
			valid_out <= valid_s1;
			if (valid_s1) begin
				out_int32 <= next_out_int32;
				out_int8 <= next_out_int8;
			end
		end
	initial _sv2v_0 = 0;
endmodule
module softmax_unit (
	clk,
	rst_n,
	sm_start,
	sm_valid_mask,
	s_fp_flat,
	m_old,
	l_old,
	sm_done,
	m_new,
	alpha_fp,
	p_fp_flat,
	l_new,
	resc_start,
	resc_alpha_fp,
	o_acc_in_flat,
	resc_done,
	o_acc_resc_flat,
	accum_start,
	accum_o_in_flat,
	accum_pv_in_flat,
	accum_done,
	o_acc_accum_flat,
	div_start,
	div_o_acc,
	div_l_acc,
	div_busy,
	div_done,
	div_o_fp
);
	localparam signed [31:0] pkg_params_ARRAY_SIZE = 8;
	parameter signed [31:0] O_LANES = pkg_params_ARRAY_SIZE;
	parameter EXP_LUT_HEX = "model/vectors/exp_lut.hex";
	input wire clk;
	input wire rst_n;
	input wire sm_start;
	localparam signed [31:0] pkg_params_TILE_BC = 8;
	input wire [7:0] sm_valid_mask;
	localparam signed [31:0] pkg_params_ACC_WIDTH = 32;
	input wire [(pkg_params_TILE_BC * pkg_params_ACC_WIDTH) - 1:0] s_fp_flat;
	input wire signed [31:0] m_old;
	input wire signed [31:0] l_old;
	output reg sm_done;
	output reg signed [31:0] m_new;
	localparam signed [31:0] pkg_params_EXP_OUT_BITS = 16;
	output reg [15:0] alpha_fp;
	output wire [(pkg_params_TILE_BC * pkg_params_EXP_OUT_BITS) - 1:0] p_fp_flat;
	output reg signed [31:0] l_new;
	input wire resc_start;
	input wire [15:0] resc_alpha_fp;
	localparam signed [31:0] pkg_params_O_ACC_WIDTH = 40;
	input wire [(O_LANES * pkg_params_O_ACC_WIDTH) - 1:0] o_acc_in_flat;
	output reg resc_done;
	output reg [(O_LANES * pkg_params_O_ACC_WIDTH) - 1:0] o_acc_resc_flat;
	input wire accum_start;
	input wire [(O_LANES * pkg_params_O_ACC_WIDTH) - 1:0] accum_o_in_flat;
	input wire [(O_LANES * pkg_params_O_ACC_WIDTH) - 1:0] accum_pv_in_flat;
	output reg accum_done;
	output reg [(O_LANES * pkg_params_O_ACC_WIDTH) - 1:0] o_acc_accum_flat;
	input wire div_start;
	input wire signed [39:0] div_o_acc;
	input wire signed [31:0] div_l_acc;
	output reg div_busy;
	output reg div_done;
	output reg signed [31:0] div_o_fp;
	localparam signed [31:0] pkg_params_EXP_LUT_ADDR_W = 8;
	function automatic [15:0] exp_lut_lookup;
		input reg [7:0] idx;
		case (idx)
			8'd0: exp_lut_lookup = 16'h8000;
			8'd1: exp_lut_lookup = 16'h7c10;
			8'd2: exp_lut_lookup = 16'h783f;
			8'd3: exp_lut_lookup = 16'h748c;
			8'd4: exp_lut_lookup = 16'h70f6;
			8'd5: exp_lut_lookup = 16'h6d7c;
			8'd6: exp_lut_lookup = 16'h6a1e;
			8'd7: exp_lut_lookup = 16'h66da;
			8'd8: exp_lut_lookup = 16'h63b0;
			8'd9: exp_lut_lookup = 16'h609f;
			8'd10: exp_lut_lookup = 16'h5da6;
			8'd11: exp_lut_lookup = 16'h5ac4;
			8'd12: exp_lut_lookup = 16'h57f9;
			8'd13: exp_lut_lookup = 16'h5544;
			8'd14: exp_lut_lookup = 16'h52a5;
			8'd15: exp_lut_lookup = 16'h501a;
			8'd16: exp_lut_lookup = 16'h4da3;
			8'd17: exp_lut_lookup = 16'h4b3f;
			8'd18: exp_lut_lookup = 16'h48ef;
			8'd19: exp_lut_lookup = 16'h46b0;
			8'd20: exp_lut_lookup = 16'h4483;
			8'd21: exp_lut_lookup = 16'h4268;
			8'd22: exp_lut_lookup = 16'h405d;
			8'd23: exp_lut_lookup = 16'h3e62;
			8'd24: exp_lut_lookup = 16'h3c77;
			8'd25: exp_lut_lookup = 16'h3a9a;
			8'd26: exp_lut_lookup = 16'h38cd;
			8'd27: exp_lut_lookup = 16'h370d;
			8'd28: exp_lut_lookup = 16'h355c;
			8'd29: exp_lut_lookup = 16'h33b7;
			8'd30: exp_lut_lookup = 16'h3220;
			8'd31: exp_lut_lookup = 16'h3095;
			8'd32: exp_lut_lookup = 16'h2f17;
			8'd33: exp_lut_lookup = 16'h2da4;
			8'd34: exp_lut_lookup = 16'h2c3c;
			8'd35: exp_lut_lookup = 16'h2ae0;
			8'd36: exp_lut_lookup = 16'h298e;
			8'd37: exp_lut_lookup = 16'h2847;
			8'd38: exp_lut_lookup = 16'h270a;
			8'd39: exp_lut_lookup = 16'h25d6;
			8'd40: exp_lut_lookup = 16'h24ac;
			8'd41: exp_lut_lookup = 16'h238b;
			8'd42: exp_lut_lookup = 16'h2273;
			8'd43: exp_lut_lookup = 16'h2164;
			8'd44: exp_lut_lookup = 16'h205d;
			8'd45: exp_lut_lookup = 16'h1f5e;
			8'd46: exp_lut_lookup = 16'h1e67;
			8'd47: exp_lut_lookup = 16'h1d78;
			8'd48: exp_lut_lookup = 16'h1c90;
			8'd49: exp_lut_lookup = 16'h1baf;
			8'd50: exp_lut_lookup = 16'h1ad5;
			8'd51: exp_lut_lookup = 16'h1a01;
			8'd52: exp_lut_lookup = 16'h1934;
			8'd53: exp_lut_lookup = 16'h186e;
			8'd54: exp_lut_lookup = 16'h17ad;
			8'd55: exp_lut_lookup = 16'h16f3;
			8'd56: exp_lut_lookup = 16'h163e;
			8'd57: exp_lut_lookup = 16'h158f;
			8'd58: exp_lut_lookup = 16'h14e5;
			8'd59: exp_lut_lookup = 16'h1441;
			8'd60: exp_lut_lookup = 16'h13a1;
			8'd61: exp_lut_lookup = 16'h1307;
			8'd62: exp_lut_lookup = 16'h1271;
			8'd63: exp_lut_lookup = 16'h11df;
			8'd64: exp_lut_lookup = 16'h1153;
			8'd65: exp_lut_lookup = 16'h10ca;
			8'd66: exp_lut_lookup = 16'h1046;
			8'd67: exp_lut_lookup = 16'h0fc6;
			8'd68: exp_lut_lookup = 16'h0f4a;
			8'd69: exp_lut_lookup = 16'h0ed1;
			8'd70: exp_lut_lookup = 16'h0e5c;
			8'd71: exp_lut_lookup = 16'h0deb;
			8'd72: exp_lut_lookup = 16'h0d7e;
			8'd73: exp_lut_lookup = 16'h0d13;
			8'd74: exp_lut_lookup = 16'h0cac;
			8'd75: exp_lut_lookup = 16'h0c49;
			8'd76: exp_lut_lookup = 16'h0be8;
			8'd77: exp_lut_lookup = 16'h0b8a;
			8'd78: exp_lut_lookup = 16'h0b2f;
			8'd79: exp_lut_lookup = 16'h0ad7;
			8'd80: exp_lut_lookup = 16'h0a82;
			8'd81: exp_lut_lookup = 16'h0a2f;
			8'd82: exp_lut_lookup = 16'h09df;
			8'd83: exp_lut_lookup = 16'h0991;
			8'd84: exp_lut_lookup = 16'h0946;
			8'd85: exp_lut_lookup = 16'h08fd;
			8'd86: exp_lut_lookup = 16'h08b6;
			8'd87: exp_lut_lookup = 16'h0871;
			8'd88: exp_lut_lookup = 16'h082f;
			8'd89: exp_lut_lookup = 16'h07ee;
			8'd90: exp_lut_lookup = 16'h07b0;
			8'd91: exp_lut_lookup = 16'h0773;
			8'd92: exp_lut_lookup = 16'h0739;
			8'd93: exp_lut_lookup = 16'h0700;
			8'd94: exp_lut_lookup = 16'h06c9;
			8'd95: exp_lut_lookup = 16'h0693;
			8'd96: exp_lut_lookup = 16'h065f;
			8'd97: exp_lut_lookup = 16'h062d;
			8'd98: exp_lut_lookup = 16'h05fd;
			8'd99: exp_lut_lookup = 16'h05cd;
			8'd100: exp_lut_lookup = 16'h05a0;
			8'd101: exp_lut_lookup = 16'h0573;
			8'd102: exp_lut_lookup = 16'h0548;
			8'd103: exp_lut_lookup = 16'h051f;
			8'd104: exp_lut_lookup = 16'h04f7;
			8'd105: exp_lut_lookup = 16'h04cf;
			8'd106: exp_lut_lookup = 16'h04aa;
			8'd107: exp_lut_lookup = 16'h0485;
			8'd108: exp_lut_lookup = 16'h0461;
			8'd109: exp_lut_lookup = 16'h043f;
			8'd110: exp_lut_lookup = 16'h041d;
			8'd111: exp_lut_lookup = 16'h03fd;
			8'd112: exp_lut_lookup = 16'h03de;
			8'd113: exp_lut_lookup = 16'h03bf;
			8'd114: exp_lut_lookup = 16'h03a2;
			8'd115: exp_lut_lookup = 16'h0385;
			8'd116: exp_lut_lookup = 16'h0369;
			8'd117: exp_lut_lookup = 16'h034e;
			8'd118: exp_lut_lookup = 16'h0334;
			8'd119: exp_lut_lookup = 16'h031b;
			8'd120: exp_lut_lookup = 16'h0303;
			8'd121: exp_lut_lookup = 16'h02eb;
			8'd122: exp_lut_lookup = 16'h02d4;
			8'd123: exp_lut_lookup = 16'h02be;
			8'd124: exp_lut_lookup = 16'h02a8;
			8'd125: exp_lut_lookup = 16'h0293;
			8'd126: exp_lut_lookup = 16'h027f;
			8'd127: exp_lut_lookup = 16'h026b;
			8'd128: exp_lut_lookup = 16'h0258;
			8'd129: exp_lut_lookup = 16'h0246;
			8'd130: exp_lut_lookup = 16'h0234;
			8'd131: exp_lut_lookup = 16'h0222;
			8'd132: exp_lut_lookup = 16'h0212;
			8'd133: exp_lut_lookup = 16'h0201;
			8'd134: exp_lut_lookup = 16'h01f2;
			8'd135: exp_lut_lookup = 16'h01e2;
			8'd136: exp_lut_lookup = 16'h01d3;
			8'd137: exp_lut_lookup = 16'h01c5;
			8'd138: exp_lut_lookup = 16'h01b7;
			8'd139: exp_lut_lookup = 16'h01aa;
			8'd140: exp_lut_lookup = 16'h019c;
			8'd141: exp_lut_lookup = 16'h0190;
			8'd142: exp_lut_lookup = 16'h0183;
			8'd143: exp_lut_lookup = 16'h0178;
			8'd144: exp_lut_lookup = 16'h016c;
			8'd145: exp_lut_lookup = 16'h0161;
			8'd146: exp_lut_lookup = 16'h0156;
			8'd147: exp_lut_lookup = 16'h014b;
			8'd148: exp_lut_lookup = 16'h0141;
			8'd149: exp_lut_lookup = 16'h0137;
			8'd150: exp_lut_lookup = 16'h012e;
			8'd151: exp_lut_lookup = 16'h0124;
			8'd152: exp_lut_lookup = 16'h011b;
			8'd153: exp_lut_lookup = 16'h0113;
			8'd154: exp_lut_lookup = 16'h010a;
			8'd155: exp_lut_lookup = 16'h0102;
			8'd156: exp_lut_lookup = 16'h00fa;
			8'd157: exp_lut_lookup = 16'h00f2;
			8'd158: exp_lut_lookup = 16'h00eb;
			8'd159: exp_lut_lookup = 16'h00e4;
			8'd160: exp_lut_lookup = 16'h00dd;
			8'd161: exp_lut_lookup = 16'h00d6;
			8'd162: exp_lut_lookup = 16'h00cf;
			8'd163: exp_lut_lookup = 16'h00c9;
			8'd164: exp_lut_lookup = 16'h00c3;
			8'd165: exp_lut_lookup = 16'h00bd;
			8'd166: exp_lut_lookup = 16'h00b7;
			8'd167: exp_lut_lookup = 16'h00b1;
			8'd168: exp_lut_lookup = 16'h00ac;
			8'd169: exp_lut_lookup = 16'h00a7;
			8'd170: exp_lut_lookup = 16'h00a2;
			8'd171: exp_lut_lookup = 16'h009d;
			8'd172: exp_lut_lookup = 16'h0098;
			8'd173: exp_lut_lookup = 16'h0093;
			8'd174: exp_lut_lookup = 16'h008f;
			8'd175: exp_lut_lookup = 16'h008a;
			8'd176: exp_lut_lookup = 16'h0086;
			8'd177: exp_lut_lookup = 16'h0082;
			8'd178: exp_lut_lookup = 16'h007e;
			8'd179: exp_lut_lookup = 16'h007a;
			8'd180: exp_lut_lookup = 16'h0076;
			8'd181: exp_lut_lookup = 16'h0073;
			8'd182: exp_lut_lookup = 16'h006f;
			8'd183: exp_lut_lookup = 16'h006c;
			8'd184: exp_lut_lookup = 16'h0068;
			8'd185: exp_lut_lookup = 16'h0065;
			8'd186: exp_lut_lookup = 16'h0062;
			8'd187: exp_lut_lookup = 16'h005f;
			8'd188: exp_lut_lookup = 16'h005c;
			8'd189: exp_lut_lookup = 16'h0059;
			8'd190: exp_lut_lookup = 16'h0056;
			8'd191: exp_lut_lookup = 16'h0054;
			8'd192: exp_lut_lookup = 16'h0051;
			8'd193: exp_lut_lookup = 16'h004f;
			8'd194: exp_lut_lookup = 16'h004c;
			8'd195: exp_lut_lookup = 16'h004a;
			8'd196: exp_lut_lookup = 16'h0048;
			8'd197: exp_lut_lookup = 16'h0045;
			8'd198: exp_lut_lookup = 16'h0043;
			8'd199: exp_lut_lookup = 16'h0041;
			8'd200: exp_lut_lookup = 16'h003f;
			8'd201: exp_lut_lookup = 16'h003d;
			8'd202: exp_lut_lookup = 16'h003b;
			8'd203: exp_lut_lookup = 16'h003a;
			8'd204: exp_lut_lookup = 16'h0038;
			8'd205: exp_lut_lookup = 16'h0036;
			8'd206: exp_lut_lookup = 16'h0034;
			8'd207: exp_lut_lookup = 16'h0033;
			8'd208: exp_lut_lookup = 16'h0031;
			8'd209: exp_lut_lookup = 16'h0030;
			8'd210: exp_lut_lookup = 16'h002e;
			8'd211: exp_lut_lookup = 16'h002d;
			8'd212: exp_lut_lookup = 16'h002b;
			8'd213: exp_lut_lookup = 16'h002a;
			8'd214: exp_lut_lookup = 16'h0029;
			8'd215: exp_lut_lookup = 16'h0028;
			8'd216: exp_lut_lookup = 16'h0026;
			8'd217: exp_lut_lookup = 16'h0025;
			8'd218: exp_lut_lookup = 16'h0024;
			8'd219: exp_lut_lookup = 16'h0023;
			8'd220: exp_lut_lookup = 16'h0022;
			8'd221: exp_lut_lookup = 16'h0021;
			8'd222: exp_lut_lookup = 16'h0020;
			8'd223: exp_lut_lookup = 16'h001f;
			8'd224: exp_lut_lookup = 16'h001e;
			8'd225: exp_lut_lookup = 16'h001d;
			8'd226: exp_lut_lookup = 16'h001c;
			8'd227: exp_lut_lookup = 16'h001b;
			8'd228: exp_lut_lookup = 16'h001a;
			8'd229: exp_lut_lookup = 16'h001a;
			8'd230: exp_lut_lookup = 16'h0019;
			8'd231: exp_lut_lookup = 16'h0018;
			8'd232: exp_lut_lookup = 16'h0017;
			8'd233: exp_lut_lookup = 16'h0017;
			8'd234: exp_lut_lookup = 16'h0016;
			8'd235: exp_lut_lookup = 16'h0015;
			8'd236: exp_lut_lookup = 16'h0015;
			8'd237: exp_lut_lookup = 16'h0014;
			8'd238: exp_lut_lookup = 16'h0013;
			8'd239: exp_lut_lookup = 16'h0013;
			8'd240: exp_lut_lookup = 16'h0012;
			8'd241: exp_lut_lookup = 16'h0012;
			8'd242: exp_lut_lookup = 16'h0011;
			8'd243: exp_lut_lookup = 16'h0011;
			8'd244: exp_lut_lookup = 16'h0010;
			8'd245: exp_lut_lookup = 16'h0010;
			8'd246: exp_lut_lookup = 16'h000f;
			8'd247: exp_lut_lookup = 16'h000f;
			8'd248: exp_lut_lookup = 16'h000e;
			8'd249: exp_lut_lookup = 16'h000e;
			8'd250: exp_lut_lookup = 16'h000d;
			8'd251: exp_lut_lookup = 16'h000d;
			8'd252: exp_lut_lookup = 16'h000c;
			8'd253: exp_lut_lookup = 16'h000c;
			8'd254: exp_lut_lookup = 16'h000c;
			8'd255: exp_lut_lookup = 16'h000b;
			default: exp_lut_lookup = 16'h0000;
		endcase
	endfunction
	localparam signed [31:0] pkg_params_EXP_OUT_FRAC = 15;
	function automatic signed [63:0] round_shift_15;
		input reg signed [63:0] x;
		localparam signed [63:0] HALF_15 = 64'sd1 <<< 14;
		round_shift_15 = $signed(x + HALF_15) >>> pkg_params_EXP_OUT_FRAC;
	endfunction
	wire signed [31:0] s_eff [0:7];
	wire lane_masked [0:7];
	wire signed [31:0] m_01;
	wire signed [31:0] m_23;
	wire signed [31:0] m_45;
	wire signed [31:0] m_67;
	wire signed [31:0] m_03;
	wire signed [31:0] m_47;
	wire signed [31:0] m_tile;
	wire signed [31:0] m_new_comb;
	wire m_old_neginf;
	wire m_new_neginf;
	reg sm_stage0;
	reg signed [31:0] m_old_r;
	reg signed [31:0] l_old_r;
	reg m_old_neginf_r;
	reg m_new_neginf_r;
	reg signed [31:0] s_eff_r [0:7];
	reg lane_masked_r [0:7];
	localparam signed [31:0] pkg_params_DELTA_WIDTH = 33;
	wire signed [32:0] m_old_ext_r;
	wire signed [32:0] m_new_ext_r;
	wire signed [32:0] alpha_delta;
	wire signed [32:0] alpha_neg_delta;
	wire [7:0] alpha_idx;
	wire alpha_oob;
	wire [7:0] p_idx [0:7];
	wire p_oob [0:7];
	genvar _gv_c_2;
	localparam signed [32:0] pkg_params_EXP_CUTOFF_DELTA = -33'sd256;
	localparam signed [31:0] pkg_params_NEG_INF_INT32 = 32'shc0000000;
	generate
		for (_gv_c_2 = 0; _gv_c_2 < pkg_params_TILE_BC; _gv_c_2 = _gv_c_2 + 1) begin : gen_sm_in
			localparam c = _gv_c_2;
			wire signed [31:0] s_raw;
			wire is_msk;
			wire signed [32:0] s_ext_r;
			wire signed [32:0] p_delta;
			wire signed [32:0] p_neg;
			assign s_raw = $signed(s_fp_flat[c * pkg_params_ACC_WIDTH+:pkg_params_ACC_WIDTH]);
			assign is_msk = ~sm_valid_mask[c] || (s_raw == pkg_params_NEG_INF_INT32);
			assign lane_masked[c] = is_msk;
			assign s_eff[c] = (is_msk ? pkg_params_NEG_INF_INT32 : s_raw);
			assign s_ext_r = {{pkg_params_DELTA_WIDTH - pkg_params_ACC_WIDTH {s_eff_r[c][31]}}, s_eff_r[c]};
			assign p_delta = s_ext_r - m_new_ext_r;
			assign p_neg = -p_delta;
			assign p_oob[c] = (lane_masked_r[c] || m_new_neginf_r) || (p_delta <= pkg_params_EXP_CUTOFF_DELTA);
			assign p_idx[c] = p_neg[7:0];
		end
	endgenerate
	assign m_01 = (s_eff[0] > s_eff[1] ? s_eff[0] : s_eff[1]);
	assign m_23 = (s_eff[2] > s_eff[3] ? s_eff[2] : s_eff[3]);
	assign m_45 = (s_eff[4] > s_eff[5] ? s_eff[4] : s_eff[5]);
	assign m_67 = (s_eff[6] > s_eff[7] ? s_eff[6] : s_eff[7]);
	assign m_03 = (m_01 > m_23 ? m_01 : m_23);
	assign m_47 = (m_45 > m_67 ? m_45 : m_67);
	assign m_tile = (m_03 > m_47 ? m_03 : m_47);
	assign m_new_comb = (m_tile > m_old ? m_tile : m_old);
	assign m_old_neginf = m_old == pkg_params_NEG_INF_INT32;
	assign m_new_neginf = m_new_comb == pkg_params_NEG_INF_INT32;
	assign m_old_ext_r = {{pkg_params_DELTA_WIDTH - pkg_params_ACC_WIDTH {m_old_r[31]}}, m_old_r};
	assign m_new_ext_r = {{pkg_params_DELTA_WIDTH - pkg_params_ACC_WIDTH {m_new[31]}}, m_new};
	assign alpha_delta = m_old_ext_r - m_new_ext_r;
	assign alpha_neg_delta = -alpha_delta;
	assign alpha_oob = m_old_neginf_r || (alpha_delta <= pkg_params_EXP_CUTOFF_DELTA);
	assign alpha_idx = alpha_neg_delta[7:0];
	reg sm_stage1;
	reg [15:0] p_lane_r [0:7];
	wire signed [63:0] l_old_64;
	wire signed [63:0] alpha_64;
	wire signed [63:0] l_scaled_64;
	wire [19:0] p_sum_20;
	wire signed [31:0] l_scaled_32;
	wire signed [31:0] p_sum_32;
	assign l_old_64 = {{32 {l_old_r[31]}}, l_old_r};
	assign alpha_64 = $signed({{48 {1'b0}}, alpha_fp});
	assign l_scaled_64 = round_shift_15(l_old_64 * alpha_64);
	assign l_scaled_32 = l_scaled_64[31:0];
	assign p_sum_20 = (((((({4'd0, p_lane_r[0]} + {4'd0, p_lane_r[1]}) + {4'd0, p_lane_r[2]}) + {4'd0, p_lane_r[3]}) + {4'd0, p_lane_r[4]}) + {4'd0, p_lane_r[5]}) + {4'd0, p_lane_r[6]}) + {4'd0, p_lane_r[7]};
	assign p_sum_32 = $signed({12'd0, p_sum_20});
	generate
		for (_gv_c_2 = 0; _gv_c_2 < pkg_params_TILE_BC; _gv_c_2 = _gv_c_2 + 1) begin : gen_sm_out
			localparam c = _gv_c_2;
			assign p_fp_flat[c * pkg_params_EXP_OUT_BITS+:pkg_params_EXP_OUT_BITS] = p_lane_r[c];
		end
	endgenerate
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			sm_stage0 <= 1'b0;
			sm_stage1 <= 1'b0;
			sm_done <= 1'b0;
			m_new <= 1'sb0;
			m_old_r <= 1'sb0;
			m_old_neginf_r <= 1'b0;
			m_new_neginf_r <= 1'b0;
			alpha_fp <= 1'sb0;
			l_old_r <= 1'sb0;
			l_new <= 1'sb0;
			begin : sv2v_autoblock_1
				reg signed [31:0] k;
				for (k = 0; k < pkg_params_TILE_BC; k = k + 1)
					begin
						s_eff_r[k] <= 1'sb0;
						lane_masked_r[k] <= 1'b0;
						p_lane_r[k] <= 1'sb0;
					end
			end
		end
		else begin
			sm_done <= 1'b0;
			if (sm_start) begin
				sm_stage0 <= 1'b1;
				sm_stage1 <= 1'b0;
				m_new <= m_new_comb;
				m_old_r <= m_old;
				l_old_r <= l_old;
				m_old_neginf_r <= m_old_neginf;
				m_new_neginf_r <= m_new_neginf;
				begin : sv2v_autoblock_2
					reg signed [31:0] k;
					for (k = 0; k < pkg_params_TILE_BC; k = k + 1)
						begin
							s_eff_r[k] <= s_eff[k];
							lane_masked_r[k] <= lane_masked[k];
						end
				end
			end
			else if (sm_stage0) begin
				sm_stage0 <= 1'b0;
				sm_stage1 <= 1'b1;
				alpha_fp <= (alpha_oob ? {16 {1'sb0}} : exp_lut_lookup(alpha_idx));
				begin : sv2v_autoblock_3
					reg signed [31:0] k;
					for (k = 0; k < pkg_params_TILE_BC; k = k + 1)
						p_lane_r[k] <= (p_oob[k] ? {16 {1'sb0}} : exp_lut_lookup(p_idx[k]));
				end
			end
			else if (sm_stage1) begin
				sm_stage1 <= 1'b0;
				sm_done <= 1'b1;
				l_new <= l_scaled_32 + p_sum_32;
			end
		end
	wire [(O_LANES * pkg_params_O_ACC_WIDTH) - 1:0] next_o_resc;
	wire [(O_LANES * pkg_params_O_ACC_WIDTH) - 1:0] next_o_accum;
	wire signed [63:0] resc_alpha_64;
	assign resc_alpha_64 = $signed({{48 {1'b0}}, resc_alpha_fp});
	genvar _gv_j_1;
	generate
		for (_gv_j_1 = 0; _gv_j_1 < O_LANES; _gv_j_1 = _gv_j_1 + 1) begin : gen_o_lane
			localparam j = _gv_j_1;
			wire signed [39:0] o_in;
			wire signed [63:0] o_in_64;
			wire signed [63:0] o_resc_64;
			wire signed [39:0] acc_o_in;
			wire signed [39:0] acc_pv_in;
			wire signed [39:0] acc_sum;
			assign o_in = $signed(o_acc_in_flat[j * pkg_params_O_ACC_WIDTH+:pkg_params_O_ACC_WIDTH]);
			assign o_in_64 = {{24 {o_in[39]}}, o_in};
			assign o_resc_64 = round_shift_15(o_in_64 * resc_alpha_64);
			assign next_o_resc[j * pkg_params_O_ACC_WIDTH+:pkg_params_O_ACC_WIDTH] = o_resc_64[39:0];
			assign acc_o_in = $signed(accum_o_in_flat[j * pkg_params_O_ACC_WIDTH+:pkg_params_O_ACC_WIDTH]);
			assign acc_pv_in = $signed(accum_pv_in_flat[j * pkg_params_O_ACC_WIDTH+:pkg_params_O_ACC_WIDTH]);
			assign acc_sum = acc_o_in + acc_pv_in;
			assign next_o_accum[j * pkg_params_O_ACC_WIDTH+:pkg_params_O_ACC_WIDTH] = acc_sum;
		end
	endgenerate
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			resc_done <= 1'b0;
			o_acc_resc_flat <= 1'sb0;
			accum_done <= 1'b0;
			o_acc_accum_flat <= 1'sb0;
		end
		else begin
			resc_done <= resc_start;
			accum_done <= accum_start;
			if (resc_start)
				o_acc_resc_flat <= next_o_resc;
			if (accum_start)
				o_acc_accum_flat <= next_o_accum;
		end
	wire div_o_neg;
	wire [39:0] div_o_abs;
	wire [54:0] div_num_abs;
	wire [30:0] div_half_den;
	wire [55:0] div_dividend_init;
	wire div_l_nonpos;
	wire div_o_zero;
	wire [30:0] div_l_pos;
	assign div_o_neg = div_o_acc[39];
	assign div_o_abs = (div_o_neg ? $unsigned(-div_o_acc) : $unsigned(div_o_acc));
	assign div_num_abs = {div_o_abs, {pkg_params_EXP_OUT_FRAC {1'b0}}};
	assign div_l_nonpos = div_l_acc <= 32'sd0;
	assign div_o_zero = div_o_acc == 40'sd0;
	assign div_l_pos = div_l_acc[30:0];
	assign div_half_den = {1'b0, div_l_pos[30:1]};
	assign div_dividend_init = {1'b0, div_num_abs} + {25'd0, div_half_den};
	reg div_sign_r;
	reg [30:0] div_den_r;
	reg [55:0] div_shift_r;
	reg [31:0] div_rem_r;
	reg [55:0] div_quot_r;
	reg [5:0] div_cnt_r;
	wire [31:0] div_rem_next;
	wire [31:0] div_den_ext;
	wire div_ge;
	wire [31:0] div_rem_sub;
	wire [55:0] div_shift_next;
	wire [55:0] div_quot_next;
	wire signed [31:0] div_quot_signed;
	assign div_rem_next = {div_rem_r[30:0], div_shift_r[55]};
	assign div_den_ext = {1'b0, div_den_r};
	assign div_ge = div_rem_next >= div_den_ext;
	assign div_rem_sub = (div_ge ? div_rem_next - div_den_ext : div_rem_next);
	assign div_shift_next = {div_shift_r[54:0], 1'b0};
	assign div_quot_next = {div_quot_r[54:0], div_ge};
	assign div_quot_signed = (div_sign_r ? -$signed(div_quot_r[31:0]) : $signed(div_quot_r[31:0]));
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			div_busy <= 1'b0;
			div_done <= 1'b0;
			div_o_fp <= 1'sb0;
			div_sign_r <= 1'b0;
			div_den_r <= 1'sb0;
			div_shift_r <= 1'sb0;
			div_rem_r <= 1'sb0;
			div_quot_r <= 1'sb0;
			div_cnt_r <= 1'sb0;
		end
		else begin
			div_done <= 1'b0;
			if (div_start) begin
				if (div_l_nonpos || div_o_zero) begin
					div_busy <= 1'b0;
					div_done <= 1'b1;
					div_o_fp <= 1'sb0;
				end
				else begin
					div_busy <= 1'b1;
					div_sign_r <= div_o_neg;
					div_den_r <= div_l_pos;
					div_shift_r <= div_dividend_init;
					div_rem_r <= 1'sb0;
					div_quot_r <= 1'sb0;
					div_cnt_r <= 6'd56;
				end
			end
			else if (div_busy) begin
				if (div_cnt_r != 6'd0) begin
					div_rem_r <= div_rem_sub;
					div_quot_r <= div_quot_next;
					div_shift_r <= div_shift_next;
					div_cnt_r <= div_cnt_r - 6'd1;
				end
				else begin
					div_busy <= 1'b0;
					div_done <= 1'b1;
					div_o_fp <= div_quot_signed;
				end
			end
		end
endmodule
module tile_controller (
	clk,
	rst_n,
	start,
	cfg_n_heads,
	cfg_seq_len_q,
	cfg_seq_len_kv,
	cfg_q_offset,
	cfg_causal,
	busy,
	done,
	irq,
	state_dbg,
	cur_head,
	cur_q_blk,
	cur_kv_tile,
	cur_br_eff,
	cur_n_sub,
	cur_n_kv_tiles,
	cur_kv_len,
	cur_q_blk_pos,
	q_bank_sel,
	kv_bank_sel,
	s_bank_sel,
	cmd_load_q_start,
	cmd_load_q_done,
	cmd_load_kv_start,
	cmd_load_kv_tile,
	cmd_load_kv_bank,
	cmd_load_kv_len,
	cmd_load_kv_done,
	cmd_qkt_start,
	cmd_qkt_done,
	cmd_req_qk_start,
	cmd_req_qk_done,
	cmd_sm_start,
	cmd_sm_done,
	cmd_resc_start,
	cmd_resc_done,
	cmd_pv_start,
	cmd_pv_done,
	cmd_div_start,
	cmd_div_done,
	cmd_req_out_start,
	cmd_req_out_done,
	cmd_store_o_start,
	cmd_store_o_done
);
	input wire clk;
	input wire rst_n;
	input wire start;
	input wire [1:0] cfg_n_heads;
	input wire [10:0] cfg_seq_len_q;
	input wire [10:0] cfg_seq_len_kv;
	input wire signed [11:0] cfg_q_offset;
	input wire cfg_causal;
	output wire busy;
	output wire done;
	output wire irq;
	output wire [3:0] state_dbg;
	output wire [1:0] cur_head;
	output wire [4:0] cur_q_blk;
	output wire [7:0] cur_kv_tile;
	output wire [6:0] cur_br_eff;
	output wire [3:0] cur_n_sub;
	output wire [7:0] cur_n_kv_tiles;
	output wire [3:0] cur_kv_len;
	output wire signed [12:0] cur_q_blk_pos;
	output reg q_bank_sel;
	output reg kv_bank_sel;
	output reg s_bank_sel;
	output reg cmd_load_q_start;
	input wire cmd_load_q_done;
	output reg cmd_load_kv_start;
	output reg [7:0] cmd_load_kv_tile;
	output reg cmd_load_kv_bank;
	output reg [3:0] cmd_load_kv_len;
	input wire cmd_load_kv_done;
	output reg cmd_qkt_start;
	input wire cmd_qkt_done;
	output reg cmd_req_qk_start;
	input wire cmd_req_qk_done;
	output reg cmd_sm_start;
	input wire cmd_sm_done;
	output reg cmd_resc_start;
	input wire cmd_resc_done;
	output reg cmd_pv_start;
	input wire cmd_pv_done;
	output reg cmd_div_start;
	input wire cmd_div_done;
	output reg cmd_req_out_start;
	input wire cmd_req_out_done;
	output reg cmd_store_o_start;
	input wire cmd_store_o_done;
	reg [3:0] state;
	reg [1:0] lat_n_heads;
	reg [10:0] lat_seq_q;
	reg [10:0] lat_seq_kv;
	reg signed [11:0] lat_q_offset;
	reg lat_causal;
	reg [4:0] n_q_blocks;
	reg [7:0] n_kv_tiles;
	reg [1:0] h_cnt;
	reg [4:0] i_blk;
	reg [7:0] j_tile;
	reg kv_dma_active;
	reg [7:0] kv_dma_tile;
	reg kv_dma_bank;
	reg kv_prefetch_ready;
	reg [7:0] kv_prefetch_tile;
	reg kv_prefetch_bank;
	wire [10:0] q_rem;
	wire [6:0] br_eff_comb;
	wire [3:0] n_sub_comb;
	wire [10:0] kv_rem;
	wire [3:0] kv_len_comb;
	reg signed [12:0] cur_q_blk_pos_r;
	wire signed [12:0] r_end_pos_comb;
	wire signed [12:0] k_start_pos_comb;
	wire causal_skip_cur;
	wire [7:0] j_next;
	wire [10:0] kv_next_rem;
	wire [3:0] kv_next_len;
	wire signed [12:0] k_next_pos;
	wire can_prefetch_next;
	reg sub_started;
	assign state_dbg = state;
	assign busy = (state != 4'd0) && (state != 4'd14);
	assign done = state == 4'd14;
	assign irq = state == 4'd14;
	assign cur_head = h_cnt;
	assign cur_q_blk = i_blk;
	assign cur_kv_tile = j_tile;
	assign cur_n_kv_tiles = n_kv_tiles;
	assign q_rem = lat_seq_q - ({6'd0, i_blk} * 11'd64);
	assign br_eff_comb = (q_rem >= 11'd64 ? 7'd64 : q_rem[6:0]);
	assign n_sub_comb = (br_eff_comb + 7'd7) >> 3;
	assign kv_rem = lat_seq_kv - ({3'd0, j_tile} * 11'd8);
	assign kv_len_comb = (kv_rem >= 11'd8 ? 4'd8 : kv_rem[3:0]);
	assign r_end_pos_comb = (cur_q_blk_pos_r + $signed({6'd0, br_eff_comb})) - 13'sd1;
	assign k_start_pos_comb = $signed({2'd0, j_tile, 3'd0});
	assign causal_skip_cur = lat_causal && (k_start_pos_comb > r_end_pos_comb);
	assign cur_br_eff = br_eff_comb;
	assign cur_n_sub = n_sub_comb;
	assign cur_kv_len = kv_len_comb;
	assign cur_q_blk_pos = cur_q_blk_pos_r;
	assign j_next = j_tile + 8'd1;
	assign kv_next_rem = lat_seq_kv - ({3'd0, j_next} * 11'd8);
	assign kv_next_len = (kv_next_rem >= 11'd8 ? 4'd8 : kv_next_rem[3:0]);
	assign k_next_pos = $signed({2'd0, j_next, 3'd0});
	assign can_prefetch_next = (j_next < n_kv_tiles) && (!lat_causal || (k_next_pos <= r_end_pos_comb));
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			state <= 4'd0;
			lat_n_heads <= 2'd0;
			lat_seq_q <= 11'd0;
			lat_seq_kv <= 11'd0;
			lat_q_offset <= 12'sd0;
			lat_causal <= 1'b0;
			n_q_blocks <= 5'd0;
			n_kv_tiles <= 8'd0;
			h_cnt <= 2'd0;
			i_blk <= 5'd0;
			j_tile <= 8'd0;
			cur_q_blk_pos_r <= 13'sd0;
			q_bank_sel <= 1'b0;
			kv_bank_sel <= 1'b0;
			s_bank_sel <= 1'b0;
			kv_dma_active <= 1'b0;
			kv_dma_tile <= 8'd0;
			kv_dma_bank <= 1'b0;
			kv_prefetch_ready <= 1'b0;
			kv_prefetch_tile <= 8'd0;
			kv_prefetch_bank <= 1'b0;
			sub_started <= 1'b0;
			cmd_load_q_start <= 1'b0;
			cmd_load_kv_start <= 1'b0;
			cmd_load_kv_tile <= 8'd0;
			cmd_load_kv_bank <= 1'b0;
			cmd_load_kv_len <= 4'd0;
			cmd_qkt_start <= 1'b0;
			cmd_req_qk_start <= 1'b0;
			cmd_sm_start <= 1'b0;
			cmd_resc_start <= 1'b0;
			cmd_pv_start <= 1'b0;
			cmd_div_start <= 1'b0;
			cmd_req_out_start <= 1'b0;
			cmd_store_o_start <= 1'b0;
		end
		else begin
			cmd_load_q_start <= 1'b0;
			cmd_load_kv_start <= 1'b0;
			cmd_qkt_start <= 1'b0;
			cmd_req_qk_start <= 1'b0;
			cmd_sm_start <= 1'b0;
			cmd_resc_start <= 1'b0;
			cmd_pv_start <= 1'b0;
			cmd_div_start <= 1'b0;
			cmd_req_out_start <= 1'b0;
			cmd_store_o_start <= 1'b0;
			if (kv_dma_active && cmd_load_kv_done) begin
				kv_dma_active <= 1'b0;
				kv_prefetch_ready <= 1'b1;
				kv_prefetch_tile <= kv_dma_tile;
				kv_prefetch_bank <= kv_dma_bank;
			end
			case (state)
				4'd0:
					if (start) begin
						lat_n_heads <= cfg_n_heads;
						lat_seq_q <= cfg_seq_len_q;
						lat_seq_kv <= cfg_seq_len_kv;
						lat_q_offset <= cfg_q_offset;
						lat_causal <= cfg_causal;
						n_q_blocks <= (cfg_seq_len_q + 11'd63) >> 6;
						n_kv_tiles <= (cfg_seq_len_kv + 11'd7) >> 3;
						h_cnt <= 2'd0;
						i_blk <= 5'd0;
						j_tile <= 8'd0;
						cur_q_blk_pos_r <= $signed({cfg_q_offset[11], cfg_q_offset});
						q_bank_sel <= 1'b0;
						kv_bank_sel <= 1'b0;
						s_bank_sel <= 1'b0;
						kv_dma_active <= 1'b0;
						kv_prefetch_ready <= 1'b0;
						sub_started <= 1'b0;
						if (((cfg_n_heads == 2'd0) || (cfg_seq_len_q == 11'd0)) || (cfg_seq_len_kv == 11'd0))
							state <= 4'd14;
						else
							state <= 4'd1;
					end
				4'd1: begin
					i_blk <= 5'd0;
					j_tile <= 8'd0;
					cur_q_blk_pos_r <= $signed({lat_q_offset[11], lat_q_offset});
					kv_prefetch_ready <= 1'b0;
					sub_started <= 1'b0;
					state <= 4'd2;
				end
				4'd2:
					if (!sub_started) begin
						cmd_load_q_start <= 1'b1;
						sub_started <= 1'b1;
						j_tile <= 8'd0;
						kv_prefetch_ready <= 1'b0;
					end
					else if (cmd_load_q_done) begin
						sub_started <= 1'b0;
						state <= 4'd3;
					end
				4'd3: begin
					sub_started <= 1'b0;
					if (causal_skip_cur)
						state <= 4'd10;
					else
						state <= 4'd4;
				end
				4'd4:
					if (kv_prefetch_ready && (kv_prefetch_tile == j_tile)) begin
						kv_bank_sel <= kv_prefetch_bank;
						kv_prefetch_ready <= 1'b0;
						sub_started <= 1'b0;
						state <= 4'd5;
						if (can_prefetch_next && !kv_dma_active) begin
							cmd_load_kv_start <= 1'b1;
							cmd_load_kv_tile <= j_next;
							cmd_load_kv_bank <= ~kv_prefetch_bank;
							cmd_load_kv_len <= kv_next_len;
							kv_dma_active <= 1'b1;
							kv_dma_tile <= j_next;
							kv_dma_bank <= ~kv_prefetch_bank;
						end
					end
					else if (!kv_dma_active && !sub_started) begin
						cmd_load_kv_start <= 1'b1;
						cmd_load_kv_tile <= j_tile;
						cmd_load_kv_bank <= kv_bank_sel;
						cmd_load_kv_len <= kv_len_comb;
						kv_dma_active <= 1'b1;
						kv_dma_tile <= j_tile;
						kv_dma_bank <= kv_bank_sel;
						sub_started <= 1'b1;
					end
				4'd5:
					if (!sub_started) begin
						cmd_qkt_start <= 1'b1;
						sub_started <= 1'b1;
						if ((can_prefetch_next && !kv_dma_active) && !kv_prefetch_ready) begin
							cmd_load_kv_start <= 1'b1;
							cmd_load_kv_tile <= j_next;
							cmd_load_kv_bank <= ~kv_bank_sel;
							cmd_load_kv_len <= kv_next_len;
							kv_dma_active <= 1'b1;
							kv_dma_tile <= j_next;
							kv_dma_bank <= ~kv_bank_sel;
						end
					end
					else if (cmd_qkt_done) begin
						sub_started <= 1'b0;
						state <= 4'd6;
					end
				4'd6:
					if (!sub_started) begin
						cmd_req_qk_start <= 1'b1;
						sub_started <= 1'b1;
					end
					else if (cmd_req_qk_done) begin
						sub_started <= 1'b0;
						state <= 4'd7;
					end
				4'd7:
					if (!sub_started) begin
						cmd_sm_start <= 1'b1;
						sub_started <= 1'b1;
					end
					else if (cmd_sm_done) begin
						sub_started <= 1'b0;
						if (j_tile == 8'd0)
							state <= 4'd9;
						else
							state <= 4'd8;
					end
				4'd8:
					if (!sub_started) begin
						cmd_resc_start <= 1'b1;
						sub_started <= 1'b1;
					end
					else if (cmd_resc_done) begin
						sub_started <= 1'b0;
						state <= 4'd9;
					end
				4'd9:
					if (!sub_started) begin
						cmd_pv_start <= 1'b1;
						sub_started <= 1'b1;
					end
					else if (cmd_pv_done) begin
						sub_started <= 1'b0;
						state <= 4'd10;
					end
				4'd10: begin
					s_bank_sel <= ~s_bank_sel;
					if ((j_tile + 8'd1) < n_kv_tiles) begin
						j_tile <= j_tile + 8'd1;
						state <= 4'd3;
					end
					else
						state <= 4'd11;
				end
				4'd11:
					if (!sub_started) begin
						cmd_div_start <= 1'b1;
						sub_started <= 1'b1;
					end
					else if (cmd_div_done) begin
						sub_started <= 1'b0;
						state <= 4'd12;
					end
				4'd12:
					if (!sub_started) begin
						cmd_req_out_start <= 1'b1;
						sub_started <= 1'b1;
					end
					else if (cmd_req_out_done) begin
						sub_started <= 1'b0;
						state <= 4'd13;
					end
				4'd13:
					if (!sub_started) begin
						cmd_store_o_start <= 1'b1;
						sub_started <= 1'b1;
					end
					else if (cmd_store_o_done) begin
						sub_started <= 1'b0;
						q_bank_sel <= ~q_bank_sel;
						if ((i_blk + 5'd1) < n_q_blocks) begin
							i_blk <= i_blk + 5'd1;
							cur_q_blk_pos_r <= cur_q_blk_pos_r + 13'sd64;
							state <= 4'd2;
						end
						else if ((h_cnt + 2'd1) < lat_n_heads) begin
							h_cnt <= h_cnt + 2'd1;
							state <= 4'd1;
						end
						else
							state <= 4'd14;
					end
				4'd14:
					if (!start)
						state <= 4'd0;
				default: state <= 4'd0;
			endcase
		end
endmodule
module attention_top (
	clk,
	rst_n,
	start,
	cfg_n_heads,
	cfg_seq_len_q,
	cfg_seq_len_kv,
	cfg_q_offset,
	cfg_causal,
	cfg_qk_m0,
	cfg_qk_shift,
	cfg_out_m0,
	cfg_out_shift,
	cfg_out_zp,
	busy,
	done,
	irq,
	dma_rd_req_valid,
	dma_rd_req_ready,
	dma_rd_tensor,
	dma_rd_head,
	dma_rd_row,
	dma_rd_slice,
	dma_rd_valid,
	dma_rd_ready,
	dma_rd_data,
	dma_wr_valid,
	dma_wr_ready,
	dma_wr_head,
	dma_wr_row,
	dma_wr_slice,
	dma_wr_data
);
	reg _sv2v_0;
	parameter [0:0] SYNC_START = 1'b0;
	input wire clk;
	input wire rst_n;
	input wire start;
	input wire [1:0] cfg_n_heads;
	input wire [10:0] cfg_seq_len_q;
	input wire [10:0] cfg_seq_len_kv;
	input wire signed [11:0] cfg_q_offset;
	input wire cfg_causal;
	localparam signed [31:0] pkg_params_DYADIC_M0_BITS = 31;
	input wire [30:0] cfg_qk_m0;
	localparam signed [31:0] pkg_params_DYADIC_SHIFT_BITS = 6;
	input wire [5:0] cfg_qk_shift;
	input wire [30:0] cfg_out_m0;
	input wire [5:0] cfg_out_shift;
	localparam signed [31:0] pkg_params_DATA_WIDTH = 8;
	input wire signed [7:0] cfg_out_zp;
	output wire busy;
	output wire done;
	output wire irq;
	output wire dma_rd_req_valid;
	input wire dma_rd_req_ready;
	output wire [1:0] dma_rd_tensor;
	output wire [1:0] dma_rd_head;
	output wire [10:0] dma_rd_row;
	output wire [1:0] dma_rd_slice;
	input wire dma_rd_valid;
	output wire dma_rd_ready;
	input wire [63:0] dma_rd_data;
	output wire dma_wr_valid;
	input wire dma_wr_ready;
	output wire [1:0] dma_wr_head;
	output wire [10:0] dma_wr_row;
	output wire [1:0] dma_wr_slice;
	output wire [63:0] dma_wr_data;
	reg rst_sync_ff1;
	reg rst_sync_ff2;
	wire rst_n_sync;
	always @(posedge clk or negedge rst_n)
		if (!rst_n) begin
			rst_sync_ff1 <= 1'b0;
			rst_sync_ff2 <= 1'b0;
		end
		else begin
			rst_sync_ff1 <= 1'b1;
			rst_sync_ff2 <= rst_sync_ff1;
		end
	assign rst_n_sync = rst_sync_ff2;
	reg start_sync_ff1;
	reg start_sync_ff2;
	wire start_eff;
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			start_sync_ff1 <= 1'b0;
			start_sync_ff2 <= 1'b0;
		end
		else begin
			start_sync_ff1 <= start;
			start_sync_ff2 <= start_sync_ff1;
		end
	assign start_eff = (SYNC_START ? start_sync_ff2 : start);
	reg [30:0] lat_qk_m0;
	reg [5:0] lat_qk_shift;
	reg [30:0] lat_out_m0;
	reg [5:0] lat_out_shift;
	reg signed [7:0] lat_out_zp;
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			lat_qk_m0 <= 1'sb0;
			lat_qk_shift <= 1'sb0;
			lat_out_m0 <= 1'sb0;
			lat_out_shift <= 1'sb0;
			lat_out_zp <= 1'sb0;
		end
		else if ((start_eff && !busy) && !done) begin
			lat_qk_m0 <= cfg_qk_m0;
			lat_qk_shift <= cfg_qk_shift;
			lat_out_m0 <= cfg_out_m0;
			lat_out_shift <= cfg_out_shift;
			lat_out_zp <= cfg_out_zp;
		end
	wire [3:0] state_dbg;
	wire [1:0] cur_head;
	wire [4:0] cur_q_blk;
	wire [7:0] cur_kv_tile;
	wire [6:0] cur_br_eff;
	wire [3:0] cur_n_sub;
	wire [7:0] cur_n_kv_tiles;
	wire [3:0] cur_kv_len;
	wire signed [12:0] cur_q_blk_pos;
	wire q_bank_sel;
	wire kv_bank_sel;
	wire s_bank_sel;
	wire cmd_load_q_start;
	reg cmd_load_q_done;
	wire cmd_load_kv_start;
	wire [7:0] cmd_load_kv_tile;
	wire cmd_load_kv_bank;
	wire [3:0] cmd_load_kv_len;
	reg cmd_load_kv_done;
	wire cmd_qkt_start;
	reg cmd_qkt_done;
	wire cmd_req_qk_start;
	reg cmd_req_qk_done;
	wire cmd_sm_start;
	reg cmd_sm_done;
	wire cmd_resc_start;
	reg cmd_resc_done;
	wire cmd_pv_start;
	reg cmd_pv_done;
	wire cmd_div_start;
	reg cmd_div_done;
	wire cmd_req_out_start;
	reg cmd_req_out_done;
	wire cmd_store_o_start;
	reg cmd_store_o_done;
	tile_controller u_ctrl(
		.clk(clk),
		.rst_n(rst_n_sync),
		.start(start_eff),
		.cfg_n_heads(cfg_n_heads),
		.cfg_seq_len_q(cfg_seq_len_q),
		.cfg_seq_len_kv(cfg_seq_len_kv),
		.cfg_q_offset(cfg_q_offset),
		.cfg_causal(cfg_causal),
		.busy(busy),
		.done(done),
		.irq(irq),
		.state_dbg(state_dbg),
		.cur_head(cur_head),
		.cur_q_blk(cur_q_blk),
		.cur_kv_tile(cur_kv_tile),
		.cur_br_eff(cur_br_eff),
		.cur_n_sub(cur_n_sub),
		.cur_n_kv_tiles(cur_n_kv_tiles),
		.cur_kv_len(cur_kv_len),
		.cur_q_blk_pos(cur_q_blk_pos),
		.q_bank_sel(q_bank_sel),
		.kv_bank_sel(kv_bank_sel),
		.s_bank_sel(s_bank_sel),
		.cmd_load_q_start(cmd_load_q_start),
		.cmd_load_q_done(cmd_load_q_done),
		.cmd_load_kv_start(cmd_load_kv_start),
		.cmd_load_kv_tile(cmd_load_kv_tile),
		.cmd_load_kv_bank(cmd_load_kv_bank),
		.cmd_load_kv_len(cmd_load_kv_len),
		.cmd_load_kv_done(cmd_load_kv_done),
		.cmd_qkt_start(cmd_qkt_start),
		.cmd_qkt_done(cmd_qkt_done),
		.cmd_req_qk_start(cmd_req_qk_start),
		.cmd_req_qk_done(cmd_req_qk_done),
		.cmd_sm_start(cmd_sm_start),
		.cmd_sm_done(cmd_sm_done),
		.cmd_resc_start(cmd_resc_start),
		.cmd_resc_done(cmd_resc_done),
		.cmd_pv_start(cmd_pv_start),
		.cmd_pv_done(cmd_pv_done),
		.cmd_div_start(cmd_div_start),
		.cmd_div_done(cmd_div_done),
		.cmd_req_out_start(cmd_req_out_start),
		.cmd_req_out_done(cmd_req_out_done),
		.cmd_store_o_start(cmd_store_o_start),
		.cmd_store_o_done(cmd_store_o_done)
	);
	reg q_wr_en [0:1];
	reg [7:0] q_wr_addr [0:1];
	reg [63:0] q_wr_data [0:1];
	reg q_rd_en [0:1];
	reg [7:0] q_rd_addr [0:1];
	wire [63:0] q_rd_data [0:1];
	wire q_rd_valid [0:1];
	reg k_wr_en [0:1];
	reg [4:0] k_wr_addr [0:1];
	reg [63:0] k_wr_data [0:1];
	reg k_rd_en [0:1];
	reg [4:0] k_rd_addr [0:1];
	wire [63:0] k_rd_data [0:1];
	wire k_rd_valid [0:1];
	reg v_wr_en [0:1];
	reg [4:0] v_wr_addr [0:1];
	reg [63:0] v_wr_data [0:1];
	reg v_rd_en [0:1];
	reg [4:0] v_rd_addr [0:1];
	wire [63:0] v_rd_data [0:1];
	wire v_rd_valid [0:1];
	reg s_wr_en [0:1];
	reg [5:0] s_wr_addr [0:1];
	reg [255:0] s_wr_data [0:1];
	reg s_rd_en [0:1];
	reg [5:0] s_rd_addr [0:1];
	wire [255:0] s_rd_data [0:1];
	wire s_rd_valid [0:1];
	reg p_wr_en;
	reg [5:0] p_wr_addr;
	reg [127:0] p_wr_data;
	reg p_rd_en;
	reg [5:0] p_rd_addr;
	wire [127:0] p_rd_data;
	wire p_rd_valid;
	reg ml_wr_en;
	reg [5:0] ml_wr_addr;
	reg [63:0] ml_wr_data;
	reg ml_rd_en;
	reg [5:0] ml_rd_addr;
	wire [63:0] ml_rd_data;
	wire ml_rd_valid;
	reg oacc_wr_en;
	reg [7:0] oacc_wr_addr;
	reg [319:0] oacc_wr_data;
	reg oacc_rd_en;
	reg [7:0] oacc_rd_addr;
	wire [319:0] oacc_rd_data;
	wire oacc_rd_valid;
	genvar _gv_b_1;
	generate
		for (_gv_b_1 = 0; _gv_b_1 < 2; _gv_b_1 = _gv_b_1 + 1) begin : gen_pp_sram
			localparam b = _gv_b_1;
			sram_buffer #(
				.DATA_WIDTH(64),
				.DEPTH(256),
				.ADDR_WIDTH(8)
			) u_bank_q(
				.clk(clk),
				.rst_n(rst_n_sync),
				.wr_en(q_wr_en[b]),
				.wr_addr(q_wr_addr[b]),
				.wr_data(q_wr_data[b]),
				.rd_en(q_rd_en[b]),
				.rd_addr(q_rd_addr[b]),
				.rd_data(q_rd_data[b]),
				.rd_valid(q_rd_valid[b])
			);
			sram_buffer #(
				.DATA_WIDTH(64),
				.DEPTH(32),
				.ADDR_WIDTH(5)
			) u_bank_k(
				.clk(clk),
				.rst_n(rst_n_sync),
				.wr_en(k_wr_en[b]),
				.wr_addr(k_wr_addr[b]),
				.wr_data(k_wr_data[b]),
				.rd_en(k_rd_en[b]),
				.rd_addr(k_rd_addr[b]),
				.rd_data(k_rd_data[b]),
				.rd_valid(k_rd_valid[b])
			);
			sram_buffer #(
				.DATA_WIDTH(64),
				.DEPTH(32),
				.ADDR_WIDTH(5)
			) u_bank_v(
				.clk(clk),
				.rst_n(rst_n_sync),
				.wr_en(v_wr_en[b]),
				.wr_addr(v_wr_addr[b]),
				.wr_data(v_wr_data[b]),
				.rd_en(v_rd_en[b]),
				.rd_addr(v_rd_addr[b]),
				.rd_data(v_rd_data[b]),
				.rd_valid(v_rd_valid[b])
			);
			sram_buffer #(
				.DATA_WIDTH(256),
				.DEPTH(64),
				.ADDR_WIDTH(6)
			) u_bank_s(
				.clk(clk),
				.rst_n(rst_n_sync),
				.wr_en(s_wr_en[b]),
				.wr_addr(s_wr_addr[b]),
				.wr_data(s_wr_data[b]),
				.rd_en(s_rd_en[b]),
				.rd_addr(s_rd_addr[b]),
				.rd_data(s_rd_data[b]),
				.rd_valid(s_rd_valid[b])
			);
		end
	endgenerate
	sram_buffer #(
		.DATA_WIDTH(128),
		.DEPTH(64),
		.ADDR_WIDTH(6)
	) u_bank_p(
		.clk(clk),
		.rst_n(rst_n_sync),
		.wr_en(p_wr_en),
		.wr_addr(p_wr_addr),
		.wr_data(p_wr_data),
		.rd_en(p_rd_en),
		.rd_addr(p_rd_addr),
		.rd_data(p_rd_data),
		.rd_valid(p_rd_valid)
	);
	sram_buffer #(
		.DATA_WIDTH(64),
		.DEPTH(64),
		.ADDR_WIDTH(6)
	) u_bank_ml(
		.clk(clk),
		.rst_n(rst_n_sync),
		.wr_en(ml_wr_en),
		.wr_addr(ml_wr_addr),
		.wr_data(ml_wr_data),
		.rd_en(ml_rd_en),
		.rd_addr(ml_rd_addr),
		.rd_data(ml_rd_data),
		.rd_valid(ml_rd_valid)
	);
	sram_buffer #(
		.DATA_WIDTH(320),
		.DEPTH(256),
		.ADDR_WIDTH(8)
	) u_bank_oacc(
		.clk(clk),
		.rst_n(rst_n_sync),
		.wr_en(oacc_wr_en),
		.wr_addr(oacc_wr_addr),
		.wr_data(oacc_wr_data),
		.rd_en(oacc_rd_en),
		.rd_addr(oacc_rd_addr),
		.rd_data(oacc_rd_data),
		.rd_valid(oacc_rd_valid)
	);
	reg sa_start;
	reg sa_clear_acc;
	reg [1:0] sa_mode;
	reg [6:0] sa_k_len;
	reg sa_in_valid;
	localparam signed [31:0] pkg_params_ARRAY_SIZE = 8;
	reg [(pkg_params_ARRAY_SIZE * pkg_params_DATA_WIDTH) - 1:0] sa_a_vec;
	reg [(pkg_params_ARRAY_SIZE * pkg_params_DATA_WIDTH) - 1:0] sa_b_vec;
	wire sa_in_ready;
	wire sa_busy;
	wire sa_done;
	localparam signed [31:0] pkg_params_ACC_WIDTH = 32;
	wire [((pkg_params_ARRAY_SIZE * pkg_params_ARRAY_SIZE) * pkg_params_ACC_WIDTH) - 1:0] sa_c_mat_out;
	systolic_array u_systolic(
		.clk(clk),
		.rst_n(rst_n_sync),
		.start(sa_start),
		.clear_acc(sa_clear_acc),
		.mode(sa_mode),
		.k_len(sa_k_len),
		.in_valid(sa_in_valid),
		.a_vec(sa_a_vec),
		.b_vec(sa_b_vec),
		.in_ready(sa_in_ready),
		.busy(sa_busy),
		.done(sa_done),
		.c_mat_out(sa_c_mat_out)
	);
	reg req_valid_in;
	reg [(pkg_params_ARRAY_SIZE * pkg_params_ACC_WIDTH) - 1:0] req_val_in;
	reg [30:0] req_m0;
	reg [5:0] req_shift;
	reg signed [7:0] req_zp;
	reg req_clip_en;
	wire req_valid_out;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_ACC_WIDTH) - 1:0] req_out_int32;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_DATA_WIDTH) - 1:0] req_out_int8;
	requant #(.LANES(pkg_params_ARRAY_SIZE)) u_requant(
		.clk(clk),
		.rst_n(rst_n_sync),
		.valid_in(req_valid_in),
		.val_in(req_val_in),
		.m0(req_m0),
		.shift(req_shift),
		.zero_point(req_zp),
		.clip_en(req_clip_en),
		.valid_out(req_valid_out),
		.out_int32(req_out_int32),
		.out_int8(req_out_int8)
	);
	wire sm_start;
	localparam signed [31:0] pkg_params_TILE_BC = 8;
	wire [7:0] sm_valid_mask;
	wire [(pkg_params_TILE_BC * pkg_params_ACC_WIDTH) - 1:0] sm_s_fp_flat;
	wire signed [31:0] sm_m_old;
	wire signed [31:0] sm_l_old;
	wire sm_done;
	wire signed [31:0] sm_m_new;
	localparam signed [31:0] pkg_params_EXP_OUT_BITS = 16;
	wire [15:0] sm_alpha_fp;
	wire [(pkg_params_TILE_BC * pkg_params_EXP_OUT_BITS) - 1:0] sm_p_fp_flat;
	wire signed [31:0] sm_l_new;
	wire resc_start;
	wire [15:0] resc_alpha_fp;
	localparam signed [31:0] pkg_params_O_ACC_WIDTH = 40;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_O_ACC_WIDTH) - 1:0] resc_o_in_flat;
	wire resc_done;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_O_ACC_WIDTH) - 1:0] resc_o_out_flat;
	wire accum_start;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_O_ACC_WIDTH) - 1:0] accum_o_in_flat;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_O_ACC_WIDTH) - 1:0] accum_pv_in_flat;
	wire accum_done;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_O_ACC_WIDTH) - 1:0] accum_o_out_flat;
	wire div_start;
	wire signed [39:0] div_o_acc;
	wire signed [31:0] div_l_acc;
	wire div_busy;
	wire div_done;
	wire signed [31:0] div_o_fp;
	softmax_unit #(.O_LANES(pkg_params_ARRAY_SIZE)) u_softmax(
		.clk(clk),
		.rst_n(rst_n_sync),
		.sm_start(sm_start),
		.sm_valid_mask(sm_valid_mask),
		.s_fp_flat(sm_s_fp_flat),
		.m_old(sm_m_old),
		.l_old(sm_l_old),
		.sm_done(sm_done),
		.m_new(sm_m_new),
		.alpha_fp(sm_alpha_fp),
		.p_fp_flat(sm_p_fp_flat),
		.l_new(sm_l_new),
		.resc_start(resc_start),
		.resc_alpha_fp(resc_alpha_fp),
		.o_acc_in_flat(resc_o_in_flat),
		.resc_done(resc_done),
		.o_acc_resc_flat(resc_o_out_flat),
		.accum_start(accum_start),
		.accum_o_in_flat(accum_o_in_flat),
		.accum_pv_in_flat(accum_pv_in_flat),
		.accum_done(accum_done),
		.o_acc_accum_flat(accum_o_out_flat),
		.div_start(div_start),
		.div_o_acc(div_o_acc),
		.div_l_acc(div_l_acc),
		.div_busy(div_busy),
		.div_done(div_done),
		.div_o_fp(div_o_fp)
	);
	reg lq_active;
	reg [8:0] lq_total_beats;
	reg [8:0] lq_req_cnt;
	reg [8:0] lq_resp_cnt;
	reg lq_init_active;
	reg [8:0] lq_init_cnt;
	wire lq_wr_en;
	wire [7:0] lq_wr_addr;
	wire [63:0] lq_wr_data;
	wire lq_ml_init_wr;
	wire [5:0] lq_ml_init_addr;
	wire lq_oacc_init_wr;
	wire [7:0] lq_oacc_init_addr;
	assign lq_wr_en = (lq_active && dma_rd_valid) && (lq_resp_cnt < lq_total_beats);
	assign lq_wr_addr = lq_resp_cnt[7:0];
	assign lq_wr_data = dma_rd_data;
	assign lq_ml_init_wr = (lq_init_active && (lq_init_cnt[1:0] == 2'd0)) && ({1'b0, lq_init_cnt[7:2]} < cur_br_eff);
	assign lq_ml_init_addr = lq_init_cnt[7:2];
	assign lq_oacc_init_wr = lq_init_active && (lq_init_cnt < lq_total_beats);
	assign lq_oacc_init_addr = lq_init_cnt[7:0];
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			lq_active <= 1'b0;
			lq_total_beats <= 9'd0;
			lq_req_cnt <= 9'd0;
			lq_resp_cnt <= 9'd0;
			lq_init_active <= 1'b0;
			lq_init_cnt <= 9'd0;
			cmd_load_q_done <= 1'b0;
		end
		else begin
			cmd_load_q_done <= 1'b0;
			if (cmd_load_q_start) begin
				lq_active <= 1'b1;
				lq_total_beats <= {cur_br_eff, 2'd0};
				lq_req_cnt <= 9'd0;
				lq_resp_cnt <= 9'd0;
				lq_init_active <= 1'b1;
				lq_init_cnt <= 9'd0;
			end
			else begin
				if (lq_init_active) begin
					if ((lq_init_cnt + 9'd1) >= lq_total_beats)
						lq_init_active <= 1'b0;
					else
						lq_init_cnt <= lq_init_cnt + 9'd1;
				end
				if (lq_active) begin
					if ((dma_rd_req_valid && dma_rd_req_ready) && (dma_rd_tensor == 2'd0))
						lq_req_cnt <= lq_req_cnt + 9'd1;
					if (dma_rd_valid && dma_rd_ready)
						lq_resp_cnt <= lq_resp_cnt + 9'd1;
					if (((lq_resp_cnt + (dma_rd_valid && dma_rd_ready ? 9'd1 : 9'd0)) >= lq_total_beats) && !lq_init_active) begin
						lq_active <= 1'b0;
						cmd_load_q_done <= 1'b1;
					end
				end
			end
		end
	reg lkv_active;
	reg [7:0] lkv_tile_r;
	reg lkv_bank_r;
	reg [3:0] lkv_len_r;
	reg [5:0] lkv_half_beats;
	reg [6:0] lkv_total_beats;
	reg [6:0] lkv_req_cnt;
	reg [6:0] lkv_resp_cnt;
	reg lkv_pad_active;
	reg [4:0] lkv_pad_addr;
	wire lkv_wr_k_en;
	wire [4:0] lkv_wr_k_addr;
	wire [63:0] lkv_wr_k_data;
	wire lkv_wr_v_en;
	wire [4:0] lkv_wr_v_addr;
	wire [63:0] lkv_wr_v_data;
	wire lkv_resp_is_k;
	wire [5:0] lkv_resp_v_off;
	assign lkv_resp_is_k = {1'b0, lkv_resp_cnt} < {2'd0, lkv_half_beats};
	assign lkv_resp_v_off = lkv_resp_cnt[5:0] - lkv_half_beats;
	assign lkv_wr_k_en = (((lkv_active && !lkv_pad_active) && dma_rd_valid) && lkv_resp_is_k) || lkv_pad_active;
	assign lkv_wr_k_addr = (lkv_pad_active ? lkv_pad_addr : lkv_resp_cnt[4:0]);
	assign lkv_wr_k_data = (lkv_pad_active ? 64'd0 : dma_rd_data);
	assign lkv_wr_v_en = ((((lkv_active && !lkv_pad_active) && dma_rd_valid) && !lkv_resp_is_k) && (lkv_resp_cnt < lkv_total_beats)) || lkv_pad_active;
	assign lkv_wr_v_addr = (lkv_pad_active ? lkv_pad_addr : lkv_resp_v_off[4:0]);
	assign lkv_wr_v_data = (lkv_pad_active ? 64'd0 : dma_rd_data);
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			lkv_active <= 1'b0;
			lkv_tile_r <= 8'd0;
			lkv_bank_r <= 1'b0;
			lkv_len_r <= 4'd0;
			lkv_half_beats <= 6'd0;
			lkv_total_beats <= 7'd0;
			lkv_req_cnt <= 7'd0;
			lkv_resp_cnt <= 7'd0;
			lkv_pad_active <= 1'b0;
			lkv_pad_addr <= 5'd0;
			cmd_load_kv_done <= 1'b0;
		end
		else begin
			cmd_load_kv_done <= 1'b0;
			if (cmd_load_kv_start) begin
				lkv_active <= 1'b1;
				lkv_tile_r <= cmd_load_kv_tile;
				lkv_bank_r <= cmd_load_kv_bank;
				lkv_len_r <= cmd_load_kv_len;
				lkv_half_beats <= {cmd_load_kv_len, 2'd0};
				lkv_total_beats <= {cmd_load_kv_len, 3'd0};
				lkv_req_cnt <= 7'd0;
				lkv_resp_cnt <= 7'd0;
				lkv_pad_active <= 1'b0;
				lkv_pad_addr <= {cmd_load_kv_len[2:0], 2'd0};
			end
			else if (lkv_pad_active) begin
				if (lkv_pad_addr == 5'd31) begin
					lkv_pad_active <= 1'b0;
					lkv_active <= 1'b0;
					cmd_load_kv_done <= 1'b1;
				end
				else
					lkv_pad_addr <= lkv_pad_addr + 5'd1;
			end
			else if (lkv_active) begin
				if ((dma_rd_req_valid && dma_rd_req_ready) && (dma_rd_tensor != 2'd0))
					lkv_req_cnt <= lkv_req_cnt + 7'd1;
				if (dma_rd_valid && dma_rd_ready)
					lkv_resp_cnt <= lkv_resp_cnt + 7'd1;
				if ((lkv_resp_cnt + (dma_rd_valid && dma_rd_ready ? 7'd1 : 7'd0)) >= lkv_total_beats) begin
					if (lkv_len_r < 4'd8) begin
						lkv_pad_active <= 1'b1;
						lkv_pad_addr <= {lkv_len_r[2:0], 2'd0};
					end
					else begin
						lkv_active <= 1'b0;
						cmd_load_kv_done <= 1'b1;
					end
				end
			end
		end
	wire lq_need_req;
	wire lkv_need_req;
	wire lkv_req_is_k;
	wire [5:0] lkv_req_v_off;
	assign lq_need_req = lq_active && (lq_req_cnt < lq_total_beats);
	assign lkv_need_req = (lkv_active && !lkv_pad_active) && (lkv_req_cnt < lkv_total_beats);
	assign lkv_req_is_k = {1'b0, lkv_req_cnt} < {2'd0, lkv_half_beats};
	assign lkv_req_v_off = lkv_req_cnt[5:0] - lkv_half_beats;
	assign dma_rd_req_valid = lq_need_req || lkv_need_req;
	assign dma_rd_ready = lq_active || (lkv_active && !lkv_pad_active);
	assign dma_rd_head = cur_head;
	assign dma_rd_tensor = (lq_need_req ? 2'd0 : (lkv_req_is_k ? 2'd1 : 2'd2));
	assign dma_rd_row = (lq_need_req ? {cur_q_blk, 6'd0} + {4'd0, lq_req_cnt[8:2]} : {lkv_tile_r, 3'd0} + (lkv_req_is_k ? {8'd0, lkv_req_cnt[4:2]} : {8'd0, lkv_req_v_off[4:2]}));
	assign dma_rd_slice = (lq_need_req ? lq_req_cnt[1:0] : (lkv_req_is_k ? lkv_req_cnt[1:0] : lkv_req_v_off[1:0]));
	reg [2:0] qkt_state;
	reg [3:0] qkt_sub_idx;
	reg [2:0] qkt_pre_cnt;
	reg [4:0] qkt_feed_step;
	reg [2:0] qkt_drain_row;
	reg [63:0] q_slice_a [0:7];
	reg [63:0] q_slice_b [0:7];
	reg [63:0] k_slice_a [0:7];
	reg [63:0] k_slice_b [0:7];
	reg [((pkg_params_ARRAY_SIZE * pkg_params_ARRAY_SIZE) * pkg_params_ACC_WIDTH) - 1:0] qkt_mat_lat;
	reg qkt_rd_en;
	reg [7:0] qkt_q_rd_addr;
	reg [4:0] qkt_k_rd_addr;
	wire qkt_s_wr_en;
	wire [5:0] qkt_s_wr_addr;
	wire [255:0] qkt_s_wr_data;
	wire [3:0] qkt_rows_in_sub;
	wire [6:0] qkt_rows_rem;
	wire [1:0] qkt_cur_slice;
	wire [2:0] qkt_cur_k;
	wire qkt_use_b;
	reg [1:0] qkt_next_slice;
	reg [2:0] qkt_next_r;
	reg qkt_prefetch_rd;
	reg qkt_prefetch_to_b;
	reg [2:0] qkt_wr_slot_q;
	reg qkt_wr_to_b_r;
	reg [2:0] qkt_wr_slot_r;
	reg qkt_preload_rd_r;
	assign qkt_rows_rem = cur_br_eff - {qkt_sub_idx[2:0], 3'd0};
	assign qkt_rows_in_sub = (qkt_rows_rem >= 7'd8 ? 4'd8 : qkt_rows_rem[3:0]);
	assign qkt_cur_slice = qkt_feed_step[4:3];
	assign qkt_cur_k = qkt_feed_step[2:0];
	assign qkt_use_b = qkt_cur_slice[0];
	wire [2:0] qkt_sub_lo;
	assign qkt_sub_lo = qkt_sub_idx[2:0];
	always @(*) begin
		if (_sv2v_0)
			;
		qkt_rd_en = 1'b0;
		qkt_q_rd_addr = 8'd0;
		qkt_k_rd_addr = 5'd0;
		qkt_prefetch_rd = 1'b0;
		qkt_prefetch_to_b = 1'b0;
		qkt_next_slice = 2'd0;
		qkt_next_r = 3'd0;
		if (qkt_state == 3'd1) begin
			qkt_rd_en = 1'b1;
			qkt_q_rd_addr = {qkt_sub_lo, qkt_pre_cnt, 2'd0};
			qkt_k_rd_addr = {qkt_pre_cnt, 2'd0};
		end
		else if (qkt_state == 3'd3) begin
			qkt_rd_en = 1'b1;
			qkt_prefetch_rd = 1'b1;
			qkt_prefetch_to_b = 1'b1;
			qkt_next_slice = 2'd1;
			qkt_next_r = 3'd0;
			qkt_q_rd_addr = {qkt_sub_lo, 5'h01};
			qkt_k_rd_addr = 5'h01;
		end
		else if ((qkt_state == 3'd4) && sa_in_ready) begin
			if ((qkt_cur_slice < 2'd3) && (qkt_cur_k < 3'd7)) begin
				qkt_rd_en = 1'b1;
				qkt_prefetch_rd = 1'b1;
				qkt_next_slice = qkt_cur_slice + 2'd1;
				qkt_next_r = qkt_cur_k + 3'd1;
				qkt_prefetch_to_b = (qkt_next_slice == 2'd1) || (qkt_next_slice == 2'd3);
				qkt_q_rd_addr = {qkt_sub_lo, qkt_next_r, qkt_next_slice};
				qkt_k_rd_addr = {qkt_next_r, qkt_next_slice};
			end
			else if ((qkt_cur_slice < 2'd2) && (qkt_cur_k == 3'd7)) begin
				qkt_rd_en = 1'b1;
				qkt_prefetch_rd = 1'b1;
				qkt_next_slice = qkt_cur_slice + 2'd2;
				qkt_next_r = 3'd0;
				qkt_prefetch_to_b = (qkt_next_slice == 2'd1) || (qkt_next_slice == 2'd3);
				qkt_q_rd_addr = {qkt_sub_lo, 3'd0, qkt_next_slice};
				qkt_k_rd_addr = {3'd0, qkt_next_slice};
			end
		end
	end
	assign qkt_s_wr_en = qkt_state == 3'd6;
	assign qkt_s_wr_addr = {qkt_sub_idx[2:0], qkt_drain_row};
	assign qkt_s_wr_data = qkt_mat_lat[qkt_drain_row * 256+:256];
	wire [(pkg_params_ARRAY_SIZE * pkg_params_DATA_WIDTH) - 1:0] qkt_a_vec;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_DATA_WIDTH) - 1:0] qkt_b_vec;
	genvar _gv_qr_1;
	generate
		for (_gv_qr_1 = 0; _gv_qr_1 < pkg_params_ARRAY_SIZE; _gv_qr_1 = _gv_qr_1 + 1) begin : gen_qkt_vec
			localparam qr = _gv_qr_1;
			wire [63:0] q_row_w;
			wire [63:0] k_row_w;
			assign q_row_w = (qkt_use_b ? q_slice_b[qr] : q_slice_a[qr]);
			assign k_row_w = (qkt_use_b ? k_slice_b[qr] : k_slice_a[qr]);
			assign qkt_a_vec[qr * 8+:8] = q_row_w[qkt_cur_k * 8+:8];
			assign qkt_b_vec[qr * 8+:8] = k_row_w[qkt_cur_k * 8+:8];
		end
	endgenerate
	integer qi;
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			qkt_state <= 3'd0;
			qkt_sub_idx <= 4'd0;
			qkt_pre_cnt <= 3'd0;
			qkt_feed_step <= 5'd0;
			qkt_drain_row <= 3'd0;
			qkt_mat_lat <= 1'sb0;
			qkt_wr_to_b_r <= 1'b0;
			qkt_wr_slot_q <= 3'd0;
			qkt_wr_slot_r <= 3'd0;
			qkt_preload_rd_r <= 1'b0;
			cmd_qkt_done <= 1'b0;
			for (qi = 0; qi < 8; qi = qi + 1)
				begin
					q_slice_a[qi] <= 64'd0;
					q_slice_b[qi] <= 64'd0;
					k_slice_a[qi] <= 64'd0;
					k_slice_b[qi] <= 64'd0;
				end
		end
		else begin
			cmd_qkt_done <= 1'b0;
			qkt_preload_rd_r <= qkt_state == 3'd1;
			qkt_wr_slot_q <= qkt_pre_cnt;
			if (qkt_preload_rd_r && q_rd_valid[q_bank_sel]) begin
				q_slice_a[qkt_wr_slot_q] <= q_rd_data[q_bank_sel];
				k_slice_a[qkt_wr_slot_q] <= k_rd_data[kv_bank_sel];
			end
			if (qkt_prefetch_rd) begin
				qkt_wr_to_b_r <= qkt_prefetch_to_b;
				qkt_wr_slot_r <= qkt_next_r;
			end
			if ((((qkt_state == 3'd4) || (qkt_state == 3'd5)) && q_rd_valid[q_bank_sel]) && !qkt_preload_rd_r) begin
				if (qkt_wr_to_b_r) begin
					q_slice_b[qkt_wr_slot_r] <= q_rd_data[q_bank_sel];
					k_slice_b[qkt_wr_slot_r] <= k_rd_data[kv_bank_sel];
				end
				else begin
					q_slice_a[qkt_wr_slot_r] <= q_rd_data[q_bank_sel];
					k_slice_a[qkt_wr_slot_r] <= k_rd_data[kv_bank_sel];
				end
			end
			case (qkt_state)
				3'd0:
					if (cmd_qkt_start) begin
						qkt_sub_idx <= 4'd0;
						qkt_pre_cnt <= 3'd0;
						qkt_state <= 3'd1;
					end
				3'd1:
					if (qkt_pre_cnt == 3'd7)
						qkt_state <= 3'd2;
					else
						qkt_pre_cnt <= qkt_pre_cnt + 3'd1;
				3'd2: qkt_state <= 3'd3;
				3'd3: begin
					qkt_feed_step <= 5'd0;
					qkt_state <= 3'd4;
				end
				3'd4:
					if (sa_in_ready) begin
						if (qkt_feed_step == 5'd31)
							qkt_state <= 3'd5;
						else
							qkt_feed_step <= qkt_feed_step + 5'd1;
					end
				3'd5:
					if (sa_done) begin
						qkt_mat_lat <= sa_c_mat_out;
						qkt_drain_row <= 3'd0;
						qkt_state <= 3'd6;
					end
				3'd6:
					if (({1'b0, qkt_drain_row} + 4'd1) >= qkt_rows_in_sub) begin
						if ((qkt_sub_idx + 4'd1) >= cur_n_sub) begin
							qkt_state <= 3'd0;
							cmd_qkt_done <= 1'b1;
						end
						else begin
							qkt_sub_idx <= qkt_sub_idx + 4'd1;
							qkt_pre_cnt <= 3'd0;
							qkt_state <= 3'd1;
						end
					end
					else
						qkt_drain_row <= qkt_drain_row + 3'd1;
				default: qkt_state <= 3'd0;
			endcase
		end
	reg [1:0] rqk_state;
	reg [6:0] rqk_row;
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			rqk_state <= 2'd0;
			rqk_row <= 7'd0;
			cmd_req_qk_done <= 1'b0;
		end
		else begin
			cmd_req_qk_done <= 1'b0;
			case (rqk_state)
				2'd0:
					if (cmd_req_qk_start) begin
						rqk_row <= 7'd0;
						rqk_state <= 2'd1;
					end
				2'd1: rqk_state <= 2'd2;
				2'd2: rqk_state <= 2'd3;
				2'd3:
					if (req_valid_out) begin
						if ((rqk_row + 7'd1) >= cur_br_eff) begin
							rqk_state <= 2'd0;
							cmd_req_qk_done <= 1'b1;
						end
						else begin
							rqk_row <= rqk_row + 7'd1;
							rqk_state <= 2'd1;
						end
					end
				default: rqk_state <= 2'd0;
			endcase
		end
	reg [1:0] smf_state;
	reg [6:0] smf_row;
	localparam signed [31:0] pkg_params_TILE_BR = 64;
	reg [15:0] alpha_buf [0:63];
	wire signed [12:0] smf_q_pos;
	wire [7:0] smf_mask_comb;
	assign smf_q_pos = cur_q_blk_pos + $signed({6'd0, smf_row});
	genvar _gv_mc_1;
	generate
		for (_gv_mc_1 = 0; _gv_mc_1 < pkg_params_TILE_BC; _gv_mc_1 = _gv_mc_1 + 1) begin : gen_sm_mask
			localparam mc = _gv_mc_1;
			wire [10:0] k_glob;
			wire signed [12:0] k_glob_s;
			assign k_glob = {cur_kv_tile, 3'd0} + mc[10:0];
			assign k_glob_s = $signed({2'd0, k_glob});
			assign smf_mask_comb[mc] = (k_glob < cfg_seq_len_kv) && (!cfg_causal || (k_glob_s <= smf_q_pos));
		end
	endgenerate
	assign sm_start = smf_state == 2'd2;
	assign sm_valid_mask = smf_mask_comb;
	assign sm_s_fp_flat = s_rd_data[s_bank_sel];
	assign sm_m_old = $signed(ml_rd_data[31:0]);
	assign sm_l_old = $signed(ml_rd_data[63:32]);
	integer ai;
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			smf_state <= 2'd0;
			smf_row <= 7'd0;
			cmd_sm_done <= 1'b0;
			for (ai = 0; ai < pkg_params_TILE_BR; ai = ai + 1)
				alpha_buf[ai] <= 1'sb0;
		end
		else begin
			cmd_sm_done <= 1'b0;
			case (smf_state)
				2'd0:
					if (cmd_sm_start) begin
						smf_row <= 7'd0;
						smf_state <= 2'd1;
					end
				2'd1: smf_state <= 2'd2;
				2'd2: smf_state <= 2'd3;
				2'd3:
					if (sm_done) begin
						alpha_buf[smf_row[5:0]] <= sm_alpha_fp;
						if ((smf_row + 7'd1) >= cur_br_eff) begin
							smf_state <= 2'd0;
							cmd_sm_done <= 1'b1;
						end
						else begin
							smf_row <= smf_row + 7'd1;
							smf_state <= 2'd1;
						end
					end
				default: smf_state <= 2'd0;
			endcase
		end
	reg [1:0] rsc_state;
	reg [8:0] rsc_idx;
	wire [8:0] rsc_total;
	assign rsc_total = {cur_br_eff, 2'd0};
	assign resc_start = rsc_state == 2'd2;
	assign resc_alpha_fp = alpha_buf[rsc_idx[7:2]];
	assign resc_o_in_flat = oacc_rd_data;
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			rsc_state <= 2'd0;
			rsc_idx <= 9'd0;
			cmd_resc_done <= 1'b0;
		end
		else begin
			cmd_resc_done <= 1'b0;
			case (rsc_state)
				2'd0:
					if (cmd_resc_start) begin
						rsc_idx <= 9'd0;
						rsc_state <= 2'd1;
					end
				2'd1: rsc_state <= 2'd2;
				2'd2: rsc_state <= 2'd3;
				2'd3:
					if (resc_done) begin
						if ((rsc_idx + 9'd1) >= rsc_total) begin
							rsc_state <= 2'd0;
							cmd_resc_done <= 1'b1;
						end
						else begin
							rsc_idx <= rsc_idx + 9'd1;
							rsc_state <= 2'd1;
						end
					end
				default: rsc_state <= 2'd0;
			endcase
		end
	reg [3:0] pv_state;
	reg [3:0] pv_sub_idx;
	reg [1:0] pv_cb_idx;
	reg [2:0] pv_p_cnt;
	reg [2:0] pv_p_wr_slot;
	reg pv_p_rd_r;
	reg [2:0] pv_k_step;
	reg [2:0] pv_acc_row;
	reg [127:0] pv_p_buf [0:7];
	reg [((pkg_params_ARRAY_SIZE * pkg_params_ARRAY_SIZE) * pkg_params_ACC_WIDTH) - 1:0] pv_lo_mat;
	reg [((pkg_params_ARRAY_SIZE * pkg_params_ARRAY_SIZE) * pkg_params_ACC_WIDTH) - 1:0] pv_hi_mat;
	wire [3:0] pv_rows_in_sub;
	wire [6:0] pv_rows_rem;
	assign pv_rows_rem = cur_br_eff - {pv_sub_idx[2:0], 3'd0};
	assign pv_rows_in_sub = (pv_rows_rem >= 7'd8 ? 4'd8 : pv_rows_rem[3:0]);
	wire [(pkg_params_ARRAY_SIZE * pkg_params_DATA_WIDTH) - 1:0] pv_a_vec_lo;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_DATA_WIDTH) - 1:0] pv_a_vec_hi;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_O_ACC_WIDTH) - 1:0] pv_tile_row_40;
	genvar _gv_pr_1;
	genvar _gv_pc_1;
	generate
		for (_gv_pr_1 = 0; _gv_pr_1 < pkg_params_ARRAY_SIZE; _gv_pr_1 = _gv_pr_1 + 1) begin : gen_pv_a
			localparam pr = _gv_pr_1;
			wire [15:0] p_elem;
			assign p_elem = pv_p_buf[pr][pv_k_step * 16+:16];
			assign pv_a_vec_lo[pr * 8+:8] = p_elem[7:0];
			assign pv_a_vec_hi[pr * 8+:8] = p_elem[15:8];
		end
		for (_gv_pc_1 = 0; _gv_pc_1 < pkg_params_ARRAY_SIZE; _gv_pc_1 = _gv_pc_1 + 1) begin : gen_pv_comb
			localparam pc = _gv_pc_1;
			wire signed [31:0] lo_w;
			wire signed [31:0] hi_w;
			wire signed [39:0] lo_40;
			wire signed [39:0] hi_40;
			assign lo_w = $signed(pv_lo_mat[((pv_acc_row * pkg_params_ARRAY_SIZE) + pc) * 32+:32]);
			assign hi_w = $signed(pv_hi_mat[((pv_acc_row * pkg_params_ARRAY_SIZE) + pc) * 32+:32]);
			assign lo_40 = {{8 {lo_w[31]}}, lo_w};
			assign hi_40 = {{8 {hi_w[31]}}, hi_w};
			assign pv_tile_row_40[pc * 40+:40] = (hi_40 <<< 8) + lo_40;
		end
	endgenerate
	assign accum_start = pv_state == 4'd10;
	assign accum_o_in_flat = oacc_rd_data;
	assign accum_pv_in_flat = pv_tile_row_40;
	integer pvi;
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			pv_state <= 4'd0;
			pv_sub_idx <= 4'd0;
			pv_cb_idx <= 2'd0;
			pv_p_cnt <= 3'd0;
			pv_p_wr_slot <= 3'd0;
			pv_p_rd_r <= 1'b0;
			pv_k_step <= 3'd0;
			pv_acc_row <= 3'd0;
			pv_lo_mat <= 1'sb0;
			pv_hi_mat <= 1'sb0;
			cmd_pv_done <= 1'b0;
			for (pvi = 0; pvi < 8; pvi = pvi + 1)
				pv_p_buf[pvi] <= 128'd0;
		end
		else begin
			cmd_pv_done <= 1'b0;
			pv_p_rd_r <= pv_state == 4'd1;
			pv_p_wr_slot <= pv_p_cnt;
			if (pv_p_rd_r && p_rd_valid)
				pv_p_buf[pv_p_wr_slot] <= p_rd_data;
			case (pv_state)
				4'd0:
					if (cmd_pv_start) begin
						pv_sub_idx <= 4'd0;
						pv_cb_idx <= 2'd0;
						pv_p_cnt <= 3'd0;
						pv_state <= 4'd1;
					end
				4'd1:
					if (pv_p_cnt == 3'd7)
						pv_state <= 4'd2;
					else
						pv_p_cnt <= pv_p_cnt + 3'd1;
				4'd2: pv_state <= 4'd3;
				4'd3: begin
					pv_k_step <= 3'd0;
					pv_state <= 4'd4;
				end
				4'd4:
					if (sa_in_ready) begin
						if (pv_k_step == 3'd7)
							pv_state <= 4'd5;
						else
							pv_k_step <= pv_k_step + 3'd1;
					end
				4'd5:
					if (sa_done) begin
						pv_lo_mat <= sa_c_mat_out;
						pv_state <= 4'd6;
					end
				4'd6: begin
					pv_k_step <= 3'd0;
					pv_state <= 4'd7;
				end
				4'd7:
					if (sa_in_ready) begin
						if (pv_k_step == 3'd7)
							pv_state <= 4'd8;
						else
							pv_k_step <= pv_k_step + 3'd1;
					end
				4'd8:
					if (sa_done) begin
						pv_hi_mat <= sa_c_mat_out;
						pv_acc_row <= 3'd0;
						pv_state <= 4'd9;
					end
				4'd9: pv_state <= 4'd10;
				4'd10: pv_state <= 4'd11;
				4'd11:
					if (accum_done) begin
						if (({1'b0, pv_acc_row} + 4'd1) >= pv_rows_in_sub) begin
							if (pv_cb_idx == 2'd3) begin
								if ((pv_sub_idx + 4'd1) >= cur_n_sub) begin
									pv_state <= 4'd0;
									cmd_pv_done <= 1'b1;
								end
								else begin
									pv_sub_idx <= pv_sub_idx + 4'd1;
									pv_cb_idx <= 2'd0;
									pv_p_cnt <= 3'd0;
									pv_state <= 4'd1;
								end
							end
							else begin
								pv_cb_idx <= pv_cb_idx + 2'd1;
								pv_state <= 4'd3;
							end
						end
						else begin
							pv_acc_row <= pv_acc_row + 3'd1;
							pv_state <= 4'd9;
						end
					end
				default: pv_state <= 4'd0;
			endcase
		end
	reg [2:0] fdv_state;
	reg [8:0] fdv_idx;
	wire [8:0] fdv_total;
	reg [2:0] fdv_lane;
	reg [319:0] fdv_oacc_r;
	reg signed [31:0] fdv_l_acc_r;
	reg [319:0] fdv_ofp_word_r;
	assign fdv_total = {cur_br_eff, 2'd0};
	assign div_start = fdv_state == 3'd3;
	assign div_o_acc = $signed(fdv_oacc_r[fdv_lane * 40+:40]);
	assign div_l_acc = fdv_l_acc_r;
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			fdv_state <= 3'd0;
			fdv_idx <= 9'd0;
			fdv_lane <= 3'd0;
			fdv_oacc_r <= 1'sb0;
			fdv_l_acc_r <= 32'sd0;
			fdv_ofp_word_r <= 1'sb0;
			cmd_div_done <= 1'b0;
		end
		else begin
			cmd_div_done <= 1'b0;
			case (fdv_state)
				3'd0:
					if (cmd_div_start) begin
						fdv_idx <= 9'd0;
						fdv_state <= 3'd1;
					end
				3'd1: fdv_state <= 3'd2;
				3'd2: begin
					fdv_oacc_r <= oacc_rd_data;
					fdv_l_acc_r <= $signed(ml_rd_data[63:32]);
					fdv_ofp_word_r <= 1'sb0;
					fdv_lane <= 3'd0;
					fdv_state <= 3'd3;
				end
				3'd3: fdv_state <= 3'd4;
				3'd4:
					if (div_done) begin
						fdv_ofp_word_r[fdv_lane * 40+:40] <= {{8 {div_o_fp[31]}}, div_o_fp};
						if (fdv_lane == 3'd7)
							fdv_state <= 3'd5;
						else begin
							fdv_lane <= fdv_lane + 3'd1;
							fdv_state <= 3'd3;
						end
					end
				3'd5:
					if ((fdv_idx + 9'd1) >= fdv_total) begin
						fdv_state <= 3'd0;
						cmd_div_done <= 1'b1;
					end
					else begin
						fdv_idx <= fdv_idx + 9'd1;
						fdv_state <= 3'd1;
					end
				default: fdv_state <= 3'd0;
			endcase
		end
	reg [1:0] rou_state;
	reg [8:0] rou_idx;
	wire [8:0] rou_total;
	assign rou_total = {cur_br_eff, 2'd0};
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			rou_state <= 2'd0;
			rou_idx <= 9'd0;
			cmd_req_out_done <= 1'b0;
		end
		else begin
			cmd_req_out_done <= 1'b0;
			case (rou_state)
				2'd0:
					if (cmd_req_out_start) begin
						rou_idx <= 9'd0;
						rou_state <= 2'd1;
					end
				2'd1: rou_state <= 2'd2;
				2'd2: rou_state <= 2'd3;
				2'd3:
					if (req_valid_out) begin
						if ((rou_idx + 9'd1) >= rou_total) begin
							rou_state <= 2'd0;
							cmd_req_out_done <= 1'b1;
						end
						else begin
							rou_idx <= rou_idx + 9'd1;
							rou_state <= 2'd1;
						end
					end
				default: rou_state <= 2'd0;
			endcase
		end
	reg [1:0] sto_state;
	reg [8:0] sto_idx;
	wire [8:0] sto_total;
	reg [63:0] sto_data_r;
	assign sto_total = {cur_br_eff, 2'd0};
	assign dma_wr_valid = sto_state == 2'd3;
	assign dma_wr_head = cur_head;
	assign dma_wr_row = {cur_q_blk, 6'd0} + {5'd0, sto_idx[7:2]};
	assign dma_wr_slice = sto_idx[1:0];
	assign dma_wr_data = sto_data_r;
	always @(posedge clk or negedge rst_n_sync)
		if (!rst_n_sync) begin
			sto_state <= 2'd0;
			sto_idx <= 9'd0;
			sto_data_r <= 64'd0;
			cmd_store_o_done <= 1'b0;
		end
		else begin
			cmd_store_o_done <= 1'b0;
			case (sto_state)
				2'd0:
					if (cmd_store_o_start) begin
						sto_idx <= 9'd0;
						sto_state <= 2'd1;
					end
				2'd1: sto_state <= 2'd2;
				2'd2: begin
					sto_data_r <= q_rd_data[q_bank_sel];
					sto_state <= 2'd3;
				end
				2'd3:
					if (dma_wr_ready) begin
						if ((sto_idx + 9'd1) >= sto_total) begin
							sto_state <= 2'd0;
							cmd_store_o_done <= 1'b1;
						end
						else begin
							sto_idx <= sto_idx + 9'd1;
							sto_state <= 2'd1;
						end
					end
				default: sto_state <= 2'd0;
			endcase
		end
	wire pv_feeding_lo;
	wire pv_feeding_hi;
	wire [(pkg_params_ARRAY_SIZE * pkg_params_ACC_WIDTH) - 1:0] rou_val_packed;
	wire [63:0] v_rd_data_active;
	wire [255:0] s_rd_data_scratch;
	wire [7:0] rou_idx_lo;
	wire [7:0] sto_idx_lo;
	wire [5:0] rqk_row_lo;
	wire [5:0] smf_row_lo;
	wire [2:0] pv_sub_lo;
	wire [5:0] fdv_row_lo;
	wire [7:0] fdv_idx_lo;
	wire [7:0] rsc_idx_lo;
	assign pv_feeding_lo = pv_state == 4'd4;
	assign pv_feeding_hi = pv_state == 4'd7;
	assign v_rd_data_active = (kv_bank_sel ? v_rd_data[1] : v_rd_data[0]);
	assign s_rd_data_scratch = (s_bank_sel ? s_rd_data[0] : s_rd_data[1]);
	assign rou_idx_lo = rou_idx[7:0];
	assign sto_idx_lo = sto_idx[7:0];
	assign rqk_row_lo = rqk_row[5:0];
	assign smf_row_lo = smf_row[5:0];
	assign pv_sub_lo = pv_sub_idx[2:0];
	assign fdv_row_lo = fdv_idx[7:2];
	assign fdv_idx_lo = fdv_idx[7:0];
	assign rsc_idx_lo = rsc_idx[7:0];
	always @(*) begin
		if (_sv2v_0)
			;
		sa_start = 1'b0;
		sa_clear_acc = 1'b1;
		sa_mode = 2'd0;
		sa_k_len = 7'd32;
		sa_in_valid = 1'b0;
		sa_a_vec = 1'sb0;
		sa_b_vec = 1'sb0;
		if (qkt_state == 3'd3) begin
			sa_start = 1'b1;
			sa_clear_acc = 1'b1;
			sa_mode = 2'd0;
			sa_k_len = 7'd32;
		end
		else if (qkt_state == 3'd4) begin
			sa_in_valid = 1'b1;
			sa_a_vec = qkt_a_vec;
			sa_b_vec = qkt_b_vec;
		end
		else if (pv_state == 4'd3) begin
			sa_start = 1'b1;
			sa_clear_acc = 1'b1;
			sa_mode = 2'd1;
			sa_k_len = 7'd8;
		end
		else if (pv_state == 4'd6) begin
			sa_start = 1'b1;
			sa_clear_acc = 1'b1;
			sa_mode = 2'd2;
			sa_k_len = 7'd8;
		end
		else if (pv_feeding_lo || pv_feeding_hi) begin
			sa_in_valid = 1'b1;
			sa_a_vec = (pv_feeding_lo ? pv_a_vec_lo : pv_a_vec_hi);
			sa_b_vec = v_rd_data_active;
		end
	end
	genvar _gv_ri_1;
	generate
		for (_gv_ri_1 = 0; _gv_ri_1 < pkg_params_ARRAY_SIZE; _gv_ri_1 = _gv_ri_1 + 1) begin : gen_rou_pack
			localparam ri = _gv_ri_1;
			assign rou_val_packed[ri * 32+:32] = oacc_rd_data[ri * 40+:32];
		end
	endgenerate
	always @(*) begin
		if (_sv2v_0)
			;
		req_valid_in = 1'b0;
		req_val_in = 1'sb0;
		req_m0 = lat_qk_m0;
		req_shift = lat_qk_shift;
		req_zp = 1'sb0;
		req_clip_en = 1'b0;
		if (rqk_state == 2'd2) begin
			req_valid_in = 1'b1;
			req_val_in = s_rd_data_scratch;
			req_m0 = lat_qk_m0;
			req_shift = lat_qk_shift;
			req_zp = 1'sb0;
			req_clip_en = 1'b0;
		end
		else if (rou_state == 2'd2) begin
			req_valid_in = 1'b1;
			req_val_in = rou_val_packed;
			req_m0 = lat_out_m0;
			req_shift = lat_out_shift;
			req_zp = lat_out_zp;
			req_clip_en = 1'b1;
		end
	end
	always @(*) begin
		if (_sv2v_0)
			;
		q_wr_en[0] = 1'b0;
		q_wr_addr[0] = 8'd0;
		q_wr_data[0] = 64'd0;
		q_wr_en[1] = 1'b0;
		q_wr_addr[1] = 8'd0;
		q_wr_data[1] = 64'd0;
		q_rd_en[0] = 1'b0;
		q_rd_addr[0] = 8'd0;
		q_rd_en[1] = 1'b0;
		q_rd_addr[1] = 8'd0;
		if (lq_wr_en) begin
			if (!q_bank_sel) begin
				q_wr_en[0] = 1'b1;
				q_wr_addr[0] = lq_wr_addr;
				q_wr_data[0] = lq_wr_data;
			end
			else begin
				q_wr_en[1] = 1'b1;
				q_wr_addr[1] = lq_wr_addr;
				q_wr_data[1] = lq_wr_data;
			end
		end
		else if ((rou_state == 2'd3) && req_valid_out) begin
			if (!q_bank_sel) begin
				q_wr_en[0] = 1'b1;
				q_wr_addr[0] = rou_idx_lo;
				q_wr_data[0] = req_out_int8;
			end
			else begin
				q_wr_en[1] = 1'b1;
				q_wr_addr[1] = rou_idx_lo;
				q_wr_data[1] = req_out_int8;
			end
		end
		if (qkt_rd_en) begin
			if (!q_bank_sel) begin
				q_rd_en[0] = 1'b1;
				q_rd_addr[0] = qkt_q_rd_addr;
			end
			else begin
				q_rd_en[1] = 1'b1;
				q_rd_addr[1] = qkt_q_rd_addr;
			end
		end
		else if (sto_state == 2'd1) begin
			if (!q_bank_sel) begin
				q_rd_en[0] = 1'b1;
				q_rd_addr[0] = sto_idx_lo;
			end
			else begin
				q_rd_en[1] = 1'b1;
				q_rd_addr[1] = sto_idx_lo;
			end
		end
	end
	reg pv_v_rd_en;
	reg [4:0] pv_v_rd_addr;
	always @(*) begin
		if (_sv2v_0)
			;
		pv_v_rd_en = 1'b0;
		pv_v_rd_addr = 5'd0;
		if ((pv_state == 4'd3) || (pv_state == 4'd6)) begin
			pv_v_rd_en = 1'b1;
			pv_v_rd_addr = {3'd0, pv_cb_idx};
		end
		else if ((((pv_state == 4'd4) || (pv_state == 4'd7)) && sa_in_ready) && (pv_k_step < 3'd7)) begin
			pv_v_rd_en = 1'b1;
			pv_v_rd_addr = {pv_k_step + 3'd1, pv_cb_idx};
		end
	end
	always @(*) begin
		if (_sv2v_0)
			;
		k_wr_en[0] = 1'b0;
		k_wr_addr[0] = 5'd0;
		k_wr_data[0] = 64'd0;
		k_wr_en[1] = 1'b0;
		k_wr_addr[1] = 5'd0;
		k_wr_data[1] = 64'd0;
		k_rd_en[0] = 1'b0;
		k_rd_addr[0] = 5'd0;
		k_rd_en[1] = 1'b0;
		k_rd_addr[1] = 5'd0;
		v_wr_en[0] = 1'b0;
		v_wr_addr[0] = 5'd0;
		v_wr_data[0] = 64'd0;
		v_wr_en[1] = 1'b0;
		v_wr_addr[1] = 5'd0;
		v_wr_data[1] = 64'd0;
		v_rd_en[0] = 1'b0;
		v_rd_addr[0] = 5'd0;
		v_rd_en[1] = 1'b0;
		v_rd_addr[1] = 5'd0;
		if (lkv_wr_k_en) begin
			if (!lkv_bank_r) begin
				k_wr_en[0] = 1'b1;
				k_wr_addr[0] = lkv_wr_k_addr;
				k_wr_data[0] = lkv_wr_k_data;
			end
			else begin
				k_wr_en[1] = 1'b1;
				k_wr_addr[1] = lkv_wr_k_addr;
				k_wr_data[1] = lkv_wr_k_data;
			end
		end
		if (lkv_wr_v_en) begin
			if (!lkv_bank_r) begin
				v_wr_en[0] = 1'b1;
				v_wr_addr[0] = lkv_wr_v_addr;
				v_wr_data[0] = lkv_wr_v_data;
			end
			else begin
				v_wr_en[1] = 1'b1;
				v_wr_addr[1] = lkv_wr_v_addr;
				v_wr_data[1] = lkv_wr_v_data;
			end
		end
		if (qkt_rd_en) begin
			if (!kv_bank_sel) begin
				k_rd_en[0] = 1'b1;
				k_rd_addr[0] = qkt_k_rd_addr;
			end
			else begin
				k_rd_en[1] = 1'b1;
				k_rd_addr[1] = qkt_k_rd_addr;
			end
		end
		if (pv_v_rd_en) begin
			if (!kv_bank_sel) begin
				v_rd_en[0] = 1'b1;
				v_rd_addr[0] = pv_v_rd_addr;
			end
			else begin
				v_rd_en[1] = 1'b1;
				v_rd_addr[1] = pv_v_rd_addr;
			end
		end
	end
	always @(*) begin
		if (_sv2v_0)
			;
		s_wr_en[0] = 1'b0;
		s_wr_addr[0] = 6'd0;
		s_wr_data[0] = 256'd0;
		s_wr_en[1] = 1'b0;
		s_wr_addr[1] = 6'd0;
		s_wr_data[1] = 256'd0;
		s_rd_en[0] = 1'b0;
		s_rd_addr[0] = 6'd0;
		s_rd_en[1] = 1'b0;
		s_rd_addr[1] = 6'd0;
		if (qkt_s_wr_en) begin
			if (s_bank_sel) begin
				s_wr_en[0] = 1'b1;
				s_wr_addr[0] = qkt_s_wr_addr;
				s_wr_data[0] = qkt_s_wr_data;
			end
			else begin
				s_wr_en[1] = 1'b1;
				s_wr_addr[1] = qkt_s_wr_addr;
				s_wr_data[1] = qkt_s_wr_data;
			end
		end
		else if ((rqk_state == 2'd3) && req_valid_out) begin
			if (!s_bank_sel) begin
				s_wr_en[0] = 1'b1;
				s_wr_addr[0] = rqk_row_lo;
				s_wr_data[0] = req_out_int32;
			end
			else begin
				s_wr_en[1] = 1'b1;
				s_wr_addr[1] = rqk_row_lo;
				s_wr_data[1] = req_out_int32;
			end
		end
		if (rqk_state == 2'd1) begin
			if (s_bank_sel) begin
				s_rd_en[0] = 1'b1;
				s_rd_addr[0] = rqk_row_lo;
			end
			else begin
				s_rd_en[1] = 1'b1;
				s_rd_addr[1] = rqk_row_lo;
			end
		end
		else if (smf_state == 2'd1) begin
			if (!s_bank_sel) begin
				s_rd_en[0] = 1'b1;
				s_rd_addr[0] = smf_row_lo;
			end
			else begin
				s_rd_en[1] = 1'b1;
				s_rd_addr[1] = smf_row_lo;
			end
		end
	end
	always @(*) begin
		if (_sv2v_0)
			;
		p_wr_en = (smf_state == 2'd3) && sm_done;
		p_wr_addr = smf_row_lo;
		p_wr_data = sm_p_fp_flat;
		p_rd_en = pv_state == 4'd1;
		p_rd_addr = {pv_sub_lo, pv_p_cnt};
	end
	localparam signed [31:0] pkg_params_NEG_INF_INT32 = 32'shc0000000;
	always @(*) begin
		if (_sv2v_0)
			;
		ml_wr_en = 1'b0;
		ml_wr_addr = 6'd0;
		ml_wr_data = 64'd0;
		ml_rd_en = 1'b0;
		ml_rd_addr = 6'd0;
		if (lq_ml_init_wr) begin
			ml_wr_en = 1'b1;
			ml_wr_addr = lq_ml_init_addr;
			ml_wr_data = {32'd0, pkg_params_NEG_INF_INT32};
		end
		else if ((smf_state == 2'd3) && sm_done) begin
			ml_wr_en = 1'b1;
			ml_wr_addr = smf_row_lo;
			ml_wr_data = {sm_l_new, sm_m_new};
		end
		if (smf_state == 2'd1) begin
			ml_rd_en = 1'b1;
			ml_rd_addr = smf_row_lo;
		end
		else if (fdv_state == 3'd1) begin
			ml_rd_en = 1'b1;
			ml_rd_addr = fdv_row_lo;
		end
	end
	always @(*) begin
		if (_sv2v_0)
			;
		oacc_wr_en = 1'b0;
		oacc_wr_addr = 8'd0;
		oacc_wr_data = 320'd0;
		oacc_rd_en = 1'b0;
		oacc_rd_addr = 8'd0;
		if (lq_oacc_init_wr) begin
			oacc_wr_en = 1'b1;
			oacc_wr_addr = lq_oacc_init_addr;
			oacc_wr_data = 320'd0;
		end
		else if ((rsc_state == 2'd3) && resc_done) begin
			oacc_wr_en = 1'b1;
			oacc_wr_addr = rsc_idx_lo;
			oacc_wr_data = resc_o_out_flat;
		end
		else if ((pv_state == 4'd11) && accum_done) begin
			oacc_wr_en = 1'b1;
			oacc_wr_addr = {pv_sub_lo, pv_acc_row, pv_cb_idx};
			oacc_wr_data = accum_o_out_flat;
		end
		else if (fdv_state == 3'd5) begin
			oacc_wr_en = 1'b1;
			oacc_wr_addr = fdv_idx_lo;
			oacc_wr_data = fdv_ofp_word_r;
		end
		if (rsc_state == 2'd1) begin
			oacc_rd_en = 1'b1;
			oacc_rd_addr = rsc_idx_lo;
		end
		else if (pv_state == 4'd9) begin
			oacc_rd_en = 1'b1;
			oacc_rd_addr = {pv_sub_lo, pv_acc_row, pv_cb_idx};
		end
		else if (fdv_state == 3'd1) begin
			oacc_rd_en = 1'b1;
			oacc_rd_addr = fdv_idx_lo;
		end
		else if (rou_state == 2'd1) begin
			oacc_rd_en = 1'b1;
			oacc_rd_addr = rou_idx_lo;
		end
	end
	initial _sv2v_0 = 0;
endmodule