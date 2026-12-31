// Online Softmax unit: 256x16b UQ1.15 exp LUT, row max/sum update,
// O_acc int40 rescaler/accumulator, and sequential bit-serial round_div_int64.
module softmax_unit #(
    parameter int O_LANES = pkg_params::ARRAY_SIZE
) (
    input  logic clk,
    input  logic rst_n,

    // 1. Per-row online Softmax update
    input  logic                                            sm_start,
    input  logic [pkg_params::TILE_BC-1:0]                  sm_valid_mask,
    input  logic [pkg_params::TILE_BC*pkg_params::ACC_WIDTH-1:0] s_fp_flat,
    input  logic signed [pkg_params::ACC_WIDTH-1:0]         m_old,
    input  logic signed [pkg_params::ACC_WIDTH-1:0]         l_old,
    output logic                                            sm_done,
    output logic signed [pkg_params::ACC_WIDTH-1:0]         m_new,
    output logic [pkg_params::EXP_OUT_BITS-1:0]             alpha_fp,
    output logic [pkg_params::TILE_BC*pkg_params::EXP_OUT_BITS-1:0] p_fp_flat,
    output logic signed [pkg_params::ACC_WIDTH-1:0]         l_new,

    // 2. Vector O_acc rescaling: round_shift(O_acc * alpha_fp, 15)
    input  logic                                            resc_start,
    input  logic [pkg_params::EXP_OUT_BITS-1:0]             resc_alpha_fp,
    input  logic [O_LANES*pkg_params::O_ACC_WIDTH-1:0]      o_acc_in_flat,
    output logic                                            resc_done,
    output logic [O_LANES*pkg_params::O_ACC_WIDTH-1:0]      o_acc_resc_flat,

    // 3. Vector O_acc accumulation: O_acc + PV_tile
    input  logic                                            accum_start,
    input  logic [O_LANES*pkg_params::O_ACC_WIDTH-1:0]      accum_o_in_flat,
    input  logic [O_LANES*pkg_params::O_ACC_WIDTH-1:0]      accum_pv_in_flat,
    output logic                                            accum_done,
    output logic [O_LANES*pkg_params::O_ACC_WIDTH-1:0]      o_acc_accum_flat,

    // 4. Sequential final integer division: round_div_int64(O_acc << 15, l_acc)
    input  logic                                            div_start,
    input  logic signed [pkg_params::O_ACC_WIDTH-1:0]       div_o_acc,
    input  logic signed [pkg_params::ACC_WIDTH-1:0]         div_l_acc,
    output logic                                            div_busy,
    output logic                                            div_done,
    output logic signed [pkg_params::ACC_WIDTH-1:0]         div_o_fp
);
    import pkg_params::*;

    // 256 x 16-bit UQ1.15 exp(delta) LUT synced from model/vectors/exp_lut.hex via scripts/sync_exp_lut.py
    function automatic logic [EXP_OUT_BITS-1:0] exp_lut_lookup(
        input logic [EXP_LUT_ADDR_W-1:0] idx
    );
        begin
            case (idx)
                8'd0: exp_lut_lookup = 16'h8000;
                8'd1: exp_lut_lookup = 16'h7C10;
                8'd2: exp_lut_lookup = 16'h783F;
                8'd3: exp_lut_lookup = 16'h748C;
                8'd4: exp_lut_lookup = 16'h70F6;
                8'd5: exp_lut_lookup = 16'h6D7C;
                8'd6: exp_lut_lookup = 16'h6A1E;
                8'd7: exp_lut_lookup = 16'h66DA;
                8'd8: exp_lut_lookup = 16'h63B0;
                8'd9: exp_lut_lookup = 16'h609F;
                8'd10: exp_lut_lookup = 16'h5DA6;
                8'd11: exp_lut_lookup = 16'h5AC4;
                8'd12: exp_lut_lookup = 16'h57F9;
                8'd13: exp_lut_lookup = 16'h5544;
                8'd14: exp_lut_lookup = 16'h52A5;
                8'd15: exp_lut_lookup = 16'h501A;
                8'd16: exp_lut_lookup = 16'h4DA3;
                8'd17: exp_lut_lookup = 16'h4B3F;
                8'd18: exp_lut_lookup = 16'h48EF;
                8'd19: exp_lut_lookup = 16'h46B0;
                8'd20: exp_lut_lookup = 16'h4483;
                8'd21: exp_lut_lookup = 16'h4268;
                8'd22: exp_lut_lookup = 16'h405D;
                8'd23: exp_lut_lookup = 16'h3E62;
                8'd24: exp_lut_lookup = 16'h3C77;
                8'd25: exp_lut_lookup = 16'h3A9A;
                8'd26: exp_lut_lookup = 16'h38CD;
                8'd27: exp_lut_lookup = 16'h370D;
                8'd28: exp_lut_lookup = 16'h355C;
                8'd29: exp_lut_lookup = 16'h33B7;
                8'd30: exp_lut_lookup = 16'h3220;
                8'd31: exp_lut_lookup = 16'h3095;
                8'd32: exp_lut_lookup = 16'h2F17;
                8'd33: exp_lut_lookup = 16'h2DA4;
                8'd34: exp_lut_lookup = 16'h2C3C;
                8'd35: exp_lut_lookup = 16'h2AE0;
                8'd36: exp_lut_lookup = 16'h298E;
                8'd37: exp_lut_lookup = 16'h2847;
                8'd38: exp_lut_lookup = 16'h270A;
                8'd39: exp_lut_lookup = 16'h25D6;
                8'd40: exp_lut_lookup = 16'h24AC;
                8'd41: exp_lut_lookup = 16'h238B;
                8'd42: exp_lut_lookup = 16'h2273;
                8'd43: exp_lut_lookup = 16'h2164;
                8'd44: exp_lut_lookup = 16'h205D;
                8'd45: exp_lut_lookup = 16'h1F5E;
                8'd46: exp_lut_lookup = 16'h1E67;
                8'd47: exp_lut_lookup = 16'h1D78;
                8'd48: exp_lut_lookup = 16'h1C90;
                8'd49: exp_lut_lookup = 16'h1BAF;
                8'd50: exp_lut_lookup = 16'h1AD5;
                8'd51: exp_lut_lookup = 16'h1A01;
                8'd52: exp_lut_lookup = 16'h1934;
                8'd53: exp_lut_lookup = 16'h186E;
                8'd54: exp_lut_lookup = 16'h17AD;
                8'd55: exp_lut_lookup = 16'h16F3;
                8'd56: exp_lut_lookup = 16'h163E;
                8'd57: exp_lut_lookup = 16'h158F;
                8'd58: exp_lut_lookup = 16'h14E5;
                8'd59: exp_lut_lookup = 16'h1441;
                8'd60: exp_lut_lookup = 16'h13A1;
                8'd61: exp_lut_lookup = 16'h1307;
                8'd62: exp_lut_lookup = 16'h1271;
                8'd63: exp_lut_lookup = 16'h11DF;
                8'd64: exp_lut_lookup = 16'h1153;
                8'd65: exp_lut_lookup = 16'h10CA;
                8'd66: exp_lut_lookup = 16'h1046;
                8'd67: exp_lut_lookup = 16'h0FC6;
                8'd68: exp_lut_lookup = 16'h0F4A;
                8'd69: exp_lut_lookup = 16'h0ED1;
                8'd70: exp_lut_lookup = 16'h0E5C;
                8'd71: exp_lut_lookup = 16'h0DEB;
                8'd72: exp_lut_lookup = 16'h0D7E;
                8'd73: exp_lut_lookup = 16'h0D13;
                8'd74: exp_lut_lookup = 16'h0CAC;
                8'd75: exp_lut_lookup = 16'h0C49;
                8'd76: exp_lut_lookup = 16'h0BE8;
                8'd77: exp_lut_lookup = 16'h0B8A;
                8'd78: exp_lut_lookup = 16'h0B2F;
                8'd79: exp_lut_lookup = 16'h0AD7;
                8'd80: exp_lut_lookup = 16'h0A82;
                8'd81: exp_lut_lookup = 16'h0A2F;
                8'd82: exp_lut_lookup = 16'h09DF;
                8'd83: exp_lut_lookup = 16'h0991;
                8'd84: exp_lut_lookup = 16'h0946;
                8'd85: exp_lut_lookup = 16'h08FD;
                8'd86: exp_lut_lookup = 16'h08B6;
                8'd87: exp_lut_lookup = 16'h0871;
                8'd88: exp_lut_lookup = 16'h082F;
                8'd89: exp_lut_lookup = 16'h07EE;
                8'd90: exp_lut_lookup = 16'h07B0;
                8'd91: exp_lut_lookup = 16'h0773;
                8'd92: exp_lut_lookup = 16'h0739;
                8'd93: exp_lut_lookup = 16'h0700;
                8'd94: exp_lut_lookup = 16'h06C9;
                8'd95: exp_lut_lookup = 16'h0693;
                8'd96: exp_lut_lookup = 16'h065F;
                8'd97: exp_lut_lookup = 16'h062D;
                8'd98: exp_lut_lookup = 16'h05FD;
                8'd99: exp_lut_lookup = 16'h05CD;
                8'd100: exp_lut_lookup = 16'h05A0;
                8'd101: exp_lut_lookup = 16'h0573;
                8'd102: exp_lut_lookup = 16'h0548;
                8'd103: exp_lut_lookup = 16'h051F;
                8'd104: exp_lut_lookup = 16'h04F7;
                8'd105: exp_lut_lookup = 16'h04CF;
                8'd106: exp_lut_lookup = 16'h04AA;
                8'd107: exp_lut_lookup = 16'h0485;
                8'd108: exp_lut_lookup = 16'h0461;
                8'd109: exp_lut_lookup = 16'h043F;
                8'd110: exp_lut_lookup = 16'h041D;
                8'd111: exp_lut_lookup = 16'h03FD;
                8'd112: exp_lut_lookup = 16'h03DE;
                8'd113: exp_lut_lookup = 16'h03BF;
                8'd114: exp_lut_lookup = 16'h03A2;
                8'd115: exp_lut_lookup = 16'h0385;
                8'd116: exp_lut_lookup = 16'h0369;
                8'd117: exp_lut_lookup = 16'h034E;
                8'd118: exp_lut_lookup = 16'h0334;
                8'd119: exp_lut_lookup = 16'h031B;
                8'd120: exp_lut_lookup = 16'h0303;
                8'd121: exp_lut_lookup = 16'h02EB;
                8'd122: exp_lut_lookup = 16'h02D4;
                8'd123: exp_lut_lookup = 16'h02BE;
                8'd124: exp_lut_lookup = 16'h02A8;
                8'd125: exp_lut_lookup = 16'h0293;
                8'd126: exp_lut_lookup = 16'h027F;
                8'd127: exp_lut_lookup = 16'h026B;
                8'd128: exp_lut_lookup = 16'h0258;
                8'd129: exp_lut_lookup = 16'h0246;
                8'd130: exp_lut_lookup = 16'h0234;
                8'd131: exp_lut_lookup = 16'h0222;
                8'd132: exp_lut_lookup = 16'h0212;
                8'd133: exp_lut_lookup = 16'h0201;
                8'd134: exp_lut_lookup = 16'h01F2;
                8'd135: exp_lut_lookup = 16'h01E2;
                8'd136: exp_lut_lookup = 16'h01D3;
                8'd137: exp_lut_lookup = 16'h01C5;
                8'd138: exp_lut_lookup = 16'h01B7;
                8'd139: exp_lut_lookup = 16'h01AA;
                8'd140: exp_lut_lookup = 16'h019C;
                8'd141: exp_lut_lookup = 16'h0190;
                8'd142: exp_lut_lookup = 16'h0183;
                8'd143: exp_lut_lookup = 16'h0178;
                8'd144: exp_lut_lookup = 16'h016C;
                8'd145: exp_lut_lookup = 16'h0161;
                8'd146: exp_lut_lookup = 16'h0156;
                8'd147: exp_lut_lookup = 16'h014B;
                8'd148: exp_lut_lookup = 16'h0141;
                8'd149: exp_lut_lookup = 16'h0137;
                8'd150: exp_lut_lookup = 16'h012E;
                8'd151: exp_lut_lookup = 16'h0124;
                8'd152: exp_lut_lookup = 16'h011B;
                8'd153: exp_lut_lookup = 16'h0113;
                8'd154: exp_lut_lookup = 16'h010A;
                8'd155: exp_lut_lookup = 16'h0102;
                8'd156: exp_lut_lookup = 16'h00FA;
                8'd157: exp_lut_lookup = 16'h00F2;
                8'd158: exp_lut_lookup = 16'h00EB;
                8'd159: exp_lut_lookup = 16'h00E4;
                8'd160: exp_lut_lookup = 16'h00DD;
                8'd161: exp_lut_lookup = 16'h00D6;
                8'd162: exp_lut_lookup = 16'h00CF;
                8'd163: exp_lut_lookup = 16'h00C9;
                8'd164: exp_lut_lookup = 16'h00C3;
                8'd165: exp_lut_lookup = 16'h00BD;
                8'd166: exp_lut_lookup = 16'h00B7;
                8'd167: exp_lut_lookup = 16'h00B1;
                8'd168: exp_lut_lookup = 16'h00AC;
                8'd169: exp_lut_lookup = 16'h00A7;
                8'd170: exp_lut_lookup = 16'h00A2;
                8'd171: exp_lut_lookup = 16'h009D;
                8'd172: exp_lut_lookup = 16'h0098;
                8'd173: exp_lut_lookup = 16'h0093;
                8'd174: exp_lut_lookup = 16'h008F;
                8'd175: exp_lut_lookup = 16'h008A;
                8'd176: exp_lut_lookup = 16'h0086;
                8'd177: exp_lut_lookup = 16'h0082;
                8'd178: exp_lut_lookup = 16'h007E;
                8'd179: exp_lut_lookup = 16'h007A;
                8'd180: exp_lut_lookup = 16'h0076;
                8'd181: exp_lut_lookup = 16'h0073;
                8'd182: exp_lut_lookup = 16'h006F;
                8'd183: exp_lut_lookup = 16'h006C;
                8'd184: exp_lut_lookup = 16'h0068;
                8'd185: exp_lut_lookup = 16'h0065;
                8'd186: exp_lut_lookup = 16'h0062;
                8'd187: exp_lut_lookup = 16'h005F;
                8'd188: exp_lut_lookup = 16'h005C;
                8'd189: exp_lut_lookup = 16'h0059;
                8'd190: exp_lut_lookup = 16'h0056;
                8'd191: exp_lut_lookup = 16'h0054;
                8'd192: exp_lut_lookup = 16'h0051;
                8'd193: exp_lut_lookup = 16'h004F;
                8'd194: exp_lut_lookup = 16'h004C;
                8'd195: exp_lut_lookup = 16'h004A;
                8'd196: exp_lut_lookup = 16'h0048;
                8'd197: exp_lut_lookup = 16'h0045;
                8'd198: exp_lut_lookup = 16'h0043;
                8'd199: exp_lut_lookup = 16'h0041;
                8'd200: exp_lut_lookup = 16'h003F;
                8'd201: exp_lut_lookup = 16'h003D;
                8'd202: exp_lut_lookup = 16'h003B;
                8'd203: exp_lut_lookup = 16'h003A;
                8'd204: exp_lut_lookup = 16'h0038;
                8'd205: exp_lut_lookup = 16'h0036;
                8'd206: exp_lut_lookup = 16'h0034;
                8'd207: exp_lut_lookup = 16'h0033;
                8'd208: exp_lut_lookup = 16'h0031;
                8'd209: exp_lut_lookup = 16'h0030;
                8'd210: exp_lut_lookup = 16'h002E;
                8'd211: exp_lut_lookup = 16'h002D;
                8'd212: exp_lut_lookup = 16'h002B;
                8'd213: exp_lut_lookup = 16'h002A;
                8'd214: exp_lut_lookup = 16'h0029;
                8'd215: exp_lut_lookup = 16'h0028;
                8'd216: exp_lut_lookup = 16'h0026;
                8'd217: exp_lut_lookup = 16'h0025;
                8'd218: exp_lut_lookup = 16'h0024;
                8'd219: exp_lut_lookup = 16'h0023;
                8'd220: exp_lut_lookup = 16'h0022;
                8'd221: exp_lut_lookup = 16'h0021;
                8'd222: exp_lut_lookup = 16'h0020;
                8'd223: exp_lut_lookup = 16'h001F;
                8'd224: exp_lut_lookup = 16'h001E;
                8'd225: exp_lut_lookup = 16'h001D;
                8'd226: exp_lut_lookup = 16'h001C;
                8'd227: exp_lut_lookup = 16'h001B;
                8'd228: exp_lut_lookup = 16'h001A;
                8'd229: exp_lut_lookup = 16'h001A;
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
                8'd246: exp_lut_lookup = 16'h000F;
                8'd247: exp_lut_lookup = 16'h000F;
                8'd248: exp_lut_lookup = 16'h000E;
                8'd249: exp_lut_lookup = 16'h000E;
                8'd250: exp_lut_lookup = 16'h000D;
                8'd251: exp_lut_lookup = 16'h000D;
                8'd252: exp_lut_lookup = 16'h000C;
                8'd253: exp_lut_lookup = 16'h000C;
                8'd254: exp_lut_lookup = 16'h000C;
                8'd255: exp_lut_lookup = 16'h000B;
                default: exp_lut_lookup = 16'h0000;
            endcase
        end
    endfunction

    function automatic logic signed [63:0] round_shift_15(
        input logic signed [63:0] x
    );
        localparam logic signed [63:0] HALF_15 = 64'sd1 <<< (EXP_OUT_FRAC - 1);
        begin
            round_shift_15 = $signed(x + HALF_15) >>> EXP_OUT_FRAC;
        end
    endfunction

    // -------------------------------------------------------------------------
    // 1. Row Softmax update (3-cycle pipeline: max tree -> delta/LUT -> l_acc rescale + sum)
    // -------------------------------------------------------------------------
    logic signed [ACC_WIDTH-1:0]   s_eff       [0:TILE_BC-1];
    logic                          lane_masked [0:TILE_BC-1];
    logic signed [ACC_WIDTH-1:0]   m_01, m_23, m_45, m_67, m_03, m_47, m_tile, m_new_comb;

    logic                          m_old_neginf;
    logic                          m_new_neginf;

    // Stage 0 -> Stage 1 registers (break mask/max-tree -> delta/exp_lut critical path)
    logic                          sm_stage0;
    logic signed [ACC_WIDTH-1:0]   m_old_r;
    logic signed [ACC_WIDTH-1:0]   l_old_r;
    logic                          m_old_neginf_r;
    logic                          m_new_neginf_r;
    logic signed [ACC_WIDTH-1:0]   s_eff_r       [0:TILE_BC-1];
    logic                          lane_masked_r [0:TILE_BC-1];

    logic signed [DELTA_WIDTH-1:0] m_old_ext_r;
    logic signed [DELTA_WIDTH-1:0] m_new_ext_r;
    logic signed [DELTA_WIDTH-1:0] alpha_delta;
    logic signed [DELTA_WIDTH-1:0] alpha_neg_delta;
    logic [EXP_LUT_ADDR_W-1:0]     alpha_idx;
    logic                          alpha_oob;

    logic [EXP_LUT_ADDR_W-1:0]     p_idx       [0:TILE_BC-1];
    logic                          p_oob       [0:TILE_BC-1];

    genvar c;
    generate
        for (c = 0; c < TILE_BC; c = c + 1) begin : gen_sm_in
            logic signed [ACC_WIDTH-1:0]   s_raw;
            logic                          is_msk;
            logic signed [DELTA_WIDTH-1:0] s_ext_r;
            logic signed [DELTA_WIDTH-1:0] p_delta;
            logic signed [DELTA_WIDTH-1:0] p_neg;

            // Stage 0: mask check & effective score selection
            assign s_raw          = $signed(s_fp_flat[c*ACC_WIDTH +: ACC_WIDTH]);
            assign is_msk         = (~sm_valid_mask[c]) || (s_raw == NEG_INF_INT32);
            assign lane_masked[c] = is_msk;
            assign s_eff[c]       = is_msk ? NEG_INF_INT32 : s_raw;

            // Stage 1: delta & exp_lut index from registered max/scores
            assign s_ext_r        = {{(DELTA_WIDTH-ACC_WIDTH){s_eff_r[c][ACC_WIDTH-1]}}, s_eff_r[c]};
            assign p_delta        = s_ext_r - m_new_ext_r;
            assign p_neg          = -p_delta;
            assign p_oob[c]       = lane_masked_r[c] || m_new_neginf_r || (p_delta <= EXP_CUTOFF_DELTA);
            assign p_idx[c]       = p_neg[EXP_LUT_ADDR_W-1:0];
        end
    endgenerate

    assign m_01       = (s_eff[0] > s_eff[1]) ? s_eff[0] : s_eff[1];
    assign m_23       = (s_eff[2] > s_eff[3]) ? s_eff[2] : s_eff[3];
    assign m_45       = (s_eff[4] > s_eff[5]) ? s_eff[4] : s_eff[5];
    assign m_67       = (s_eff[6] > s_eff[7]) ? s_eff[6] : s_eff[7];
    assign m_03       = (m_01 > m_23) ? m_01 : m_23;
    assign m_47       = (m_45 > m_67) ? m_45 : m_67;
    assign m_tile     = (m_03 > m_47) ? m_03 : m_47;
    assign m_new_comb = (m_tile > m_old) ? m_tile : m_old;

    assign m_old_neginf    = (m_old == NEG_INF_INT32);
    assign m_new_neginf    = (m_new_comb == NEG_INF_INT32);

    assign m_old_ext_r     = {{(DELTA_WIDTH-ACC_WIDTH){m_old_r[ACC_WIDTH-1]}}, m_old_r};
    assign m_new_ext_r     = {{(DELTA_WIDTH-ACC_WIDTH){m_new[ACC_WIDTH-1]}}, m_new};
    assign alpha_delta     = m_old_ext_r - m_new_ext_r;
    assign alpha_neg_delta = -alpha_delta;
    assign alpha_oob       = m_old_neginf_r || (alpha_delta <= EXP_CUTOFF_DELTA);
    assign alpha_idx       = alpha_neg_delta[EXP_LUT_ADDR_W-1:0];

    logic                          sm_stage1;
    logic [EXP_OUT_BITS-1:0]       p_lane_r [0:TILE_BC-1];

    logic signed [63:0] l_old_64;
    logic signed [63:0] alpha_64;
    logic signed [63:0] l_scaled_64;
    logic [19:0]        p_sum_20;
    logic signed [ACC_WIDTH-1:0] l_scaled_32;
    logic signed [ACC_WIDTH-1:0] p_sum_32;

    assign l_old_64    = {{(64-ACC_WIDTH){l_old_r[ACC_WIDTH-1]}}, l_old_r};
    assign alpha_64    = $signed({{(64-EXP_OUT_BITS){1'b0}}, alpha_fp});
    assign l_scaled_64 = round_shift_15(l_old_64 * alpha_64);
    assign l_scaled_32 = l_scaled_64[ACC_WIDTH-1:0];
    assign p_sum_20    = {4'd0, p_lane_r[0]} + {4'd0, p_lane_r[1]}
                       + {4'd0, p_lane_r[2]} + {4'd0, p_lane_r[3]}
                       + {4'd0, p_lane_r[4]} + {4'd0, p_lane_r[5]}
                       + {4'd0, p_lane_r[6]} + {4'd0, p_lane_r[7]};
    assign p_sum_32    = $signed({12'd0, p_sum_20});

    generate
        for (c = 0; c < TILE_BC; c = c + 1) begin : gen_sm_out
            assign p_fp_flat[c*EXP_OUT_BITS +: EXP_OUT_BITS] = p_lane_r[c];
        end
    endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sm_stage0      <= 1'b0;
            sm_stage1      <= 1'b0;
            sm_done        <= 1'b0;
            m_new          <= '0;
            m_old_r        <= '0;
            m_old_neginf_r <= 1'b0;
            m_new_neginf_r <= 1'b0;
            alpha_fp       <= '0;
            l_old_r        <= '0;
            l_new          <= '0;
            for (int k = 0; k < TILE_BC; k++) begin
                s_eff_r[k]       <= '0;
                lane_masked_r[k] <= 1'b0;
                p_lane_r[k]      <= '0;
            end
        end else begin
            sm_done <= 1'b0;

            if (sm_start) begin
                sm_stage0      <= 1'b1;
                sm_stage1      <= 1'b0;
                m_new          <= m_new_comb;
                m_old_r        <= m_old;
                l_old_r        <= l_old;
                m_old_neginf_r <= m_old_neginf;
                m_new_neginf_r <= m_new_neginf;
                for (int k = 0; k < TILE_BC; k++) begin
                    s_eff_r[k]       <= s_eff[k];
                    lane_masked_r[k] <= lane_masked[k];
                end
            end else if (sm_stage0) begin
                sm_stage0 <= 1'b0;
                sm_stage1 <= 1'b1;
                alpha_fp  <= alpha_oob ? '0 : exp_lut_lookup(alpha_idx);
                for (int k = 0; k < TILE_BC; k++) begin
                    p_lane_r[k] <= p_oob[k] ? '0 : exp_lut_lookup(p_idx[k]);
                end
            end else if (sm_stage1) begin
                sm_stage1 <= 1'b0;
                sm_done   <= 1'b1;
                l_new     <= l_scaled_32 + p_sum_32;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 2 & 3. Vector O_acc rescale and accumulation (1-cycle registered)
    // -------------------------------------------------------------------------
    logic [O_LANES*O_ACC_WIDTH-1:0] next_o_resc;
    logic [O_LANES*O_ACC_WIDTH-1:0] next_o_accum;
    logic signed [63:0]             resc_alpha_64;

    assign resc_alpha_64 = $signed({{(64-EXP_OUT_BITS){1'b0}}, resc_alpha_fp});

    genvar j;
    generate
        for (j = 0; j < O_LANES; j = j + 1) begin : gen_o_lane
            logic signed [O_ACC_WIDTH-1:0] o_in;
            logic signed [63:0]            o_in_64;
            logic signed [63:0]            o_resc_64;

            logic signed [O_ACC_WIDTH-1:0] acc_o_in;
            logic signed [O_ACC_WIDTH-1:0] acc_pv_in;
            logic signed [O_ACC_WIDTH-1:0] acc_sum;

            assign o_in      = $signed(o_acc_in_flat[j*O_ACC_WIDTH +: O_ACC_WIDTH]);
            assign o_in_64   = {{(64-O_ACC_WIDTH){o_in[O_ACC_WIDTH-1]}}, o_in};
            assign o_resc_64 = round_shift_15(o_in_64 * resc_alpha_64);
            assign next_o_resc[j*O_ACC_WIDTH +: O_ACC_WIDTH] = o_resc_64[O_ACC_WIDTH-1:0];

            assign acc_o_in  = $signed(accum_o_in_flat[j*O_ACC_WIDTH +: O_ACC_WIDTH]);
            assign acc_pv_in = $signed(accum_pv_in_flat[j*O_ACC_WIDTH +: O_ACC_WIDTH]);
            assign acc_sum   = acc_o_in + acc_pv_in;
            assign next_o_accum[j*O_ACC_WIDTH +: O_ACC_WIDTH] = acc_sum;
        end
    endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            resc_done        <= 1'b0;
            o_acc_resc_flat  <= '0;
            accum_done       <= 1'b0;
            o_acc_accum_flat <= '0;
        end else begin
            resc_done  <= resc_start;
            accum_done <= accum_start;
            if (resc_start) begin
                o_acc_resc_flat <= next_o_resc;
            end
            if (accum_start) begin
                o_acc_accum_flat <= next_o_accum;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 4. Sequential 56-step restoring divider: round_div_int64(O_acc << 15, l_acc)
    // -------------------------------------------------------------------------
    logic                    div_o_neg;
    logic [O_ACC_WIDTH-1:0]  div_o_abs;
    logic [54:0]             div_num_abs;
    logic [30:0]             div_half_den;
    logic [55:0]             div_dividend_init;
    logic                    div_l_nonpos;
    logic                    div_o_zero;
    logic [30:0]             div_l_pos;

    assign div_o_neg         = div_o_acc[O_ACC_WIDTH-1];
    assign div_o_abs         = div_o_neg ? $unsigned(-div_o_acc) : $unsigned(div_o_acc);
    assign div_num_abs       = {div_o_abs, {EXP_OUT_FRAC{1'b0}}};
    assign div_l_nonpos      = (div_l_acc <= 32'sd0);
    assign div_o_zero        = (div_o_acc == 40'sd0);
    assign div_l_pos         = div_l_acc[30:0];
    assign div_half_den      = {1'b0, div_l_pos[30:1]};
    assign div_dividend_init = {1'b0, div_num_abs} + {25'd0, div_half_den};

    logic        div_sign_r;
    logic [30:0] div_den_r;
    logic [55:0] div_shift_r;
    logic [31:0] div_rem_r;
    logic [55:0] div_quot_r;
    logic [5:0]  div_cnt_r;

    logic [31:0] div_rem_next;
    logic [31:0] div_den_ext;
    logic        div_ge;
    logic [31:0] div_rem_sub;
    logic [55:0] div_shift_next;
    logic [55:0] div_quot_next;
    logic signed [ACC_WIDTH-1:0] div_quot_signed;

    assign div_rem_next    = {div_rem_r[30:0], div_shift_r[55]};
    assign div_den_ext     = {1'b0, div_den_r};
    assign div_ge          = (div_rem_next >= div_den_ext);
    assign div_rem_sub     = div_ge ? (div_rem_next - div_den_ext) : div_rem_next;
    assign div_shift_next  = {div_shift_r[54:0], 1'b0};
    assign div_quot_next   = {div_quot_r[54:0], div_ge};
    assign div_quot_signed = div_sign_r ? -$signed(div_quot_r[ACC_WIDTH-1:0]) : $signed(div_quot_r[ACC_WIDTH-1:0]);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            div_busy    <= 1'b0;
            div_done    <= 1'b0;
            div_o_fp    <= '0;
            div_sign_r  <= 1'b0;
            div_den_r   <= '0;
            div_shift_r <= '0;
            div_rem_r   <= '0;
            div_quot_r  <= '0;
            div_cnt_r   <= '0;
        end else begin
            div_done <= 1'b0;

            if (div_start) begin
                if (div_l_nonpos || div_o_zero) begin
                    div_busy <= 1'b0;
                    div_done <= 1'b1;
                    div_o_fp <= '0;
                end else begin
                    div_busy    <= 1'b1;
                    div_sign_r  <= div_o_neg;
                    div_den_r   <= div_l_pos;
                    div_shift_r <= div_dividend_init;
                    div_rem_r   <= '0;
                    div_quot_r  <= '0;
                    div_cnt_r   <= 6'd56;
                end
            end else if (div_busy) begin
                if (div_cnt_r != 6'd0) begin
                    div_rem_r   <= div_rem_sub;
                    div_quot_r  <= div_quot_next;
                    div_shift_r <= div_shift_next;
                    div_cnt_r   <= div_cnt_r - 6'd1;
                end else begin
                    div_busy <= 1'b0;
                    div_done <= 1'b1;
                    div_o_fp <= div_quot_signed;
                end
            end
        end
    end

endmodule : softmax_unit
