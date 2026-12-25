// =============================================================================
// bci_ternary_core.v
// 100% Multiplier-Free & Hardware-Divider-Free 1.58-Bit Ternary BCI Implant Core
// Target: DANDI:000954 Human Intracortical M1 (176-ch) -> 7-DoF Prosthetic Vel
// Architecture:
//   - Single-clock synchronous deterministic FSM (58,993 cycles/bin, 0 jitter)
//   - Minimum real-time clock @ 50 Hz (20 ms bin): 2.9497 MHz (<= 4.0 MHz Tier-1)
//   - ZERO `$mul` cells:
//       * 117,632 ternary weights (W in {-1, 0, +1}) via 4-trit/cycle mux-adder tree
//       * Scalar Q15 layer scales & GRU gate products via shared 16-cycle shift-add serial unit
//       * Constant 3x/5x MAD thresholds via shift-add ((x<<1)+x, (x<<2)+x)
//       * Piecewise-linear Q15 sigmoid/tanh via shift/add/mux
//   - ZERO `$div` cells:
//       * Q16 L1-MAD normalizer (dq8 << 12) / den8 via 15-step restoring shift-subtract divider
//   - Clean external single-port SRAM/ROM macro interfaces (34.48 KiB total memory)
// =============================================================================

`timescale 1ns/1ps

module bci_ternary_core #(
    parameter C_CH  = 176,
    parameter H_DIM = 128,
    parameter OUT_D = 7,
    // Fixed Q15 layer scales from ternary_real_model_data.rs
    parameter [15:0] S_WX_Z = 16'd2669,
    parameter [15:0] S_WX_R = 16'd3225,
    parameter [15:0] S_WX_N = 16'd2301,
    parameter [15:0] S_UH_Z = 16'd3518,
    parameter [15:0] S_UH_R = 16'd3852,
    parameter [15:0] S_UH_N = 16'd3123,
    parameter [15:0] S_WO   = 16'd2942,
    parameter signed [31:0] MAD_FLOOR_Q16 = 32'sd3932
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire        skip_norm,       // 1 = calib warmup (use preloaded x_q12, skip NORM_CH)
    output reg         busy,
    output reg         done,

    // Channel input spike stream (sampled at NORM_CH fetch)
    output wire [7:0]  spk_rd_addr,
    input  wire [7:0]  spk_rd_data,

    // Single-port 32-bit packed ternary Weight ROM (7,352 words = 29,408 bytes)
    output reg         rom_en,
    output reg  [12:0] rom_addr,
    input  wire [31:0] rom_rdata,

    // Bias ROM (391 x 16-bit signed: 0..127 BZ, 128..255 BR, 256..383 BN, 384..390 BO)
    output reg  [8:0]  bias_addr,
    input  wire signed [15:0] bias_rdata,

    // Channel normalizer state SRAM macro interface (176 channels)
    output reg  [7:0]  ch_addr,
    input  wire signed [31:0] ch_init_mu_rd,
    input  wire signed [31:0] ch_init_mad_rd,
    input  wire        ch_alive0_rd,
    input  wire        ch_was_active0_rd,
    input  wire signed [31:0] ch_mu_rd,
    input  wire signed [31:0] ch_mad_rd,
    input  wire signed [31:0] ch_mad_fast_rd,
    input  wire [15:0] ch_zero_run_rd,
    output reg         ch_we,
    output reg  signed [31:0] ch_mu_wr,
    output reg  signed [31:0] ch_mad_wr,
    output reg  signed [31:0] ch_mad_fast_wr,
    output reg  [15:0] ch_zero_run_wr,

    // Activation vector x_q12 SRAM (176 x 16-bit; write 1 elem, read 4 elems = 64-bit)
    output reg         x_we,
    output reg  [7:0]  x_waddr,
    output reg  signed [15:0] x_wdata,
    output wire [5:0]  x_raddr4,        // 0..43
    input  wire [63:0] x_rdata4,

    // Hidden state h double-bank SRAM (128 x 16-bit x 2 banks; read 4 elems or 1 elem)
    output reg         h_bank_sel,      // active read bank (0 or 1); write goes to ~h_bank_sel
    output wire [4:0]  h_raddr4,        // 0..31 (4 x 16-bit = 64-bit)
    input  wire [63:0] h_rdata4,
    output wire [6:0]  h_elem_raddr,    // 0..127
    input  wire signed [15:0] h_elem_rdata,
    output reg         h_we,
    output reg  [6:0]  h_waddr,
    output reg  signed [15:0] h_wdata,

    // 7-DoF Q12 output stream
    output reg         out_valid,
    output reg  [2:0]  out_idx,
    output reg  signed [31:0] out_data
);

    // =========================================================================
    // Helper Functions (100% multiplier-free & divider-free)
    // =========================================================================
    function signed [31:0] sym_shr;
        input signed [31:0] v;
        input [3:0] k;
        begin
            if (v[31])
                sym_shr = -((-v) >> k);
            else
                sym_shr = v >> k;
        end
    endfunction

    function signed [15:0] clamp_q12;
        input signed [31:0] v;
        begin
            if (v > 32'sd16384)       clamp_q12 = 16'sd16384;
            else if (v < -32'sd16384) clamp_q12 = -16'sd16384;
            else                      clamp_q12 = v[15:0];
        end
    endfunction

    function [15:0] sigmoid_q15;
        input signed [31:0] x_q12;
        reg signed [31:0] ax;
        reg [15:0] pos;
        begin
            ax = x_q12[31] ? (-x_q12) : x_q12;
            if (ax < 32'sd4096)
                pos = 16'd16384 + (ax[14:0] << 1);
            else if (ax < 32'sd10240)
                pos = 16'd24576 + (ax[14:0] - 16'd4096);
            else if (ax < 32'sd18432)
                pos = 16'd30720 + ((ax[14:0] - 16'd10240) >> 2);
            else
                pos = 16'd32767;
            sigmoid_q15 = x_q12[31] ? (16'd32768 - pos) : pos;
        end
    endfunction

    function signed [16:0] tanh_q15;
        input signed [31:0] x_q12;
        reg signed [31:0] xc;
        reg [15:0] s;
        reg signed [31:0] y;
        begin
            if (x_q12 > 32'sd18432)       xc = 32'sd18432;
            else if (x_q12 < -32'sd18432) xc = -32'sd18432;
            else                          xc = x_q12;
            s = sigmoid_q15(xc <<< 1);
            y = {15'd0, s, 1'b0} - 32'sd32768;
            if (y < -32'sd32767)     tanh_q15 = -17'sd32767;
            else if (y > 32'sd32767) tanh_q15 = 17'sd32767;
            else                     tanh_q15 = y[16:0];
        end
    endfunction

    function signed [31:0] trit_term;
        input [1:0] c;
        input signed [15:0] x;
        reg signed [31:0] xe;
        begin
            xe = {{16{x[15]}}, x};
            case (c)
                2'b01:   trit_term = xe;
                2'b10:   trit_term = -xe;
                default: trit_term = 32'sd0;
            endcase
        end
    endfunction

    // =========================================================================
    // ROM Base Addresses (in bytes -> words are >> 2)
    // =========================================================================
    localparam [14:0] BASE_WZ = 15'd0;
    localparam [14:0] BASE_WR = 15'd5632;
    localparam [14:0] BASE_WN = 15'd11264;
    localparam [14:0] BASE_UZ = 15'd16896;
    localparam [14:0] BASE_UR = 15'd20992;
    localparam [14:0] BASE_UN = 15'd25088;
    localparam [14:0] BASE_WO = 15'd29184;

    localparam [3:0]
        ST_IDLE     = 4'd0,
        ST_NORM_LD  = 4'd1,
        ST_NORM_UPD = 4'd2,
        ST_NORM_DIV = 4'd3,
        ST_NORM_WB  = 4'd4,
        ST_GRU_MV   = 4'd5,
        ST_GRU_MUL  = 4'd6,
        ST_GRU_GATE = 4'd7,
        ST_GRU_UPD  = 4'd8,
        ST_RO_MV    = 4'd9,
        ST_RO_MUL   = 4'd10,
        ST_RO_WB    = 4'd11,
        ST_DONE     = 4'd12;

    localparam [2:0]
        PH_WZ = 3'd0,
        PH_UZ = 3'd1,
        PH_WR = 3'd2,
        PH_UR = 3'd3,
        PH_WN = 3'd4,
        PH_UN = 3'd5;

    localparam [3:0]
        MUL_PX_Z   = 4'd0,
        MUL_PH_Z   = 4'd1,
        MUL_PX_R   = 4'd2,
        MUL_PH_R   = 4'd3,
        MUL_PX_N   = 4'd4,
        MUL_PH_N   = 4'd5,
        MUL_R_PHN  = 4'd6,
        MUL_OMZ_H  = 4'd7,
        MUL_Z_N    = 4'd8,
        MUL_WO     = 4'd9;

    reg [3:0]  state;
    reg [7:0]  ch_cnt;
    reg [6:0]  row_cnt;
    reg [5:0]  blk_cnt;
    reg [2:0]  gru_ph;
    reg [14:0] byte_ptr;
    reg        rom_wait;
    reg [31:0] rom_buf;
    reg        h_swap_pend; // Deferred 1-cycle bank flip so h[127] commits to ~h_bank_sel first

    // Restoring 15-step + 1-sat divider registers (ZERO $div)
    reg [3:0]  div_cnt;
    reg        div_sign;
    reg        div_sat;
    reg [14:0] div_q;
    reg [23:0] div_rem;
    reg [23:0] div_den;
    reg        norm_alive_r;
    reg        norm_drop_r;
    reg signed [31:0] norm_mf_r;
    reg signed [31:0] norm_imad_r;

    // Shared 16-cycle unsigned x signed shift-add serial multiplier (ZERO $mul)
    reg [3:0]  mul_cnt;
    reg [3:0]  mul_job;
    reg [15:0] mul_u;
    reg        mul_u_top;
    reg signed [31:0] mul_s;
    reg signed [47:0] mul_acc;

    reg signed [31:0] mv_acc;
    reg signed [31:0] px_reg;
    reg signed [31:0] ph_reg;
    reg [15:0] z_reg;
    reg [15:0] r_reg;
    reg signed [16:0] n_reg;
    reg signed [31:0] term1_reg;

    assign spk_rd_addr  = ch_cnt;
    assign x_raddr4     = blk_cnt;
    assign h_raddr4     = blk_cnt[4:0];
    assign h_elem_raddr = row_cnt;

    wire [1:0]  byte_lane = byte_ptr[1:0];
    wire [31:0] active_word = (byte_lane == 2'd0) ? rom_rdata : rom_buf;
    wire [7:0]  cur_byte = (byte_lane == 2'd0) ? active_word[7:0]   :
                           (byte_lane == 2'd1) ? active_word[15:8]  :
                           (byte_lane == 2'd2) ? active_word[23:16] :
                                                 active_word[31:24];

    wire is_x_mat = (gru_ph == PH_WZ) || (gru_ph == PH_WR) || (gru_ph == PH_WN);
    wire [63:0] vec4 = (state == ST_RO_MV) ? h_rdata4 : (is_x_mat ? x_rdata4 : h_rdata4);

    wire signed [15:0] v0 = vec4[15:0];
    wire signed [15:0] v1 = vec4[31:16];
    wire signed [15:0] v2 = vec4[47:32];
    wire signed [15:0] v3 = vec4[63:48];

    wire signed [31:0] t0 = trit_term(cur_byte[1:0], v0);
    wire signed [31:0] t1 = trit_term(cur_byte[3:2], v1);
    wire signed [31:0] t2 = trit_term(cur_byte[5:4], v2);
    wire signed [31:0] t3 = trit_term(cur_byte[7:6], v3);
    wire signed [31:0] mv_sum4 = (t0 + t1) + (t2 + t3);

    wire signed [47:0] mul_s_ext = {{16{mul_s[31]}}, mul_s};
    wire signed [47:0] mul_add_val = mul_u[mul_cnt] ? (mul_s_ext <<< mul_cnt) : 48'sd0;
    wire signed [47:0] mul_next = mul_acc + mul_add_val;

    wire [25:0] den_sh2 = {div_den, 2'b00};
    wire [24:0] den_sh1 = {div_den, 1'b0};
    wire [24:0] rem_sh1 = {div_rem, 1'b0};

    wire signed [31:0] xs_cur    = {8'd0, spk_rd_data, 16'd0};
    wire [15:0] zrun_next = (spk_rd_data == 8'd0) ?
                            ((ch_zero_run_rd == 16'hFFFF) ? 16'hFFFF : ch_zero_run_rd + 16'd1) :
                            16'd0;
    wire        dropped_c = ch_was_active0_rd && (zrun_next > 16'd75);
    wire signed [31:0] d0_c    = xs_cur - ch_init_mu_rd;
    wire signed [31:0] dev0_c  = d0_c[31] ? (-d0_c) : d0_c;
    wire signed [31:0] mf_next = ch_mad_fast_rd + sym_shr(dev0_c - ch_mad_fast_rd, 4'd6);

    wire signed [31:0] delta_c = xs_cur - ch_mu_rd;
    wire signed [31:0] lim3_c  = (ch_mad_rd <<< 1) + ch_mad_rd;
    wire signed [31:0] d_clamp = (delta_c > lim3_c)  ? lim3_c  :
                                 (delta_c < -lim3_c) ? (-lim3_c) : delta_c;
    wire signed [31:0] mu_next = dropped_c ? ch_mu_rd : (ch_mu_rd + sym_shr(d_clamp, 4'd11));

    wire signed [31:0] dcur_c  = xs_cur - mu_next;
    wire signed [31:0] dabs_c  = dcur_c[31] ? (-dcur_c) : dcur_c;
    wire signed [31:0] lim4_c  = ch_mad_rd <<< 2;
    wire signed [31:0] ecap_c  = (dabs_c < lim4_c) ? dabs_c : lim4_c;
    wire signed [31:0] mad_raw = ch_mad_rd + sym_shr(ecap_c - ch_mad_rd, 4'd11);
    wire signed [31:0] mad_next = dropped_c ? ch_mad_rd :
                                  ((mad_raw < MAD_FLOOR_Q16) ? MAD_FLOOR_Q16 : mad_raw);

    wire signed [31:0] dq8_c   = dcur_c >>> 8;
    wire signed [31:0] dq8_abs = dq8_c[31] ? (-dq8_c) : dq8_c;
    wire signed [31:0] m8_c    = mad_next >>> 8;
    wire [23:0]        den8_c  = (m8_c < 32'sd16) ? 24'd16 : m8_c[23:0];

    wire signed [31:0] im5_c   = (norm_imad_r <<< 2) + norm_imad_r;
    wire signed [31:0] im3_c   = (norm_imad_r <<< 1) + norm_imad_r;

    wire [15:0] z_calc = sigmoid_q15(px_reg + ph_reg + {{16{bias_rdata[15]}}, bias_rdata});
    wire [15:0] r_calc = sigmoid_q15(px_reg + ph_reg + {{16{bias_rdata[15]}}, bias_rdata});
    wire signed [16:0] n_calc = tanh_q15(px_reg + ph_reg + {{16{bias_rdata[15]}}, bias_rdata});

    wire signed [31:0] q_signed_raw = div_sat ?
                                      (div_sign ? -32'sd16384 : 32'sd16384) :
                                      (div_sign ? -{17'd0, div_q} : {17'd0, div_q});
    wire signed [31:0] q_gated = (!norm_alive_r || norm_drop_r) ? 32'sd0 :
                                 (norm_mf_r > im5_c) ? sym_shr(q_signed_raw, 4'd3) :
                                 (norm_mf_r > im3_c) ? sym_shr(q_signed_raw, 4'd2) :
                                 q_signed_raw;

    // =========================================================================
    // Main Sequential FSM
    // =========================================================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_IDLE;
            busy           <= 1'b0;
            done           <= 1'b0;
            rom_en         <= 1'b0;
            rom_addr       <= 13'd0;
            rom_wait       <= 1'b0;
            rom_buf        <= 32'd0;
            h_swap_pend    <= 1'b0;
            bias_addr      <= 9'd0;
            ch_addr        <= 8'd0;
            ch_we          <= 1'b0;
            ch_mu_wr       <= 32'sd0;
            ch_mad_wr      <= 32'sd0;
            ch_mad_fast_wr <= 32'sd0;
            ch_zero_run_wr <= 16'd0;
            x_we           <= 1'b0;
            x_waddr        <= 8'd0;
            x_wdata        <= 16'sd0;
            h_bank_sel     <= 1'b0;
            h_we           <= 1'b0;
            h_waddr        <= 7'd0;
            h_wdata        <= 16'sd0;
            out_valid      <= 1'b0;
            out_idx        <= 3'd0;
            out_data       <= 32'sd0;
            ch_cnt         <= 8'd0;
            row_cnt        <= 7'd0;
            blk_cnt        <= 6'd0;
            gru_ph         <= PH_WZ;
            byte_ptr       <= 15'd0;
            div_cnt        <= 4'd0;
            div_sign       <= 1'b0;
            div_sat        <= 1'b0;
            div_q          <= 15'd0;
            div_rem        <= 24'd0;
            div_den        <= 24'd16;
            norm_alive_r   <= 1'b0;
            norm_drop_r    <= 1'b0;
            norm_mf_r      <= 32'sd0;
            norm_imad_r    <= 32'sd0;
            mul_cnt        <= 4'd0;
            mul_job        <= 4'd0;
            mul_u          <= 16'd0;
            mul_u_top      <= 1'b0;
            mul_s          <= 32'sd0;
            mul_acc        <= 48'sd0;
            mv_acc         <= 32'sd0;
            px_reg         <= 32'sd0;
            ph_reg         <= 32'sd0;
            z_reg          <= 16'd0;
            r_reg          <= 16'd0;
            n_reg          <= 17'sd0;
            term1_reg      <= 32'sd0;
        end else begin
            done      <= 1'b0;
            ch_we     <= 1'b0;
            x_we      <= 1'b0;
            h_we      <= 1'b0;
            out_valid <= 1'b0;
            rom_en    <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        busy        <= 1'b1;
                        ch_cnt      <= 8'd0;
                        row_cnt     <= 7'd0;
                        blk_cnt     <= 6'd0;
                        mv_acc      <= 32'sd0;
                        h_swap_pend <= 1'b0;
                        if (skip_norm) begin
                            gru_ph   <= PH_WZ;
                            byte_ptr <= BASE_WZ;
                            rom_en   <= 1'b1;
                            rom_addr <= BASE_WZ[14:2];
                            rom_wait <= 1'b1;
                            state    <= ST_GRU_MV;
                        end else begin
                            ch_addr <= 8'd0;
                            state   <= ST_NORM_LD;
                        end
                    end
                end

                ST_NORM_LD: begin
                    state <= ST_NORM_UPD;
                end

                ST_NORM_UPD: begin
                    ch_we          <= 1'b1;
                    ch_mu_wr       <= mu_next;
                    ch_mad_wr      <= mad_next;
                    ch_mad_fast_wr <= mf_next;
                    ch_zero_run_wr <= zrun_next;

                    norm_alive_r   <= ch_alive0_rd;
                    norm_drop_r    <= dropped_c;
                    norm_mf_r      <= mf_next;
                    norm_imad_r    <= ch_init_mad_rd;

                    div_sign       <= dq8_c[31];
                    div_rem        <= dq8_abs[23:0];
                    div_den        <= den8_c;
                    div_q          <= 15'd0;
                    div_sat        <= 1'b0;
                    div_cnt        <= 4'd0;
                    state          <= ST_NORM_DIV;
                end

                ST_NORM_DIV: begin
                    if (div_cnt == 4'd0) begin
                        if ({2'b00, div_rem} >= den_sh2) begin
                            div_sat <= 1'b1;
                        end
                        div_cnt <= 4'd1;
                    end else if (div_cnt == 4'd1) begin
                        if (!div_sat) begin
                            if ({1'b0, div_rem} >= den_sh1) begin
                                div_q[13] <= 1'b1;
                                div_rem   <= div_rem - den_sh1[23:0];
                            end
                        end
                        div_cnt <= 4'd2;
                    end else if (div_cnt == 4'd2) begin
                        if (!div_sat) begin
                            if (div_rem >= div_den) begin
                                div_q[12] <= 1'b1;
                                div_rem   <= div_rem - div_den;
                            end
                        end
                        div_cnt <= 4'd3;
                    end else begin
                        if (!div_sat) begin
                            if (rem_sh1 >= {1'b0, div_den}) begin
                                div_q[4'd14 - div_cnt] <= 1'b1;
                                div_rem <= rem_sh1[23:0] - div_den;
                            end else begin
                                div_rem <= rem_sh1[23:0];
                            end
                        end
                        if (div_cnt == 4'd14)
                            state <= ST_NORM_WB;
                        else
                            div_cnt <= div_cnt + 4'd1;
                    end
                end

                ST_NORM_WB: begin
                    x_we    <= 1'b1;
                    x_waddr <= ch_cnt;
                    x_wdata <= clamp_q12(q_gated);
                    if (ch_cnt == 8'd175) begin
                        row_cnt  <= 7'd0;
                        blk_cnt  <= 6'd0;
                        mv_acc   <= 32'sd0;
                        gru_ph   <= PH_WZ;
                        byte_ptr <= BASE_WZ;
                        rom_en   <= 1'b1;
                        rom_addr <= BASE_WZ[14:2];
                        rom_wait <= 1'b1;
                        state    <= ST_GRU_MV;
                    end else begin
                        ch_cnt  <= ch_cnt + 8'd1;
                        ch_addr <= ch_cnt + 8'd1;
                        state   <= ST_NORM_LD;
                    end
                end

                ST_GRU_MV: begin
                    if (rom_wait) begin
                        rom_wait <= 1'b0;
                    end else begin
                        if (byte_lane == 2'd0)
                            rom_buf <= rom_rdata;
                        mv_acc <= mv_acc + mv_sum4;

                        if ((is_x_mat && blk_cnt == 6'd43) || (!is_x_mat && blk_cnt == 6'd31)) begin
                            mul_cnt   <= 4'd0;
                            mul_acc   <= 48'sd0;
                            mul_u_top <= 1'b0;
                            mul_s     <= (mv_acc + mv_sum4) >>> 5;
                            case (gru_ph)
                                PH_WZ: begin mul_job <= MUL_PX_Z; mul_u <= S_WX_Z; end
                                PH_UZ: begin mul_job <= MUL_PH_Z; mul_u <= S_UH_Z; bias_addr <= {2'd0, row_cnt}; end
                                PH_WR: begin mul_job <= MUL_PX_R; mul_u <= S_WX_R; end
                                PH_UR: begin mul_job <= MUL_PH_R; mul_u <= S_UH_R; bias_addr <= 9'd128 + {2'd0, row_cnt}; end
                                PH_WN: begin mul_job <= MUL_PX_N; mul_u <= S_WX_N; end
                                default: begin mul_job <= MUL_PH_N; mul_u <= S_UH_N; bias_addr <= 9'd256 + {2'd0, row_cnt}; end
                            endcase
                            state <= ST_GRU_MUL;
                        end else begin
                            blk_cnt  <= blk_cnt + 6'd1;
                            byte_ptr <= byte_ptr + 15'd1;
                            if (byte_lane == 2'd3) begin
                                rom_en   <= 1'b1;
                                rom_addr <= (byte_ptr + 15'd1) >> 2;
                                rom_wait <= 1'b1;
                            end
                        end
                    end
                end

                ST_GRU_MUL: begin
                    mul_acc <= mul_next;
                    if (mul_cnt == 4'd15) begin
                        case (mul_job)
                            MUL_PX_Z: begin
                                px_reg   <= mul_next[41:10];
                                mv_acc   <= 32'sd0;
                                blk_cnt  <= 6'd0;
                                gru_ph   <= PH_UZ;
                                byte_ptr <= BASE_UZ + ({8'd0, row_cnt} << 5);
                                rom_en   <= 1'b1;
                                rom_addr <= (BASE_UZ + ({8'd0, row_cnt} << 5)) >> 2;
                                rom_wait <= 1'b1;
                                state    <= ST_GRU_MV;
                            end
                            MUL_PH_Z: begin
                                ph_reg <= mul_next[44:13];
                                state  <= ST_GRU_GATE;
                            end
                            MUL_PX_R: begin
                                px_reg   <= mul_next[41:10];
                                mv_acc   <= 32'sd0;
                                blk_cnt  <= 6'd0;
                                gru_ph   <= PH_UR;
                                byte_ptr <= BASE_UR + ({8'd0, row_cnt} << 5);
                                rom_en   <= 1'b1;
                                rom_addr <= (BASE_UR + ({8'd0, row_cnt} << 5)) >> 2;
                                rom_wait <= 1'b1;
                                state    <= ST_GRU_MV;
                            end
                            MUL_PH_R: begin
                                ph_reg <= mul_next[44:13];
                                state  <= ST_GRU_GATE;
                            end
                            MUL_PX_N: begin
                                px_reg   <= mul_next[41:10];
                                mv_acc   <= 32'sd0;
                                blk_cnt  <= 6'd0;
                                gru_ph   <= PH_UN;
                                byte_ptr <= BASE_UN + ({8'd0, row_cnt} << 5);
                                rom_en   <= 1'b1;
                                rom_addr <= (BASE_UN + ({8'd0, row_cnt} << 5)) >> 2;
                                rom_wait <= 1'b1;
                                state    <= ST_GRU_MV;
                            end
                            MUL_PH_N: begin
                                mul_cnt   <= 4'd0;
                                mul_acc   <= 48'sd0;
                                mul_u     <= r_reg;
                                mul_u_top <= 1'b0;
                                mul_s     <= mul_next[44:13];
                                mul_job   <= MUL_R_PHN;
                            end
                            MUL_R_PHN: begin
                                ph_reg <= mul_next[46:15];
                                state  <= ST_GRU_GATE;
                            end
                            MUL_OMZ_H: begin
                                term1_reg <= mul_next[31:0];
                                mul_cnt   <= 4'd0;
                                mul_acc   <= 48'sd0;
                                mul_u     <= z_reg;
                                mul_u_top <= 1'b0;
                                mul_s     <= {{15{n_reg[16]}}, n_reg};
                                mul_job   <= MUL_Z_N;
                            end
                            MUL_Z_N: begin
                                state <= ST_GRU_UPD;
                            end
                            default: begin
                                state <= ST_IDLE;
                            end
                        endcase
                    end else begin
                        mul_cnt <= mul_cnt + 4'd1;
                    end
                end

                ST_GRU_GATE: begin
                    case (gru_ph)
                        PH_UZ: begin
                            z_reg    <= z_calc;
                            mv_acc   <= 32'sd0;
                            blk_cnt  <= 6'd0;
                            gru_ph   <= PH_WR;
                            byte_ptr <= BASE_WR + ({8'd0, row_cnt} << 5) + ({8'd0, row_cnt} << 3) + ({8'd0, row_cnt} << 2);
                            rom_en   <= 1'b1;
                            rom_addr <= (BASE_WR + ({8'd0, row_cnt} << 5) + ({8'd0, row_cnt} << 3) + ({8'd0, row_cnt} << 2)) >> 2;
                            rom_wait <= 1'b1;
                            state    <= ST_GRU_MV;
                        end
                        PH_UR: begin
                            r_reg    <= r_calc;
                            mv_acc   <= 32'sd0;
                            blk_cnt  <= 6'd0;
                            gru_ph   <= PH_WN;
                            byte_ptr <= BASE_WN + ({8'd0, row_cnt} << 5) + ({8'd0, row_cnt} << 3) + ({8'd0, row_cnt} << 2);
                            rom_en   <= 1'b1;
                            rom_addr <= (BASE_WN + ({8'd0, row_cnt} << 5) + ({8'd0, row_cnt} << 3) + ({8'd0, row_cnt} << 2)) >> 2;
                            rom_wait <= 1'b1;
                            state    <= ST_GRU_MV;
                        end
                        default: begin
                            n_reg     <= n_calc;
                            mul_cnt   <= 4'd0;
                            mul_acc   <= 48'sd0;
                            mul_u     <= 16'd32768 - z_reg;
                            mul_u_top <= 1'b0;
                            mul_s     <= {{16{h_elem_rdata[15]}}, h_elem_rdata};
                            mul_job   <= MUL_OMZ_H;
                            state     <= ST_GRU_MUL;
                        end
                    endcase
                end

                ST_GRU_UPD: begin
                    h_we    <= 1'b1;
                    h_waddr <= row_cnt;
                    h_wdata <= ($signed(term1_reg + mul_acc[31:0]) >>> 15);
                    if (row_cnt == 7'd127) begin
                        h_swap_pend <= 1'b1;
                        row_cnt     <= 7'd0;
                        blk_cnt     <= 6'd0;
                        mv_acc      <= 32'sd0;
                        byte_ptr    <= BASE_WO;
                        rom_en      <= 1'b1;
                        rom_addr    <= BASE_WO[14:2];
                        rom_wait    <= 1'b1;
                        state       <= ST_RO_MV;
                    end else begin
                        row_cnt  <= row_cnt + 7'd1;
                        blk_cnt  <= 6'd0;
                        mv_acc   <= 32'sd0;
                        gru_ph   <= PH_WZ;
                        byte_ptr <= BASE_WZ + ({8'd0, row_cnt + 7'd1} << 5) + ({8'd0, row_cnt + 7'd1} << 3) + ({8'd0, row_cnt + 7'd1} << 2);
                        rom_en   <= 1'b1;
                        rom_addr <= (BASE_WZ + ({8'd0, row_cnt + 7'd1} << 5) + ({8'd0, row_cnt + 7'd1} << 3) + ({8'd0, row_cnt + 7'd1} << 2)) >> 2;
                        rom_wait <= 1'b1;
                        state    <= ST_GRU_MV;
                    end
                end

                ST_RO_MV: begin
                    if (rom_wait) begin
                        if (h_swap_pend) begin
                            h_bank_sel  <= ~h_bank_sel;
                            h_swap_pend <= 1'b0;
                        end
                        rom_wait <= 1'b0;
                    end else begin
                        if (byte_lane == 2'd0)
                            rom_buf <= rom_rdata;
                        mv_acc <= mv_acc + mv_sum4;
                        if (blk_cnt == 6'd31) begin
                            mul_cnt   <= 4'd0;
                            mul_acc   <= 48'sd0;
                            mul_u     <= S_WO;
                            mul_u_top <= 1'b0;
                            mul_s     <= (mv_acc + mv_sum4) >>> 5;
                            mul_job   <= MUL_WO;
                            bias_addr <= 9'd384 + {6'd0, row_cnt[2:0]};
                            state     <= ST_RO_MUL;
                        end else begin
                            blk_cnt  <= blk_cnt + 6'd1;
                            byte_ptr <= byte_ptr + 15'd1;
                            if (byte_lane == 2'd3) begin
                                rom_en   <= 1'b1;
                                rom_addr <= (byte_ptr + 15'd1) >> 2;
                                rom_wait <= 1'b1;
                            end
                        end
                    end
                end

                ST_RO_MUL: begin
                    mul_acc <= mul_next;
                    if (mul_cnt == 4'd15)
                        state <= ST_RO_WB;
                    else
                        mul_cnt <= mul_cnt + 4'd1;
                end

                ST_RO_WB: begin
                    out_valid <= 1'b1;
                    out_idx   <= row_cnt[2:0];
                    out_data  <= ($signed(mul_acc[44:13])) + {{16{bias_rdata[15]}}, bias_rdata};
                    if (row_cnt == 7'd6) begin
                        state <= ST_DONE;
                    end else begin
                        row_cnt  <= row_cnt + 7'd1;
                        blk_cnt  <= 6'd0;
                        mv_acc   <= 32'sd0;
                        byte_ptr <= BASE_WO + ({8'd0, row_cnt + 7'd1} << 5);
                        rom_en   <= 1'b1;
                        rom_addr <= (BASE_WO + ({8'd0, row_cnt + 7'd1} << 5)) >> 2;
                        rom_wait <= 1'b1;
                        state    <= ST_RO_MV;
                    end
                end

                ST_DONE: begin
                    busy  <= 1'b0;
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
