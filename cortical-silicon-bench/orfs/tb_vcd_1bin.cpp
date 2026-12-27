#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>
#include <string>
#include "Vbci_ternary_core.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

static constexpr int C_CH = 176, H_DIM = 128, OUT_D = 7;

static bool parse_array(const std::string& src, const char* name, int16_t* dst, int n) {
    auto pos = src.find(name);
    if (pos == std::string::npos) return false;
    pos = src.find('[', pos);
    pos = src.find('=', pos);
    pos = src.find('[', pos);
    if (pos == std::string::npos) return false;
    pos++;
    for (int i = 0; i < n; ++i) {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == ',' || src[pos] == '\n' || src[pos] == '\r')) pos++;
        char* endp = nullptr;
        long v = strtol(src.c_str() + pos, &endp, 10);
        dst[i] = (int16_t)v;
        pos = (size_t)(endp - src.c_str());
    }
    return true;
}

int main() {
    uint32_t rom[7352] = {0};
    FILE* fr = fopen("weight_rom.bin", "rb");
    if (!fr || fread(rom, 4, 7352, fr) != 7352) return 1;
    fclose(fr);

    std::ifstream ifs("ternary_real_model_data.rs");
    std::string rs((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    int16_t bias[391] = {0};
    parse_array(rs, "BZ_Q12", bias + 0, 128);
    parse_array(rs, "BR_Q12", bias + 128, 128);
    parse_array(rs, "BN_Q12", bias + 256, 128);
    parse_array(rs, "BO_Q12", bias + 384, 7);

    FILE* fc = fopen("ternary_real_cases.bin", "rb");
    if (!fc) return 2;
    uint32_t n_cases = 0, n_cal = 0, n_ev = 0;
    if (fread(&n_cases, 4, 1, fc) != 1) return 2;
    if (fread(&n_cal, 4, 1, fc) != 1) return 2;
    if (fread(&n_ev, 4, 1, fc) != 1) return 2;
    int32_t init_mu[C_CH], init_mad[C_CH], mu[C_CH], mad[C_CH], mf[C_CH];
    uint8_t alive0[C_CH], was_act[C_CH];
    uint16_t zrun[C_CH] = {0};
    if (fread(init_mu, 4, C_CH, fc) != C_CH) return 2;
    if (fread(init_mad, 4, C_CH, fc) != C_CH) return 2;
    if (fread(alive0, 1, C_CH, fc) != C_CH) return 2;
    if (fread(was_act, 1, C_CH, fc) != C_CH) return 2;
    std::vector<int16_t> cal_q12(n_cal * C_CH);
    if (fread(cal_q12.data(), 2, n_cal * C_CH, fc) != n_cal * C_CH) return 2;
    std::vector<uint8_t> ev_u8(n_ev * C_CH);
    if (fread(ev_u8.data(), 1, n_ev * C_CH, fc) != n_ev * C_CH) return 2;
    fclose(fc);

    memcpy(mu, init_mu, sizeof(mu));
    memcpy(mad, init_mad, sizeof(mad));
    memcpy(mf, init_mad, sizeof(mf));
    int16_t x_q12[C_CH] = {0}, h_bank[2][H_DIM] = {{0}};
    uint8_t spk[C_CH] = {0};

    Verilated::traceEverOn(true);
    auto* dut = new Vbci_ternary_core;
    auto* tfp = new VerilatedVcdC;
    dut->trace(tfp, 99);
    // 3.0 MHz clock => 333.333 ns period => half-period 166,667 ps
    uint64_t t_ps = 0;
    bool tracing = false;

    auto drive_mem = [&]() {
        uint8_t ca = dut->ch_addr; if (ca >= C_CH) ca = 0;
        dut->spk_rd_data = spk[dut->spk_rd_addr < C_CH ? dut->spk_rd_addr : 0];
        dut->rom_rdata = (dut->rom_addr < 7352) ? rom[dut->rom_addr] : 0;
        dut->bias_rdata = (dut->bias_addr < 391) ? bias[dut->bias_addr] : 0;
        dut->ch_init_mu_rd = init_mu[ca];
        dut->ch_init_mad_rd = init_mad[ca];
        dut->ch_alive0_rd = alive0[ca];
        dut->ch_was_active0_rd = was_act[ca];
        dut->ch_mu_rd = mu[ca];
        dut->ch_mad_rd = mad[ca];
        dut->ch_mad_fast_rd = mf[ca];
        dut->ch_zero_run_rd = zrun[ca];
        uint64_t x4 = 0;
        int xb = (dut->x_raddr4 < 44) ? (dut->x_raddr4 * 4) : 0;
        for (int l = 0; l < 4; ++l) x4 |= ((uint64_t)(uint16_t)x_q12[xb + l]) << (l * 16);
        dut->x_rdata4 = x4;
        int rb = dut->h_bank_sel & 1;
        uint64_t h4 = 0;
        int hb = (dut->h_raddr4 < 32) ? (dut->h_raddr4 * 4) : 0;
        for (int l = 0; l < 4; ++l) h4 |= ((uint64_t)(uint16_t)h_bank[rb][hb + l]) << (l * 16);
        dut->h_rdata4 = h4;
        dut->h_elem_rdata = h_bank[rb][dut->h_elem_raddr & 127];
    };

    auto tick = [&]() {
        drive_mem();
        dut->clk = 1; dut->eval();
        if (tracing) tfp->dump(t_ps);
        t_ps += 166667;
        // synchronous writes
        if (dut->ch_we && dut->ch_addr < C_CH) {
            mu[dut->ch_addr] = dut->ch_mu_wr;
            mad[dut->ch_addr] = dut->ch_mad_wr;
            mf[dut->ch_addr] = dut->ch_mad_fast_wr;
            zrun[dut->ch_addr] = dut->ch_zero_run_wr;
        }
        if (dut->x_we && dut->x_waddr < C_CH) x_q12[dut->x_waddr] = dut->x_wdata;
        if (dut->h_we) h_bank[(dut->h_bank_sel ^ 1) & 1][dut->h_waddr & 127] = dut->h_wdata;
        drive_mem();
        dut->clk = 0; dut->eval();
        if (tracing) tfp->dump(t_ps);
        t_ps += 166666;
    };

    dut->rst_n = 0; dut->start = 0; dut->skip_norm = 0;
    for (int i = 0; i < 4; ++i) tick();
    dut->rst_n = 1; tick();

    // Warm up 2 calibration bins so h[] is non-zero and realistic
    for (int b = 0; b < 2; ++b) {
        memcpy(x_q12, &cal_q12[b * C_CH], C_CH * 2);
        dut->skip_norm = 1; dut->start = 1; tick(); dut->start = 0;
        while (!dut->done) tick();
    }

    // Trace 1 full eval bin (58,993 cycles at 3.0 MHz)
    tfp->open("/home/dell/scratch/orfs_bci/eval_bin_3mhz.vcd");
    tracing = true;
    t_ps = 0;
    memcpy(spk, &ev_u8[0], C_CH);
    dut->skip_norm = 0; dut->start = 1; tick(); dut->start = 0;
    int cyc = 1;
    while (!dut->done) { tick(); cyc++; }
    tfp->close();
    printf("VCD_DUMPED eval_cycles=%d sim_time_ms=%.4f\n", cyc, (double)t_ps / 1e9);
    delete tfp; delete dut;
    return 0;
}
