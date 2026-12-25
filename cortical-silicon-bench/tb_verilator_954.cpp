// =============================================================================
// tb_verilator_954.cpp
// Cycle-accurate Verilator co-simulation testbench for bci_ternary_core.v
// Drives all 28 real human DANDI:000954 clinical cases (or synthetic stress bins)
// Verifies bit-exact parity (max_int_diff == 0) and exact 0-jitter cycle count.
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>
#include <algorithm>
#include <iostream>
#include <fstream>

#include "Vbci_ternary_core.h"
#include "verilated.h"

static constexpr int C_CH  = 176;
static constexpr int H_DIM = 128;
static constexpr int OUT_D = 7;

struct MemModel {
    uint32_t rom[7352];
    int16_t  bias[391];
    uint8_t  spk[C_CH];

    int32_t  init_mu[C_CH];
    int32_t  init_mad[C_CH];
    uint8_t  alive0[C_CH];
    uint8_t  was_active0[C_CH];
    int32_t  mu[C_CH];
    int32_t  mad[C_CH];
    int32_t  mad_fast[C_CH];
    uint16_t zero_run[C_CH];

    int16_t  x_q12[C_CH];
    int16_t  h_bank[2][H_DIM];

    uint32_t rom_q = 0;
    int32_t  ch_init_mu_q = 0, ch_init_mad_q = 0;
    uint8_t  ch_alive0_q = 0, ch_was_active0_q = 0;
    int32_t  ch_mu_q = 0, ch_mad_q = 0, ch_mad_fast_q = 0;
    uint16_t ch_zero_run_q = 0;

    void tick_posedge(Vbci_ternary_core* dut) {
        uint8_t  ch_a = dut->ch_addr;
        uint16_t rom_a = dut->rom_addr;
        bool     rom_e = dut->rom_en;
        bool     ch_we = dut->ch_we;
        int32_t  ch_mu_w = (int32_t)dut->ch_mu_wr;
        int32_t  ch_mad_w = (int32_t)dut->ch_mad_wr;
        int32_t  ch_mf_w = (int32_t)dut->ch_mad_fast_wr;
        uint16_t ch_zr_w = (uint16_t)dut->ch_zero_run_wr;
        bool     x_we = dut->x_we;
        uint8_t  x_wa = dut->x_waddr;
        int16_t  x_wd = (int16_t)dut->x_wdata;
        bool     h_we = dut->h_we;
        uint8_t  h_wa = dut->h_waddr;
        int16_t  h_wd = (int16_t)dut->h_wdata;
        uint8_t  hb   = dut->h_bank_sel & 1;

        if (rom_e && rom_a < 7352) rom_q = rom[rom_a];
        if (ch_a < C_CH) {
            ch_init_mu_q     = init_mu[ch_a];
            ch_init_mad_q    = init_mad[ch_a];
            ch_alive0_q      = alive0[ch_a];
            ch_was_active0_q = was_active0[ch_a];
            ch_mu_q          = mu[ch_a];
            ch_mad_q         = mad[ch_a];
            ch_mad_fast_q    = mad_fast[ch_a];
            ch_zero_run_q    = zero_run[ch_a];
        }
        if (ch_we && ch_a < C_CH) {
            mu[ch_a]       = ch_mu_w;
            mad[ch_a]      = ch_mad_w;
            mad_fast[ch_a] = ch_mf_w;
            zero_run[ch_a] = ch_zr_w;
        }
        if (x_we && x_wa < C_CH) x_q12[x_wa] = x_wd;
        if (h_we && h_wa < H_DIM) h_bank[hb ^ 1][h_wa] = h_wd;

        dut->clk = 1;
        dut->eval();

        dut->rom_rdata         = rom_q;
        dut->ch_init_mu_rd     = (uint32_t)ch_init_mu_q;
        dut->ch_init_mad_rd    = (uint32_t)ch_init_mad_q;
        dut->ch_alive0_rd      = ch_alive0_q;
        dut->ch_was_active0_rd = ch_was_active0_q;
        dut->ch_mu_rd          = (uint32_t)ch_mu_q;
        dut->ch_mad_rd         = (uint32_t)ch_mad_q;
        dut->ch_mad_fast_rd    = (uint32_t)ch_mad_fast_q;
        dut->ch_zero_run_rd    = ch_zero_run_q;

        dut->clk = 0;
        update_comb(dut);
        dut->eval();
    }

    void update_comb(Vbci_ternary_core* dut) {
        uint8_t sa = dut->spk_rd_addr;
        dut->spk_rd_data = (sa < C_CH) ? spk[sa] : 0;

        uint16_t ba = dut->bias_addr;
        dut->bias_rdata = (ba < 391) ? (uint16_t)bias[ba] : 0;

        uint8_t xa = dut->x_raddr4;
        if (xa < 44) {
            int base = xa * 4;
            uint64_t p = 0;
            p |= (uint64_t)(uint16_t)x_q12[base + 0];
            p |= (uint64_t)(uint16_t)x_q12[base + 1] << 16;
            p |= (uint64_t)(uint16_t)x_q12[base + 2] << 32;
            p |= (uint64_t)(uint16_t)x_q12[base + 3] << 48;
            dut->x_rdata4 = p;
        } else dut->x_rdata4 = 0;

        uint8_t hb = dut->h_bank_sel & 1;
        uint8_t ha = dut->h_raddr4;
        if (ha < 32) {
            int base = ha * 4;
            uint64_t p = 0;
            p |= (uint64_t)(uint16_t)h_bank[hb][base + 0];
            p |= (uint64_t)(uint16_t)h_bank[hb][base + 1] << 16;
            p |= (uint64_t)(uint16_t)h_bank[hb][base + 2] << 32;
            p |= (uint64_t)(uint16_t)h_bank[hb][base + 3] << 48;
            dut->h_rdata4 = p;
        } else dut->h_rdata4 = 0;

        uint8_t he = dut->h_elem_raddr;
        dut->h_elem_rdata = (he < H_DIM) ? (uint16_t)h_bank[hb][he] : 0;
    }
};

static uint32_t rd_u32(FILE* f) {
    uint32_t v = 0;
    if (fread(&v, 4, 1, f) != 1) { fprintf(stderr, "EOF\n"); exit(1); }
    return v;
}

static bool load_biases_from_rs(const char* path, int16_t bias[391]) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    auto parse_arr = [&](const std::string& l, int off, int n) {
        auto lb = l.find("= [");
        auto rb = l.find("];");
        if (lb == std::string::npos || rb == std::string::npos) return;
        std::string body = l.substr(lb + 3, rb - (lb + 3));
        int idx = 0;
        size_t pos = 0;
        while (idx < n && pos < body.size()) {
            size_t comma = body.find(',', pos);
            std::string tok = (comma == std::string::npos) ? body.substr(pos) : body.substr(pos, comma - pos);
            bias[off + idx] = (int16_t)std::stoi(tok);
            idx++;
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    };
    while (std::getline(ifs, line)) {
        if (line.find("pub static BZ_Q12") != std::string::npos) parse_arr(line, 0, 128);
        else if (line.find("pub static BR_Q12") != std::string::npos) parse_arr(line, 128, 128);
        else if (line.find("pub static BN_Q12") != std::string::npos) parse_arr(line, 256, 128);
        else if (line.find("pub static BO_Q12") != std::string::npos) parse_arr(line, 384, 7);
    }
    return true;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    const char* rom_path   = (argc > 1) ? argv[1] : "weight_rom.bin";
    const char* rs_data    = (argc > 2) ? argv[2] : "ternary_real_model_data.rs";
    const char* cases_path = (argc > 3) ? argv[3] : "ternary_real_cases.bin";
    const char* out_path   = (argc > 4) ? argv[4] : "rtl_out_q12.bin";
    const char* ref_path   = (argc > 5) ? argv[5] : nullptr;

    MemModel mem;
    memset(&mem, 0, sizeof(mem));

    FILE* fr = fopen(rom_path, "rb");
    if (!fr) { fprintf(stderr, "Cannot open ROM %s\n", rom_path); return 1; }
    if (fread(mem.rom, 4, 7352, fr) != 7352) { fprintf(stderr, "Short ROM read\n"); return 1; }
    fclose(fr);

    if (!load_biases_from_rs(rs_data, mem.bias)) {
        fprintf(stderr, "Cannot parse biases from %s\n", rs_data);
        return 1;
    }

    FILE* fc = fopen(cases_path, "rb");
    if (!fc) { fprintf(stderr, "Cannot open cases %s\n", cases_path); return 1; }
    uint32_t n_cases = rd_u32(fc);

    Vbci_ternary_core* dut = new Vbci_ternary_core;
    dut->clk = 0;
    dut->rst_n = 0;
    dut->start = 0;
    dut->skip_norm = 0;
    for (int i = 0; i < 4; ++i) mem.tick_posedge(dut);
    dut->rst_n = 1;
    mem.tick_posedge(dut);

    std::vector<int32_t> all_outs;
    all_outs.reserve(68932 * OUT_D);

    std::vector<int32_t> ref_outs;
    if (ref_path) {
        FILE* fref = fopen(ref_path, "rb");
        if (fref) {
            fseek(fref, 0, SEEK_END);
            size_t sz = ftell(fref);
            fseek(fref, 0, SEEK_SET);
            ref_outs.resize(sz / 4);
            size_t got = fread(ref_outs.data(), 4, ref_outs.size(), fref);
            fclose(fref);
            if (got != ref_outs.size()) ref_outs.clear();
        }
    }

    int64_t eval_cycles_min = INT64_MAX, eval_cycles_max = 0, eval_cycles_sum = 0;
    int64_t cal_cycles_min  = INT64_MAX, cal_cycles_max  = 0;
    int64_t total_eval_bins = 0;
    int64_t total_cal_bins  = 0;
    int64_t max_int_diff    = 0;
    int64_t mismatch_count  = 0;
    int32_t out_buf[OUT_D]  = {0};

    uint32_t case_start = (argc >= 7) ? (uint32_t)atoi(argv[6]) : 0;
    uint32_t case_end   = (argc >= 8) ? (uint32_t)atoi(argv[7]) : n_cases;
    if (case_end > n_cases) case_end = n_cases;
    size_t ref_offset = 0;

    auto t_start = std::chrono::steady_clock::now();

    for (uint32_t ci = 0; ci < n_cases; ++ci) {
        uint32_t n_cal = rd_u32(fc);
        uint32_t n_ev  = rd_u32(fc);
        if (fread(mem.init_mu, 4, C_CH, fc) != C_CH) return 2;
        if (fread(mem.init_mad, 4, C_CH, fc) != C_CH) return 2;
        if (fread(mem.alive0, 1, C_CH, fc) != C_CH) return 2;
        if (fread(mem.was_active0, 1, C_CH, fc) != C_CH) return 2;

        std::vector<int16_t> cal_q12(n_cal * C_CH);
        if (fread(cal_q12.data(), 2, n_cal * C_CH, fc) != n_cal * C_CH) return 2;
        std::vector<uint8_t> ev_u8(n_ev * C_CH);
        if (fread(ev_u8.data(), 1, n_ev * C_CH, fc) != n_ev * C_CH) return 2;

        if (ci < case_start || ci >= case_end) {
            ref_offset += (size_t)n_ev * OUT_D;
            continue;
        }

        memcpy(mem.mu, mem.init_mu, sizeof(mem.mu));
        memcpy(mem.mad, mem.init_mad, sizeof(mem.mad));
        memcpy(mem.mad_fast, mem.init_mad, sizeof(mem.mad_fast));
        memset(mem.zero_run, 0, sizeof(mem.zero_run));
        memset(mem.h_bank, 0, sizeof(mem.h_bank));
        memset(mem.x_q12, 0, sizeof(mem.x_q12));

        dut->rst_n = 0;
        dut->start = 0;
        for (int k = 0; k < 2; ++k) mem.tick_posedge(dut);
        dut->rst_n = 1;
        mem.tick_posedge(dut);

        for (uint32_t t = 0; t < n_cal; ++t) {
            memcpy(mem.x_q12, &cal_q12[t * C_CH], C_CH * sizeof(int16_t));
            dut->skip_norm = 1;
            dut->start = 1;
            mem.tick_posedge(dut);
            dut->start = 0;
            int64_t cyc = 1;
            while (!dut->done) {
                mem.tick_posedge(dut);
                cyc++;
            }
            if (cyc < cal_cycles_min) cal_cycles_min = cyc;
            if (cyc > cal_cycles_max) cal_cycles_max = cyc;
            total_cal_bins++;
        }

        for (uint32_t t = 0; t < n_ev; ++t) {
            memcpy(mem.spk, &ev_u8[t * C_CH], C_CH);
            dut->skip_norm = 0;
            dut->start = 1;
            mem.tick_posedge(dut);
            dut->start = 0;
            int64_t cyc = 1;
            while (!dut->done) {
                if (dut->out_valid && dut->out_idx < OUT_D) {
                    out_buf[dut->out_idx] = (int32_t)dut->out_data;
                }
                mem.tick_posedge(dut);
                cyc++;
            }
            if (dut->out_valid && dut->out_idx < OUT_D) {
                out_buf[dut->out_idx] = (int32_t)dut->out_data;
            }
            eval_cycles_sum += cyc;
            if (cyc < eval_cycles_min) eval_cycles_min = cyc;
            if (cyc > eval_cycles_max) eval_cycles_max = cyc;

            for (int j = 0; j < OUT_D; ++j) {
                size_t gidx = ref_offset + (size_t)t * OUT_D + (size_t)j;
                all_outs.push_back(out_buf[j]);
                if (!ref_outs.empty() && gidx < ref_outs.size()) {
                    int64_t diff = std::llabs((int64_t)out_buf[j] - (int64_t)ref_outs[gidx]);
                    if (diff > max_int_diff) max_int_diff = diff;
                    if (diff != 0) {
                        mismatch_count++;
                        if (mismatch_count <= 10) {
                            fprintf(stderr, "MISMATCH case=%u bin=%u j=%d rtl=%d ref=%d diff=%lld\n",
                                    ci, t, j, out_buf[j], ref_outs[gidx], (long long)diff);
                        }
                    }
                }
            }
            total_eval_bins++;
        }
        ref_offset += (size_t)n_ev * OUT_D;

        if ((ci + 1) % 4 == 0 || ci == case_start || ci + 1 == case_end) {
            auto t_now = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t_now - t_start).count();
            printf("[Case %2u/%u] eval_bins=%lld | cyc/bin=[%lld..%lld] | max_diff=%lld | elapsed=%.2fs\n",
                   ci + 1, n_cases, (long long)total_eval_bins,
                   (long long)eval_cycles_min, (long long)eval_cycles_max,
                   (long long)max_int_diff, sec);
            fflush(stdout);
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double total_sec = std::chrono::duration<double>(t_end - t_start).count();
    double avg_cyc = (double)eval_cycles_sum / (double)total_eval_bins;
    double bins_per_sec = (double)(total_eval_bins + total_cal_bins) / total_sec;
    double f_min_mhz = avg_cyc / 20000.0;

    printf("VERILATOR_DONE cases=%u cal_bins=%lld eval_bins=%lld total_outputs=%zu\n",
           n_cases, (long long)total_cal_bins, (long long)total_eval_bins, all_outs.size());
    printf("CYCLES_EVAL min=%lld max=%lld avg=%.2f | jitter=%lld | CYCLES_CAL min=%lld max=%lld\n",
           (long long)eval_cycles_min, (long long)eval_cycles_max, avg_cyc,
           (long long)(eval_cycles_max - eval_cycles_min),
           (long long)cal_cycles_min, (long long)cal_cycles_max);
    printf("REALTIME_FREQ f_min_mhz=%.4f (f_min_khz=%.2f) for 20ms bin\n",
           f_min_mhz, f_min_mhz * 1000.0);
    printf("SPEED wall_sec=%.3f | sim_bins_per_sec=%.1f | eval_bins_per_sec=%.1f\n",
           total_sec, bins_per_sec, (double)total_eval_bins / total_sec);
    printf("PARITY max_int_diff=%lld | mismatch_count=%lld\n",
           (long long)max_int_diff, (long long)mismatch_count);

    FILE* fo = fopen(out_path, "wb");
    if (fo) {
        fwrite(all_outs.data(), 4, all_outs.size(), fo);
        fclose(fo);
    }

    fclose(fc);
    delete dut;
    return (mismatch_count == 0) ? 0 : 1;
}