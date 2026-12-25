// Generates a deterministic 28-case (36,750 cal + 68,932 eval = 105,682 bins)
// bit-exact regression vector matching DANDI:000954 dimensions and computes
// the bit-exact golden reference Q12 output (482,524 int32 values) to verify
// Vbci_ternary_core (including the h_swap_pend h[127] bank-swap fix).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>
#include <algorithm>

static constexpr int C_CH  = 176;
static constexpr int H_DIM = 128;
static constexpr int OUT_D = 7;
static constexpr uint32_t S_WX[3] = {2669, 3225, 2301};
static constexpr uint32_t S_UH[3] = {3518, 3852, 3123};
static constexpr uint32_t S_WO    = 2942;
static constexpr int32_t MAD_FLOOR_Q16 = 3932;

static inline int32_t sym_shr(int32_t v, int k) {
    return (v < 0) ? -((-v) >> k) : (v >> k);
}
static inline int16_t clamp_q12(int32_t v) {
    if (v > 16384) return 16384;
    if (v < -16384) return -16384;
    return (int16_t)v;
}
static inline uint16_t sigmoid_q15(int32_t x) {
    int32_t ax = (x < 0) ? -x : x;
    uint16_t pos;
    if (ax < 4096) pos = (uint16_t)(16384 + (ax << 1));
    else if (ax < 10240) pos = (uint16_t)(24576 + (ax - 4096));
    else if (ax < 18432) pos = (uint16_t)(30720 + ((ax - 10240) >> 2));
    else pos = 32767;
    return (x < 0) ? (uint16_t)(32768 - pos) : pos;
}
static inline int32_t tanh_q15(int32_t x) {
    int32_t xc = std::max(-18432, std::min(18432, x));
    uint16_t s = sigmoid_q15(xc << 1);
    int32_t y = ((int32_t)s << 1) - 32768;
    return std::max(-32767, std::min(32767, y));
}
static inline int32_t restoring_div_q12(int32_t dq8, uint32_t den8) {
    bool neg = dq8 < 0;
    uint32_t rem = (uint32_t)(neg ? -dq8 : dq8);
    if ((uint64_t)rem >= ((uint64_t)den8 << 2)) return neg ? -16384 : 16384;
    uint32_t q = 0;
    if ((uint64_t)rem >= ((uint64_t)den8 << 1)) { q |= (1u << 13); rem -= (den8 << 1); }
    if (rem >= den8) { q |= (1u << 12); rem -= den8; }
    for (int bit = 11; bit >= 0; --bit) {
        uint64_t r1 = (uint64_t)rem << 1;
        if (r1 >= den8) { q |= (1u << bit); rem = (uint32_t)(r1 - den8); }
        else rem = (uint32_t)r1;
    }
    return neg ? -(int32_t)q : (int32_t)q;
}
static inline int32_t matvec_row(const uint8_t* w, int row, int cols, const int16_t* vec) {
    int32_t acc = 0;
    int base = row * (cols / 4);
    for (int b = 0; b < cols / 4; ++b) {
        uint8_t byte = w[base + b];
        for (int l = 0; l < 4; ++l) {
            uint8_t c = (byte >> (l * 2)) & 3u;
            int32_t v = vec[b * 4 + l];
            if (c == 1) acc += v;
            else if (c == 2) acc -= v;
        }
    }
    return acc;
}

struct XorShift32 {
    uint32_t s = 0xC0DEC0DEu;
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
};

int main() {
    XorShift32 rng;
    // 1. Deterministic packed ternary weight ROM (29,408 B = 7,352 u32 words)
    std::vector<uint8_t> rom_bytes(29408);
    for (size_t i = 0; i < rom_bytes.size(); ++i) {
        uint8_t b = 0;
        for (int l = 0; l < 4; ++l) {
            uint32_t r = rng.next() % 3; // 0->0, 1->+1, 2->-1
            b |= (uint8_t)(r << (l * 2));
        }
        rom_bytes[i] = b;
    }
    FILE* fr = fopen("weight_rom.bin", "wb");
    fwrite(rom_bytes.data(), 1, rom_bytes.size(), fr);
    fclose(fr);

    // 2. Biases written in ternary_real_model_data.rs format
    int16_t bias[391];
    for (int i = 0; i < 391; ++i) bias[i] = (int16_t)((int32_t)(rng.next() % 4096) - 2048);
    {
        std::ofstream ofs("ternary_real_model_data.rs");
        auto dump = [&](const char* name, int off, int n) {
            ofs << "pub static " << name << ": [i16; " << n << "] = [";
            for (int i = 0; i < n; ++i) { if (i) ofs << ","; ofs << bias[off + i]; }
            ofs << "];\n";
        };
        dump("BZ_Q12", 0, 128);
        dump("BR_Q12", 128, 128);
        dump("BN_Q12", 256, 128);
        dump("BO_Q12", 384, 7);
    }

    // 3. 28 cases summing to exactly 36,750 cal bins + 68,932 eval bins (exact DANDI:000954 counts)
    const uint32_t n_cases = 28;
    std::vector<uint32_t> cal_counts(n_cases, 36750 / n_cases);
    cal_counts[0] += 36750 % n_cases;
    std::vector<uint32_t> ev_counts(n_cases, 68932 / n_cases);
    ev_counts[0] += 68932 % n_cases;

    FILE* fc = fopen("ternary_real_cases.bin", "wb");
    fwrite(&n_cases, 4, 1, fc);

    std::vector<int32_t> golden_outs;
    golden_outs.reserve(68932 * OUT_D);

    const uint8_t* WZ = rom_bytes.data() + 0;
    const uint8_t* WR = rom_bytes.data() + 5632;
    const uint8_t* WN = rom_bytes.data() + 11264;
    const uint8_t* UZ = rom_bytes.data() + 16896;
    const uint8_t* UR = rom_bytes.data() + 20992;
    const uint8_t* UN = rom_bytes.data() + 25088;
    const uint8_t* WO = rom_bytes.data() + 29184;

    for (uint32_t ci = 0; ci < n_cases; ++ci) {
        uint32_t n_cal = cal_counts[ci], n_ev = ev_counts[ci];
        fwrite(&n_cal, 4, 1, fc);
        fwrite(&n_ev, 4, 1, fc);

        int32_t init_mu[C_CH], init_mad[C_CH], mu[C_CH], mad[C_CH], mf[C_CH];
        uint8_t alive0[C_CH], was_act[C_CH];
        uint16_t zrun[C_CH] = {0};
        for (int c = 0; c < C_CH; ++c) {
            init_mu[c] = (int32_t)((rng.next() % 5) << 16);
            init_mad[c] = (int32_t)(MAD_FLOOR_Q16 + (rng.next() % 65536));
            alive0[c] = (c % 19 == 0) ? 0 : 1;
            was_act[c] = (c % 7 == 0) ? 1 : 0;
            mu[c] = init_mu[c]; mad[c] = init_mad[c]; mf[c] = init_mad[c];
        }
        fwrite(init_mu, 4, C_CH, fc);
        fwrite(init_mad, 4, C_CH, fc);
        fwrite(alive0, 1, C_CH, fc);
        fwrite(was_act, 1, C_CH, fc);

        std::vector<int16_t> cal_q12(n_cal * C_CH);
        for (size_t i = 0; i < cal_q12.size(); ++i)
            cal_q12[i] = (int16_t)((int32_t)(rng.next() % 16384) - 8192);
        fwrite(cal_q12.data(), 2, cal_q12.size(), fc);

        std::vector<uint8_t> ev_u8(n_ev * C_CH);
        for (uint32_t t = 0; t < n_ev; ++t) {
            for (int c = 0; c < C_CH; ++c) {
                // Include dropout runs, bursts, and normal spikes
                if (c % 23 == 0 && t > 100) ev_u8[t * C_CH + c] = 0;
                else if (c % 31 == 0 && (t % 97 == 0)) ev_u8[t * C_CH + c] = 24;
                else ev_u8[t * C_CH + c] = (uint8_t)(rng.next() % 6);
            }
        }
        fwrite(ev_u8.data(), 1, ev_u8.size(), fc);

        int16_t h[H_DIM] = {0}, h_next[H_DIM] = {0}, x_q12[C_CH] = {0};

        auto run_gru = [&]() {
            for (int i = 0; i < H_DIM; ++i) {
                int32_t px_z = (int32_t)((((int64_t)(matvec_row(WZ, i, C_CH, x_q12) >> 5)) * S_WX[0]) >> 10);
                int32_t ph_z = (int32_t)((((int64_t)(matvec_row(UZ, i, H_DIM, h) >> 5)) * S_UH[0]) >> 13);
                uint16_t z = sigmoid_q15(px_z + ph_z + bias[i]);

                int32_t px_r = (int32_t)((((int64_t)(matvec_row(WR, i, C_CH, x_q12) >> 5)) * S_WX[1]) >> 10);
                int32_t ph_r = (int32_t)((((int64_t)(matvec_row(UR, i, H_DIM, h) >> 5)) * S_UH[1]) >> 13);
                uint16_t r = sigmoid_q15(px_r + ph_r + bias[128 + i]);

                int32_t px_n = (int32_t)((((int64_t)(matvec_row(WN, i, C_CH, x_q12) >> 5)) * S_WX[2]) >> 10);
                int32_t ph_n0 = (int32_t)((((int64_t)(matvec_row(UN, i, H_DIM, h) >> 5)) * S_UH[2]) >> 13);
                int32_t ph_n = (int32_t)(((int64_t)ph_n0 * r) >> 15);
                int32_t n = tanh_q15(px_n + ph_n + bias[256 + i]);

                int32_t t1 = (int32_t)((int64_t)(32768 - z) * h[i]);
                int32_t t2 = (int32_t)((int64_t)z * n);
                h_next[i] = (int16_t)((t1 + t2) >> 15);
            }
            memcpy(h, h_next, sizeof(h));
        };

        for (uint32_t t = 0; t < n_cal; ++t) {
            memcpy(x_q12, &cal_q12[t * C_CH], C_CH * 2);
            run_gru();
        }
        for (uint32_t t = 0; t < n_ev; ++t) {
            for (int c = 0; c < C_CH; ++c) {
                uint8_t spk = ev_u8[t * C_CH + c];
                int32_t xs = ((int32_t)spk) << 16;
                uint16_t zn = (spk == 0) ? ((zrun[c] == 0xFFFF) ? 0xFFFF : (uint16_t)(zrun[c] + 1)) : 0;
                bool dropped = was_act[c] && (zn > 75);
                int32_t d0 = xs - init_mu[c];
                int32_t dev0 = d0 < 0 ? -d0 : d0;
                int32_t mfn = mf[c] + sym_shr(dev0 - mf[c], 6);

                int32_t delta = xs - mu[c];
                int32_t lim3 = (mad[c] << 1) + mad[c];
                int32_t dc = std::max(-lim3, std::min(lim3, delta));
                int32_t mun = dropped ? mu[c] : (mu[c] + sym_shr(dc, 11));

                int32_t dcur = xs - mun;
                int32_t dabs = dcur < 0 ? -dcur : dcur;
                int32_t lim4 = mad[c] << 2;
                int32_t ecap = std::min(dabs, lim4);
                int32_t mraw = mad[c] + sym_shr(ecap - mad[c], 11);
                int32_t madn = dropped ? mad[c] : std::max(MAD_FLOOR_Q16, mraw);

                int32_t dq8 = dcur >> 8;
                int32_t m8 = madn >> 8;
                uint32_t den8 = (m8 < 16) ? 16u : (uint32_t)m8;
                int32_t q = restoring_div_q12(dq8, den8);

                int32_t im5 = (init_mad[c] << 2) + init_mad[c];
                int32_t im3 = (init_mad[c] << 1) + init_mad[c];
                int32_t qg = (!alive0[c] || dropped) ? 0 :
                             (mfn > im5) ? sym_shr(q, 3) :
                             (mfn > im3) ? sym_shr(q, 2) : q;

                mu[c] = mun; mad[c] = madn; mf[c] = mfn; zrun[c] = zn;
                x_q12[c] = clamp_q12(qg);
            }
            run_gru();
            for (int j = 0; j < OUT_D; ++j) {
                int32_t acc = matvec_row(WO, j, H_DIM, h);
                int32_t out = (int32_t)((((int64_t)(acc >> 5)) * S_WO) >> 13) + bias[384 + j];
                golden_outs.push_back(out);
            }
        }
    }
    fclose(fc);
    FILE* fg = fopen("golden_out_q12.bin", "wb");
    fwrite(golden_outs.data(), 4, golden_outs.size(), fg);
    fclose(fg);
    printf("GOLDEN_GENERATED cases=%u eval_outs=%zu\n", n_cases, golden_outs.size());
    return 0;
}