// v3_h3_audit.cu — MEGUMI 24h v3 H3 (Audit Queue): Red-team fixed!
// Fixes: exact marginal value g = p*f*(1+c) - (1-p)*b*(1+c/2), idle allowed when g<=0,
// dual hard constraint (<=10 signoffs AND human minutes), equalized steady/bursty load (0.65),
// s3 correlated vs independent error, react=0 strictly frozen (no learning), CUDA error check.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <stdint.h>

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__device__ __forceinline__ float u01(uint64_t seed, uint64_t a, uint64_t b, uint64_t c) {
    uint64_t h = splitmix64(seed ^ splitmix64(a * 0x9e3779b97f4a7c15ULL + b * 0x517cc1b727220a95ULL + c));
    return (float)((h >> 40) & 0xFFFFFF) * (1.0f / 16777216.0f);
}

struct H3Out {
    double net_u;
    double major_miss;
    double signoffs_used;
    double minutes_used;
    double conservation;
};

__global__ void h3_v3_kernel(int struct_bits, int w0, int n_worlds, int R_tapes, int T_steps, H3Out* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_worlds * 16;
    if (idx >= total) return;

    int w_local = idx / 16;
    int pol = (idx % 16) / 2;
    int react = idx % 2; // 0=frozen initial estimates, 1=adaptive online learning
    int world_id = w0 + w_local;

    int s1 = (struct_bits >> 2) & 1; // 0: steady (0.65) / 1: bursty (mean 0.65: 0.95 for 4/16, 0.55 for 12/16)
    int s2 = (struct_bits >> 1) & 1; // 0: delayed full truth / 1: selective label (only signed visible)
    int s3 = struct_bits & 1;        // 0: correlated group shock / 1: independent item errors

    uint64_t wseed = 0x303000ULL + (uint64_t)world_id * 1315423911ULL;
    float fam_err[4], fam_fix[4], fam_cost[4], fam_min[4];
    float b_mis = 0.04f; // human false-break rate
    for (int g = 0; g < 4; ++g) {
        fam_err[g]  = 0.05f + 0.35f * u01(wseed, 10 + g, 0, 0);
        fam_fix[g]  = 0.25f + 0.65f * u01(wseed, 20 + g, 0, 0);
        fam_cost[g] = 1.0f  + 3.5f  * u01(wseed, 30 + g, 0, 0);
        fam_min[g]  = 0.8f  + 0.8f  * u01(wseed, 40 + g, 0, 0);
    }
    float min_cap = 11.0f; // hard human-minute budget per period

    double s_u = 0.0, s_miss = 0.0, s_sig = 0.0, s_min = 0.0, s_cons = 0.0;

    for (int r = 0; r < R_tapes; ++r) {
        uint64_t tseed = wseed ^ splitmix64((uint64_t)r + 7001ULL);
        float est_err[4] = {0.20f, 0.20f, 0.20f, 0.20f};
        float est_fix[4] = {0.55f, 0.55f, 0.55f, 0.55f};
        float seen[4]    = {1.0f, 1.0f, 1.0f, 1.0f};

        double arrived = 0.0, handled = 0.0, util = 0.0, miss = 0.0, sig_cnt = 0.0, min_cnt = 0.0;

        for (int t = 0; t < T_steps; ++t) {
            int shift = (t >= 8192 && t < 12288) ? 1 : 0;
            float arr_p = s1 ? ((t % 16 < 4) ? 0.95f : 0.55f) : 0.65f; // exact same mean 0.65!
            int grp_shock[4];
            for (int g = 0; g < 4; ++g) grp_shock[g] = (u01(tseed, t, 90 + g, 0) < 0.20f) ? 1 : 0;

            float scores[32];
            int active[32], is_err[32], grp[32];
            for (int u = 0; u < 32; ++u) {
                int g = u / 8;
                int g_eff = shift ? (3 - g) : g;
                active[u] = (u01(tseed, t, u, 1) < arr_p) ? 1 : 0;
                grp[u] = g;
                float pe = fam_err[g_eff];
                if (!s3) pe = grp_shock[g_eff] ? fminf(0.95f, pe * 2.2f) : (pe * 0.70f);
                is_err[u] = (active[u] && u01(tseed, t, u, 2) < pe) ? 1 : 0;
                if (!active[u]) { scores[u] = -1e9f; continue; }
                arrived += 1.0;

                float p = est_err[g], f = est_fix[g], c = fam_cost[g], m = fam_min[g];
                // Exact marginal value per unit minute: g = p*f*(1+c) - (1-p)*b*(1+c/2)
                float g_val = p * f * (1.0f + c) - (1.0f - p) * b_mis * (1.0f + 0.5f * c);
                float g_per_min = g_val / m;
                float unc = 1.0f / sqrtf(seen[g]);

                if (pol == 0) scores[u] = p * c;                                  // highest risk
                else if (pol == 1) scores[u] = (g_val > 0.0f) ? g_per_min : -1e8f;// exact DeCCaF knapsack (idle if g<=0)
                else if (pol == 2) scores[u] = u01(tseed, t, u, 3);               // random
                else if (pol == 3) scores[u] = g_per_min + 0.40f * unc;           // candidate: marginal value + info value
                else if (pol == 4) scores[u] = g_per_min + 0.15f * unc;           // mild info value
                else if (pol == 5) scores[u] = (u01(tseed, t, u, 4) < 0.15f) ? 1e3f : g_per_min; // random pilot
                else if (pol == 6) scores[u] = g_val;                             // unweighted marginal value
                else {
                    float tg = fam_err[g_eff] * fam_fix[g_eff] * (1.0f + c) - (1.0f - fam_err[g_eff]) * b_mis * (1.0f + 0.5f * c);
                    scores[u] = (tg > 0.0f) ? (tg / m) : -1e8f;                   // true-parameter upper bound
                }
            }

            int picked[32] = {0};
            float rem_min = min_cap;
            int rem_sig = 10;
            for (int k = 0; k < 10 && rem_sig > 0; ++k) {
                int best = -1; float bv = -1e7f;
                for (int u = 0; u < 32; ++u) {
                    if (!picked[u] && active[u] && fam_min[grp[u]] <= rem_min && scores[u] > bv) {
                        bv = scores[u]; best = u;
                    }
                }
                if (best < 0) break;
                picked[best] = 1;
                rem_sig--;
                rem_min -= fam_min[grp[best]];
                sig_cnt += 1.0;
                min_cnt += fam_min[grp[best]];
            }

            for (int u = 0; u < 32; ++u) {
                if (!active[u]) continue;
                handled += 1.0;
                int g = grp[u], g_eff = shift ? (3 - g) : g;
                int err = is_err[u];
                if (picked[u]) {
                    int fixed = (err && u01(tseed, t, u, 5) < fam_fix[g_eff]) ? 1 : 0;
                    int fbreak = (!err && u01(tseed, t, u, 6) < b_mis) ? 1 : 0;
                    if (fixed) util += 1.0;
                    else if (err) { util -= fam_cost[g]; miss += 1.0; }
                    else if (fbreak) util -= 0.5f * fam_cost[g];
                    else util += 1.0;

                    if (react == 1) {
                        est_err[g] = 0.92f * est_err[g] + 0.08f * (float)err;
                        if (err) est_fix[g] = 0.92f * est_fix[g] + 0.08f * (float)fixed;
                        seen[g] += 1.0f;
                    }
                } else {
                    if (err) { util -= fam_cost[g]; miss += 1.0; }
                    else util += 1.0;
                    if (react == 1 && !s2) {
                        est_err[g] = 0.96f * est_err[g] + 0.04f * (float)err;
                        seen[g] += 0.5f;
                    }
                }
            }
        }
        double d = (arrived > 0.0) ? arrived : 1.0;
        s_u    += util / d;
        s_miss += miss / d;
        s_sig  += sig_cnt / T_steps;
        s_min  += min_cnt / T_steps;
        s_cons += (handled - arrived);
    }

    out[idx].net_u         = s_u / R_tapes;
    out[idx].major_miss    = s_miss / R_tapes;
    out[idx].signoffs_used = s_sig / R_tapes;
    out[idx].minutes_used  = s_min / R_tapes;
    out[idx].conservation  = s_cons / R_tapes;
}

int main(int argc, char** argv) {
    int struct_bits = 0, w0 = 0, n_worlds = 512, R = 16, T = 16384;
    const char* out_path = "out.csv";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--struct") && i+1 < argc) struct_bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w0") && i+1 < argc) w0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i+1 < argc) n_worlds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--R") && i+1 < argc) R = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i+1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i+1 < argc) out_path = argv[++i];
    }
    int total = n_worlds * 16;
    H3Out* d_out = nullptr;
    if (cudaMalloc(&d_out, total * sizeof(H3Out)) != cudaSuccess) return 2;
    h3_v3_kernel<<<(total + 127) / 128, 128>>>(struct_bits, w0, n_worlds, R, T, d_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 3;
    H3Out* h_out = (H3Out*)malloc(total * sizeof(H3Out));
    cudaMemcpy(h_out, d_out, total * sizeof(H3Out), cudaMemcpyDeviceToHost);
    FILE* f = fopen(out_path, "w");
    if (!f) return 4;
    fprintf(f, "world,pol,react,net_u,major_miss,signoffs_used,minutes_used,conservation\n");
    for (int i = 0; i < total; ++i) {
        fprintf(f, "%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
            w0 + i / 16, (i % 16) / 2, i % 2,
            h_out[i].net_u, h_out[i].major_miss, h_out[i].signoffs_used, h_out[i].minutes_used, h_out[i].conservation);
    }
    fclose(f);
    free(h_out);
    cudaFree(d_out);
    return 0;
}
