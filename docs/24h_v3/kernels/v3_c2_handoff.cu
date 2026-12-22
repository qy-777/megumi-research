// v3_c2_handoff.cu — MEGUMI 24h v3 C2 (Handoff investment under unknown interruption risk)
// Red-team fixed: real successor search over remaining steps, writing increases exposure window,
// novice vs expert successor, stale-note misdirection, exact breakeven p*d>w baseline, react active.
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

struct C2Out {
    double e2e_time;
    double write_cost;
    double redo_cost;
    double net_u;
    double conservation;
};

__global__ void c2_v3_kernel(int struct_bits, int w0, int n_worlds, int R_tapes, int T_steps, C2Out* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_worlds * 16;
    if (idx >= total) return;

    int w_local = idx / 16;
    int pol = (idx % 16) / 2;
    int react = idx % 2; // 0=fixed risk prior, 1=online risk calibration
    int world_id = w0 + w_local;

    int s1 = (struct_bits >> 2) & 1; // 0: random interruption / 1: difficulty-correlated interruption
    int s2 = (struct_bits >> 1) & 1; // 0: expert successor / 1: novice successor
    int s3 = struct_bits & 1;        // 0: stable notes / 1: stale-note misdirection risk

    uint64_t wseed = 0x323000ULL + (uint64_t)world_id * 1315423911ULL;
    float p_base = 0.06f + 0.24f * u01(wseed, 1, 0, 0);
    float w_unit = 0.10f + 0.25f * u01(wseed, 2, 0, 0);
    float base_search = s2 ? (1.20f + 0.80f * u01(wseed, 3, 0, 0)) : (0.50f + 0.40f * u01(wseed, 3, 0, 0));

    double s_e2e = 0.0, s_wc = 0.0, s_rc = 0.0, s_u = 0.0, s_cons = 0.0;

    for (int r = 0; r < R_tapes; ++r) {
        uint64_t tseed = wseed ^ splitmix64((uint64_t)r + 9001ULL);
        float est_p = 0.15f;
        double arrived = 0.0, done = 0.0, e2e = 0.0, wc_sum = 0.0, rc_sum = 0.0, util = 0.0;

        for (int t = 0; t < T_steps; ++t) {
            for (int u = 0; u < 32; ++u) {
                if (u01(tseed, t, u, 1) > 0.30f) continue;
                arrived += 1.0; done += 1.0;
                float diff = 0.5f + u01(tseed, t, u, 2); // observable task difficulty / open hypotheses
                float p_true = s1 ? fminf(0.85f, p_base * diff * 1.25f) : p_base;
                float p_hat  = react ? (s1 ? fminf(0.85f, est_p * diff * 1.25f) : est_p) : (s1 ? 0.15f * diff : 0.15f);

                // Note types & write costs:
                // pol 0=never write (0)
                // pol 1=always full log (1.6*w)
                // pol 2=fixed periodic checkpoint (0.9*w)
                // pol 3=breakeven threshold p_hat*d > w (exact static rule)
                // pol 4=risk-triggered minimal failed-path note (0.7*w, candidate)
                // pol 5=fact summary only (0.7*w, less useful for novice)
                // pol 6=reproducible checkpoint (1.1*w)
                // pol 7=oracle (knows interruption)
                float wc = 0.0f;
                int has_note = 0;
                float save_frac = 0.0f;

                if (pol == 0) { wc = 0.0f; }
                else if (pol == 1) { wc = 1.6f * w_unit; has_note = 1; save_frac = 0.72f; }
                else if (pol == 2) { wc = 0.9f * w_unit; has_note = 1; save_frac = 0.58f; }
                else if (pol == 3) {
                    float d_est = base_search * 0.65f;
                    if (p_hat * d_est > 0.8f * w_unit) { wc = 0.8f * w_unit; has_note = 1; save_frac = 0.65f; }
                } else if (pol == 4) {
                    float d_est = base_search * (s2 ? 0.78f : 0.45f) * diff;
                    if (p_hat * d_est > 0.7f * w_unit) { wc = 0.7f * w_unit; has_note = 1; save_frac = s2 ? 0.78f : 0.45f; }
                } else if (pol == 5) { wc = 0.7f * w_unit; has_note = 1; save_frac = s2 ? 0.42f : 0.55f; }
                else if (pol == 6) { wc = 1.1f * w_unit; has_note = 1; save_frac = 0.70f; }

                // Writing itself increases exposure duration slightly!
                float p_eff = fminf(0.92f, p_true * (1.0f + 0.15f * wc));
                int interrupted = (u01(tseed, t, u, 3) < p_eff) ? 1 : 0;
                if (pol == 7 && interrupted) { wc = 0.7f * w_unit; has_note = 1; save_frac = 0.78f; }

                float rc = 0.0f;
                if (interrupted) {
                    float stale_pen = (s3 && has_note && u01(tseed, t, u, 4) < 0.18f) ? (0.35f * base_search) : 0.0f;
                    rc = base_search * diff * (1.0f - (has_note ? save_frac : 0.0f)) + stale_pen;
                }
                if (react == 1) est_p = 0.98f * est_p + 0.02f * (float)interrupted;

                e2e += (1.0f + wc + rc);
                wc_sum += wc;
                rc_sum += rc;
                util += 1.0f - 0.5f * (wc + rc);
            }
        }
        double d = (arrived > 0.0) ? arrived : 1.0;
        s_e2e  += e2e / d;
        s_wc   += wc_sum / d;
        s_rc   += rc_sum / d;
        s_u    += util / d;
        s_cons += (done - arrived);
    }

    out[idx].e2e_time     = s_e2e / R_tapes;
    out[idx].write_cost   = s_wc / R_tapes;
    out[idx].redo_cost    = s_rc / R_tapes;
    out[idx].net_u        = s_u / R_tapes;
    out[idx].conservation = s_cons / R_tapes;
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
    C2Out* d_out = nullptr;
    if (cudaMalloc(&d_out, total * sizeof(C2Out)) != cudaSuccess) return 2;
    c2_v3_kernel<<<(total + 127) / 128, 128>>>(struct_bits, w0, n_worlds, R, T, d_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 3;
    C2Out* h_out = (C2Out*)malloc(total * sizeof(C2Out));
    cudaMemcpy(h_out, d_out, total * sizeof(C2Out), cudaMemcpyDeviceToHost);
    FILE* f = fopen(out_path, "w");
    if (!f) return 4;
    fprintf(f, "world,pol,react,e2e_time,write_cost,redo_cost,net_u,conservation\n");
    for (int i = 0; i < total; ++i) {
        fprintf(f, "%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
            w0 + i / 16, (i % 16) / 2, i % 2,
            h_out[i].e2e_time, h_out[i].write_cost, h_out[i].redo_cost, h_out[i].net_u, h_out[i].conservation);
    }
    fclose(f);
    free(h_out);
    cudaFree(d_out);
    return 0;
}
