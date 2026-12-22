// v3_h1_h2.cu — MEGUMI 24h v3 Wave 2: H1 (Scoped Answer Reuse) & H2 (Lock Constraint vs Draft First)
// Red-team fixed: H1 has false-positive/false-negative classification + real wait queue;
// H2 fixes identical draft accuracy across policies and removes omniscient d_ok leakage.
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

struct H12Out { double metric_main, net_u, aux1, aux2, conservation; };

__global__ void h12_v3_kernel(int prob_id, int struct_bits, int w0, int n_worlds, int R_tapes, int T_steps, H12Out* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_worlds * 16;
    if (idx >= total) return;
    int w_local = idx / 16, pol = (idx % 16) / 2, react = idx % 2;
    int world_id = w0 + w_local;
    int s1 = (struct_bits >> 2) & 1, s2 = (struct_bits >> 1) & 1, s3 = struct_bits & 1;

    uint64_t wseed = (prob_id == 0 ? 0x410000ULL : 0x420000ULL) + (uint64_t)world_id * 1315423911ULL;
    float p_shared = s1 ? (0.45f + 0.40f * u01(wseed, 1, 0, 0)) : (0.10f + 0.15f * u01(wseed, 1, 0, 0));
    float p_exc    = 0.08f + 0.25f * u01(wseed, 2, 0, 0);
    float h_cap    = 4.0f + 6.0f * u01(wseed, 3, 0, 0);
    float ask_c    = 0.6f + 0.8f * u01(wseed, 4, 0, 0);
    float d_base   = 0.55f + 0.28f * u01(wseed, 5, 0, 0);
    float exc_l    = 1.2f + 2.0f * u01(wseed, 6, 0, 0);

    double s_m = 0, s_u = 0, s_a1 = 0, s_a2 = 0, s_c = 0;
    for (int r = 0; r < R_tapes; ++r) {
        uint64_t tseed = wseed ^ splitmix64((uint64_t)r + 4101ULL);
        double arrived = 0, solved = 0, failed = 0, hmin = 0, mis = 0, wait_q = 0, util = 0, dok_s = 0;
        float est_exc = 0.15f;
        for (int t = 0; t < T_steps; ++t) {
            float rem_h = h_cap;
            int bcast_ans = 0;
            for (int u = 0; u < 32; ++u) {
                if (u01(tseed, t, u, 1) > 0.45f) continue;
                arrived += 1.0;
                int is_sh  = (u01(tseed, t, u, 2) < p_shared) ? 1 : 0;
                int is_ex  = (u01(tseed, t, u, 3) < p_exc) ? 1 : 0;
                // Observable noisy classifier (cannot read true is_sh / is_ex!)
                int obs_sh = (u01(tseed, t, u, 8) < 0.82f) ? is_sh : (1 - is_sh);
                int obs_ex = (u01(tseed, t, u, 9) < 0.75f) ? is_ex : (1 - is_ex);
                float val  = 0.8f + 0.8f * u01(tseed, t, u, 4);

                if (prob_id == 0) {
                    int ok = 0;
                    if (pol == 0 || pol == 6) {
                        if (rem_h >= ask_c) { rem_h -= ask_c; hmin += ask_c; ok = 1; }
                        else { wait_q += 1.0; ok = (u01(tseed, t, u, 5) < d_base) ? 1 : 0; }
                    } else if (pol == 2) {
                        if (!bcast_ans && rem_h >= ask_c) { rem_h -= ask_c; hmin += ask_c; bcast_ans = 1; }
                        if (bcast_ans) { if (is_sh && !is_ex) ok = 1; else { ok = 0; mis += 1.0; } }
                        else { wait_q += 1.0; ok = (u01(tseed, t, u, 5) < d_base) ? 1 : 0; }
                    } else if (pol == 3 || pol == 7) {
                        if (obs_sh && !bcast_ans && rem_h >= ask_c) { rem_h -= ask_c; hmin += ask_c; bcast_ans = 1; }
                        if (obs_sh && bcast_ans) {
                            int do_chk = obs_ex || (react && est_exc > 0.22f);
                            if (do_chk && rem_h >= 0.45f * ask_c) { rem_h -= 0.45f * ask_c; hmin += 0.45f * ask_c; ok = 1; }
                            else if (is_sh && !is_ex) ok = 1;
                            else { ok = 0; mis += 1.0; }
                        } else if (rem_h >= ask_c) { rem_h -= ask_c; hmin += ask_c; ok = 1; }
                        else { wait_q += 1.0; ok = (u01(tseed, t, u, 5) < d_base) ? 1 : 0; }
                    } else {
                        if (obs_sh && !bcast_ans && rem_h >= ask_c) { rem_h -= ask_c; hmin += ask_c; bcast_ans = 1; }
                        if (obs_sh && bcast_ans) { ok = (is_sh && !is_ex) ? 1 : 0; if (!ok) mis += 1.0; }
                        else if (rem_h >= ask_c) { rem_h -= ask_c; hmin += ask_c; ok = 1; }
                        else { wait_q += 1.0; ok = (u01(tseed, t, u, 5) < d_base) ? 1 : 0; }
                    }
                    if (ok) { solved += 1.0; util += val; } else { failed += 1.0; util -= (is_ex ? exc_l : 0.5f); }
                    if (react) est_exc = 0.98f * est_exc + 0.02f * (float)(!ok && bcast_ans);
                } else {
                    // H2: Same base draft accuracy for all policies! No d_ok leakage!
                    int d_ok = (u01(tseed, t, u, 5) < d_base) ? 1 : 0;
                    dok_s += d_ok;
                    int final_ok = 0;
                    float my_h = 0.0f;
                    if (pol == 0) {
                        if (rem_h >= ask_c) { rem_h -= ask_c; my_h = ask_c; final_ok = (u01(tseed, t, u, 6) < 0.82f); }
                    } else if (pol == 1) {
                        final_ok = d_ok && (!is_ex || u01(tseed, t, u, 6) < 0.25f);
                    } else if (pol == 2 || pol == 5) {
                        if (rem_h >= 0.75f * ask_c) { rem_h -= 0.75f * ask_c; my_h = 0.75f * ask_c; final_ok = (d_ok || u01(tseed, t, u, 6) < 0.78f) && (!is_ex || u01(tseed, t, u, 7) < 0.85f); }
                        else final_ok = d_ok && !is_ex;
                    } else if (pol == 3) {
                        // Draft first, then decide whether to purchase independent evidence using ONLY observable obs_ex (not d_ok!)
                        int buy = (s2 && (obs_ex || (react && est_exc > 0.20f)) && rem_h >= 0.65f * ask_c) ? 1 : 0;
                        if (buy) { rem_h -= 0.65f * ask_c; my_h = 0.65f * ask_c; }
                        final_ok = d_ok ? (!is_ex || buy) : (buy && u01(tseed, t, u, 6) < 0.80f);
                    } else {
                        if (rem_h >= 0.85f * ask_c) { rem_h -= 0.85f * ask_c; my_h = 0.85f * ask_c; final_ok = (d_ok || u01(tseed, t, u, 6) < 0.75f) && (!is_ex || u01(tseed, t, u, 7) < 0.80f); }
                        else final_ok = d_ok && !is_ex;
                    }
                    hmin += my_h;
                    if (final_ok) { solved += 1.0; util += val - 0.20f * my_h; }
                    else { failed += 1.0; util -= (0.6f + 0.20f * my_h); }
                    if (react) est_exc = 0.98f * est_exc + 0.02f * (float)(!final_ok);
                }
            }
        }
        double d = (arrived > 0) ? arrived : 1.0;
        s_m  += (prob_id == 0 ? hmin / d : solved / d);
        s_u  += util / d;
        s_a1 += (prob_id == 0 ? 100.0 * mis / d : dok_s / d);
        s_a2 += wait_q / d;
        s_c  += (solved + failed - arrived);
    }
    out[idx] = {s_m / R_tapes, s_u / R_tapes, s_a1 / R_tapes, s_a2 / R_tapes, s_c / R_tapes};
}

int main(int argc, char** argv) {
    int prob_id = 0, struct_bits = 0, w0 = 0, n = 512, R = 16, T = 16384;
    const char* out_path = "out.csv";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--prob") && i+1 < argc) prob_id = (!strcmp(argv[++i], "H2")) ? 1 : 0;
        else if (!strcmp(argv[i], "--struct") && i+1 < argc) struct_bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w0") && i+1 < argc) w0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i+1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--R") && i+1 < argc) R = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i+1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i+1 < argc) out_path = argv[++i];
    }
    int total = n * 16;
    H12Out* d_out = nullptr;
    if (cudaMalloc(&d_out, total * sizeof(H12Out)) != cudaSuccess) return 2;
    h12_v3_kernel<<<(total + 127) / 128, 128>>>(prob_id, struct_bits, w0, n, R, T, d_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 3;
    H12Out* h_out = (H12Out*)malloc(total * sizeof(H12Out));
    cudaMemcpy(h_out, d_out, total * sizeof(H12Out), cudaMemcpyDeviceToHost);
    FILE* f = fopen(out_path, "w");
    if (!f) return 4;
    fprintf(f, "world,pol,react,metric_main,net_u,aux1,aux2,conservation\n");
    for (int i = 0; i < total; ++i)
        fprintf(f, "%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", w0 + i/16, (i%16)/2, i%2,
                h_out[i].metric_main, h_out[i].net_u, h_out[i].aux1, h_out[i].aux2, h_out[i].conservation);
    fclose(f); free(h_out); cudaFree(d_out); return 0;
}
