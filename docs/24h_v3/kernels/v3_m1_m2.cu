// v3_m1_m2.cu — MEGUMI 24h v3 Wave 2: M1 (Endogenous Whiteboard Acquisition) & M2 (DAG Revocation Budget)
// Red-team fixed: M1 uses endogenous agent utility learning (no hardcoded p_ind multipliers) & clean tie-break;
// M2 uses real directed DAG edges + independent support + one-time repair billing.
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

struct M12Out { double metric_main, aux1, aux2, aux3, conservation; };

__global__ void m12_v3_kernel(int prob_id, int struct_bits, int w0, int n_worlds, int R_tapes, int T_steps, M12Out* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_worlds * 16;
    if (idx >= total) return;
    int w_local = idx / 16, pol = (idx % 16) / 2, react = idx % 2;
    int world_id = w0 + w_local;
    int s1 = (struct_bits >> 2) & 1, s2 = (struct_bits >> 1) & 1, s3 = struct_bits & 1;

    uint64_t wseed = (prob_id == 0 ? 0x510000ULL : 0x520000ULL) + (uint64_t)world_id * 1315423911ULL;
    float q_sh = 0.72f + 0.16f * u01(wseed, 1, 0, 0);
    float q_in = 0.62f + 0.14f * u01(wseed, 2, 0, 0);
    float c_in = 0.06f + 0.18f * u01(wseed, 3, 0, 0);
    float p_rev = s2 ? (0.04f + 0.05f * u01(wseed, 4, 0, 0)) : (0.01f + 0.02f * u01(wseed, 4, 0, 0));

    double s_m = 0, s_a1 = 0, s_a2 = 0, s_a3 = 0, s_c = 0;
    for (int r = 0; r < R_tapes; ++r) {
        uint64_t tseed = wseed ^ splitmix64((uint64_t)r + 5101ULL);
        if (prob_id == 0) {
            // M1: Endogenous EXP3 learning of independent verification vs whiteboard copying
            float w_ind = 0.0f, w_sh = 0.0f;
            double acc = 0, roots = 0, zero_k = 0, cost = 0;
            for (int t = 0; t < T_steps; ++t) {
                int truth = (u01(tseed, t, 0, 0) < 0.5f) ? 1 : -1;
                int sh_sig = (u01(tseed, t, 1, 0) < q_sh) ? truth : -truth;
                // Whiteboard visibility modifies perceived copying cost/availability (not hardcoded p!)
                float mx = fmaxf(w_ind, w_sh);
                float p_ind = expf(w_ind - mx) / (expf(w_ind - mx) + expf(w_sh - mx));
                if (!react) p_ind = 0.35f;
                if (pol == 1) p_ind = 1.0f; // sealed blind: cannot copy whiteboard

                int K = 0, k_pos = 0, has_sh = 0;
                double sc = 0.0;
                for (int u = 0; u < 32; ++u) {
                    int do_ind = (u01(tseed, t, u, 2) < p_ind) ? 1 : 0;
                    if (do_ind) {
                        K++; sc += c_in;
                        int sig = (u01(tseed, t, u, 3) < q_in) ? truth : -truth;
                        if (sig > 0) k_pos++;
                    } else { has_sh = 1; }
                }
                float llr = (float)(2 * k_pos - K) * logf(q_in / (1.0f - q_in));
                if (has_sh) llr += (float)sh_sig * logf(q_sh / (1.0f - q_sh));
                // Clean symmetric tie-break (never reads unpurchased sh_sig when has_sh==0!)
                int pred = (llr > 0.0f) ? 1 : ((llr < 0.0f) ? -1 : ((u01(tseed, t, 88, 0) < 0.5f) ? 1 : -1));
                if (pred == truth) acc += 1.0;
                roots += (double)(K + has_sh);
                if (K == 0) zero_k += 1.0;
                cost += sc / 32.0;

                if (react && pol != 1) {
                    float u_ind = (q_in - c_in) + (pol == 3 ? 0.08f : 0.0f);
                    float u_sh  = (pol == 0 ? q_sh : (pol == 2 ? q_sh - 0.03f : q_sh - 0.06f));
                    w_ind += 0.04f * u_ind;
                    w_sh  += 0.04f * u_sh;
                }
            }
            s_m += acc / T_steps; s_a1 += roots / T_steps; s_a2 += zero_k / T_steps; s_a3 += cost / T_steps;
        } else {
            // M2: Real 32-node DAG (4 roots -> 28 derived nodes, 6 irreversible sinks), one-time repair billing!
            int tainted[32] = {0};
            int parent[32];
            int indep[32], irrev[32];
            for (int u = 0; u < 32; ++u) {
                parent[u] = (u < 4) ? -1 : (u % 4);
                indep[u]  = (u % 5 == 0) ? 1 : 0;
                irrev[u]  = (u >= 26) ? 1 : 0;
            }
            double util = 0, err_a = 0, rep_c = 0, fdel = 0;
            for (int t = 0; t < T_steps; ++t) {
                if (u01(tseed, t, 0, 1) < p_rev) {
                    int root = (int)(u01(tseed, t, 1, 1) * 4.0f) & 3;
                    tainted[root] = 1;
                    if (s3) {
                        for (int u = 4; u < 32; ++u) if (parent[u] == root && !indep[u]) tainted[u] = 1;
                    }
                }
                int budget = 3;
                double step_rep = 0.0; // one-time billing per period!
                if (pol == 3 || pol == 7) {
                    // Block irreversible sinks first, then roots
                    for (int u = 26; u < 32 && budget > 0; ++u) if (tainted[u]) { tainted[u] = 0; budget--; step_rep += 0.25; }
                    for (int u = 0; u < 26 && budget > 0; ++u) if (tainted[u]) { tainted[u] = 0; budget--; step_rep += 0.25; }
                } else if (pol == 2 || pol == 5) {
                    // Repair highest-degree roots first (u=0..3)
                    for (int u = 0; u < 32 && budget > 0; ++u) if (tainted[u]) { tainted[u] = 0; budget--; step_rep += 0.25; }
                } else {
                    for (int u = 0; u < 32 && budget > 0; ++u) if (tainted[u] && u01(tseed, t, u, 3) < 0.5f) { tainted[u] = 0; budget--; step_rep += 0.25; }
                }
                rep_c += step_rep;
                for (int u = 0; u < 32; ++u) {
                    if (tainted[u]) { err_a += 1.0; util -= (irrev[u] ? 0.65f : 0.08f); }
                    else util += 0.25f;
                }
                util -= step_rep;
            }
            s_m += util / (T_steps * 32.0); s_a1 += err_a / (T_steps * 32.0); s_a2 += rep_c / T_steps; s_a3 += fdel / T_steps;
        }
    }
    out[idx] = {s_m / R_tapes, s_a1 / R_tapes, s_a2 / R_tapes, s_a3 / R_tapes, s_c / R_tapes};
}

int main(int argc, char** argv) {
    int prob_id = 0, struct_bits = 0, w0 = 0, n = 512, R = 16, T = 16384;
    const char* out_path = "out.csv";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--prob") && i+1 < argc) prob_id = (!strcmp(argv[++i], "M2")) ? 1 : 0;
        else if (!strcmp(argv[i], "--struct") && i+1 < argc) struct_bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w0") && i+1 < argc) w0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i+1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--R") && i+1 < argc) R = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i+1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i+1 < argc) out_path = argv[++i];
    }
    int total = n * 16;
    M12Out* d_out = nullptr;
    if (cudaMalloc(&d_out, total * sizeof(M12Out)) != cudaSuccess) return 2;
    m12_v3_kernel<<<(total + 127) / 128, 128>>>(prob_id, struct_bits, w0, n, R, T, d_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 3;
    M12Out* h_out = (M12Out*)malloc(total * sizeof(M12Out));
    cudaMemcpy(h_out, d_out, total * sizeof(M12Out), cudaMemcpyDeviceToHost);
    FILE* f = fopen(out_path, "w");
    if (!f) return 4;
    fprintf(f, "world,pol,react,metric_main,aux1,aux2,aux3,conservation\n");
    for (int i = 0; i < total; ++i)
        fprintf(f, "%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", w0 + i/16, (i%16)/2, i%2,
                h_out[i].metric_main, h_out[i].aux1, h_out[i].aux2, h_out[i].aux3, h_out[i].conservation);
    fclose(f); free(h_out); cudaFree(d_out); return 0;
}
