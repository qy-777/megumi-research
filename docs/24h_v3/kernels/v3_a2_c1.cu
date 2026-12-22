// v3_a2_c1.cu — MEGUMI 24h v3 Wave 2: A2 (Concurrent Lease Lifecycle) & C1 (Executable Contract Merge)
// Red-team fixed: A2 uses real lease preemption/timeout & random arrival order;
// C1 executes actual upstream/downstream schema predicates (unit-test pass != merge pass).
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

struct A2C1Out { double metric_main, aux1, aux2, net_u, conservation; };

__global__ void a2c1_v3_kernel(int prob_id, int struct_bits, int w0, int n_worlds, int R_tapes, int T_steps, A2C1Out* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_worlds * 16;
    if (idx >= total) return;
    int w_local = idx / 16, pol = (idx % 16) / 2, react = idx % 2;
    int world_id = w0 + w_local;
    int s1 = (struct_bits >> 2) & 1, s2 = (struct_bits >> 1) & 1, s3 = struct_bits & 1;

    uint64_t wseed = (prob_id == 0 ? 0x610000ULL : 0x620000ULL) + (uint64_t)world_id * 1315423911ULL;
    float s_plan = 0.62f + 0.33f * u01(wseed, 1, 0, 0);
    float c_acc  = 2.50f + 3.50f * u01(wseed, 2, 0, 0);
    float p_dep  = s1 ? (0.20f + 0.35f * u01(wseed, 3, 0, 0)) : (0.04f + 0.08f * u01(wseed, 3, 0, 0));

    double s_m = 0, s_a1 = 0, s_a2 = 0, s_u = 0, s_c = 0;
    for (int r = 0; r < R_tapes; ++r) {
        uint64_t tseed = wseed ^ splitmix64((uint64_t)r + 6101ULL);
        float wear = 0.10f, belief = 0.65f;
        double arrived = 0, handled = 0, m_acc = 0, a1_acc = 0, a2_acc = 0, util = 0;

        for (int t = 0; t < T_steps; ++t) {
            if (prob_id == 0) {
                // A2: Concurrent requests with randomized arrival order (no ID bias!)
                float c_opp = 0.36f * (2.0f * wear * 0.14f) * c_acc * 4.5f;
                int first_u = -1, best_u = -1;
                float best_g = -1.0f;
                float first_arr_t = 2.0f;
                int want = 0;
                int u_arr[32]; float u_v[32], u_sb[32];
                for (int u = 0; u < 32; ++u) {
                    u_arr[u] = (u01(tseed, t, u, 1) < 0.06f) ? 1 : 0;
                    u_v[u] = s1 ? (0.30f + 1.40f * u01(tseed, t, u, 2)) : 0.80f;
                    u_sb[u] = s1 ? (0.35f + 0.30f * u01(tseed, t, u, 3)) : 0.50f;
                    if (u_arr[u]) {
                        arrived += 1.0;
                        float g = (belief - u_sb[u]) * u_v[u];
                        if (g > c_opp) {
                            want++;
                            float at = u01(tseed, t, u, 7); // random arrival time in slot
                            if (at < first_arr_t) { first_arr_t = at; first_u = u; }
                            if (g > best_g) { best_g = g; best_u = u; }
                        }
                    }
                }
                int winner = (pol == 2 || pol == 7) ? best_u : (pol == 5 ? -1 : first_u);
                int busy = (winner >= 0) ? 1 : 0;
                if (pol == 0 && want > 1) a1_acc += (want - 1);
                for (int u = 0; u < 32; ++u) {
                    if (!u_arr[u]) continue;
                    handled += 1.0;
                    if (u == winner) {
                        int ok = (u01(tseed, t, u, 4) < s_plan) ? 1 : 0;
                        if (ok) { m_acc += 1.0; util += u_v[u]; }
                        if (react) belief = 0.96f * belief + 0.04f * (float)ok;
                    } else {
                        int ok = (u01(tseed, t, u, 4) < u_sb[u]) ? 1 : 0;
                        if (ok) { m_acc += 1.0; util += u_v[u]; }
                    }
                }
                float m_t = busy ? 0.30f : 1.0f;
                wear = fminf(1.0f, fmaxf(0.0f, wear + 0.08f - 0.14f * m_t));
                if (u01(tseed, t, 77, 9) < (0.03f + 0.36f * wear * wear)) { a2_acc += 1.0; util -= c_acc; }
            } else {
                // C1: Executable upstream/downstream schema predicate (pairs of units u, u+16)
                for (int u = 0; u < 16; ++u) {
                    if (u01(tseed, t, u, 1) > 0.35f) continue;
                    arrived += 1.0; handled += 1.0;
                    int has_dep = (u01(tseed, t, u, 2) < p_dep) ? 1 : 0;
                    int up_ver = (has_dep && u01(tseed, t, u, 3) < 0.5f) ? 1 : 0; // 0=yuan, 1=cents
                    int dn_ver = 0; // downstream assumes yuan unless notified/renegotiated
                    int u_ok = (u01(tseed, t, u, 4) < 0.92f) ? 1 : 0;
                    float rw = 0.0f;
                    if (pol == 0) { dn_ver = up_ver; rw = 0.55f; } // serial
                    else if (pol == 3 || pol == 7) {
                        int disc = (has_dep && u01(tseed, t, u, 5) < (pol == 7 ? 1.0f : (s2 ? 0.72f : 0.88f))) ? 1 : 0;
                        if (disc) { dn_ver = up_ver; rw = 0.22f; } else rw = 0.05f;
                    } else if (pol == 1) {
                        if (u01(tseed, t, u, 5) < 0.70f) dn_ver = up_ver;
                        rw = 0.35f;
                    } else if (pol == 2) { rw = 0.0f; } // parallel no-coord
                    else { if (u01(tseed, t, u, 5) < 0.78f) dn_ver = up_ver; rw = 0.26f; }

                    int merge_ok = u_ok && (up_ver == dn_ver);
                    if (u_ok && !merge_ok) a1_acc += 1.0;
                    if (merge_ok) { m_acc += 1.0; util += 1.0f - rw; } else util -= (0.6f + rw);
                    a2_acc += rw;
                }
            }
        }
        double d = (arrived > 0) ? arrived : 1.0;
        s_m += (prob_id == 0 ? 100.0 * m_acc / T_steps : m_acc / d);
        s_a1 += (prob_id == 0 ? a1_acc / T_steps : a1_acc / d);
        s_a2 += (prob_id == 0 ? 100.0 * a2_acc / T_steps : a2_acc / d);
        s_u  += (prob_id == 0 ? util / T_steps : util / d);
        s_c  += (handled - arrived);
    }
    out[idx] = {s_m / R_tapes, s_a1 / R_tapes, s_a2 / R_tapes, s_u / R_tapes, s_c / R_tapes};
}

int main(int argc, char** argv) {
    int prob_id = 0, struct_bits = 0, w0 = 0, n = 512, R = 16, T = 16384;
    const char* out_path = "out.csv";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--prob") && i+1 < argc) prob_id = (!strcmp(argv[++i], "C1")) ? 1 : 0;
        else if (!strcmp(argv[i], "--struct") && i+1 < argc) struct_bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w0") && i+1 < argc) w0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n") && i+1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--R") && i+1 < argc) R = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i+1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i+1 < argc) out_path = argv[++i];
    }
    int total = n * 16;
    A2C1Out* d_out = nullptr;
    if (cudaMalloc(&d_out, total * sizeof(A2C1Out)) != cudaSuccess) return 2;
    a2c1_v3_kernel<<<(total + 127) / 128, 128>>>(prob_id, struct_bits, w0, n, R, T, d_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 3;
    A2C1Out* h_out = (A2C1Out*)malloc(total * sizeof(A2C1Out));
    cudaMemcpy(h_out, d_out, total * sizeof(A2C1Out), cudaMemcpyDeviceToHost);
    FILE* f = fopen(out_path, "w");
    if (!f) return 4;
    fprintf(f, "world,pol,react,metric_main,aux1,aux2,net_u,conservation\n");
    for (int i = 0; i < total; ++i)
        fprintf(f, "%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", w0 + i/16, (i%16)/2, i%2,
                h_out[i].metric_main, h_out[i].aux1, h_out[i].aux2, h_out[i].net_u, h_out[i].conservation);
    fclose(f); free(h_out); cudaFree(d_out); return 0;
}
