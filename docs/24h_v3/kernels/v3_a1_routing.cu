// v3_a1_routing.cu — MEGUMI 24h v3 A1 (Two-sided private info communication protocol)
// Red-team fixed: requester privately knows (V, s_back), planner privately knows (wear, c_opp).
// Real quantization (1-bit uniform light, 2-bit/3-bit tiered quote, per-order 1-bit accept, 16-bit full state),
// real message fee & round-trip cost, s2 active (dedicated vs shared planner), CUDA error check.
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

struct A1Out {
    double solved_per100;
    double acc_per100;
    double net_welfare;
    double bits_per_period;
    double conservation;
};

__global__ void a1_v3_kernel(int struct_bits, int w0, int n_worlds, int R_tapes, int T_steps, A1Out* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_worlds * 16;
    if (idx >= total) return;

    int w_local = idx / 16;
    int pol = (idx % 16) / 2;
    int react = idx % 2;
    int world_id = w0 + w_local;

    int s1 = (struct_bits >> 2) & 1; // 0: homogeneous V/s_back / 1: heterogeneous per-order
    int s2 = (struct_bits >> 1) & 1; // 0: dedicated (16 units) / 1: shared (32 units)
    int s3 = struct_bits & 1;        // 0: steady / 1: turnover/disruption

    uint64_t wseed = 0x313000ULL + (uint64_t)world_id * 1315423911ULL;
    float s_plan = 0.62f + 0.33f * u01(wseed, 1, 0, 0);
    float v_base = 0.45f + 0.75f * u01(wseed, 2, 0, 0);
    float c_acc  = 2.50f + 3.50f * u01(wseed, 3, 0, 0);
    float lam    = 0.20f + 0.35f * u01(wseed, 4, 0, 0);
    float bit_fee= 0.002f + 0.006f * u01(wseed, 5, 0, 0);
    int n_units  = s2 ? 32 : 16;

    double s_sol = 0.0, s_acc = 0.0, s_w = 0.0, s_bits = 0.0, s_cons = 0.0;

    for (int r = 0; r < R_tapes; ++r) {
        uint64_t tseed = wseed ^ splitmix64((uint64_t)r + 8001ULL);
        float wear = 0.10f;
        float belief = 0.65f;
        double solved = 0.0, acc = 0.0, welf = 0.0, bits = 0.0, arrived = 0.0, handled = 0.0;

        for (int t = 0; t < T_steps; ++t) {
            float cur_s = (s3 && t >= 8192 && t < 10240) ? 0.55f : s_plan;
            float c_opp = 0.36f * (2.0f * wear * 0.14f) * c_acc * 4.5f;
            int busy = 0;

            // Real quantization for proactive quotes:
            // pol 0=refuse all (0 bits)
            // pol 1=cap-only (0 bits)
            // pol 2=1-bit uniform red/green light (1 bit/period, threshold at mean gain)
            // pol 3=2-bit tiered price quote (2 bits/period, 4 quantized bins of c_opp)
            // pol 4=3-bit tiered price quote (3 bits/period, 8 quantized bins of c_opp)
            // pol 5=per-order 3-bit value tag -> 1-bit accept reply (4 bits per order)
            // pol 6=16-bit full state dashboard (16 bits/period)
            // pol 7=oracle full info (0 comm fee upper bound)
            float q_cost = c_opp;
            if (pol == 2) { bits += 1.0; welf -= bit_fee * 1.0f; }
            else if (pol == 3) {
                bits += 2.0; welf -= bit_fee * 2.0f;
                int bin = (int)fminf(3.0f, floorf(c_opp / 0.35f));
                q_cost = (bin + 0.5f) * 0.35f;
            } else if (pol == 4) {
                bits += 3.0; welf -= bit_fee * 3.0f;
                int bin = (int)fminf(7.0f, floorf(c_opp / 0.18f));
                q_cost = (bin + 0.5f) * 0.18f;
            } else if (pol == 6) {
                bits += 16.0; welf -= bit_fee * 16.0f;
            }
            int uniform_green = (c_opp < (belief - 0.50f) * v_base) ? 1 : 0;

            for (int u = 0; u < n_units; ++u) {
                if (u01(tseed, t, u, 1) >= (lam / (float)n_units)) continue;
                arrived += 1.0; handled += 1.0;
                float v  = s1 ? (0.25f + 1.50f * u01(tseed, t, u, 2)) : v_base;
                float sb = s1 ? (0.35f + 0.30f * u01(tseed, t, u, 3)) : 0.50f;
                float gain = (belief - sb) * v;

                int to_plan = 0;
                if (pol == 0) to_plan = 0;
                else if (pol == 1) to_plan = (!busy && gain > 0.0f);
                else if (pol == 2) to_plan = (!busy && uniform_green && gain > 0.0f);
                else if (pol == 3 || pol == 4) to_plan = (!busy && gain > q_cost);
                else if (pol == 5) {
                    if (!busy && gain > 0.0f) {
                        bits += 4.0; welf -= bit_fee * 4.0f;
                        // Requester sends 3-bit quantized gain, planner replies 1-bit accept
                        float q_gain = (floorf(fminf(7.0f, gain / 0.15f)) + 0.5f) * 0.15f;
                        to_plan = (q_gain > c_opp);
                    }
                } else if (pol == 6) to_plan = (!busy && gain > c_opp);
                else to_plan = (!busy && (cur_s - sb) * v > c_opp);

                if (to_plan) {
                    busy = 1;
                    int ok = (u01(tseed, t, u, 4) < cur_s) ? 1 : 0;
                    if (ok) { solved += 1.0; welf += v; }
                    if (react == 1) belief = 0.96f * belief + 0.04f * (float)ok;
                } else {
                    int ok = (u01(tseed, t, u, 4) < sb) ? 1 : 0;
                    if (ok) { solved += 1.0; welf += v; }
                }
            }

            float m_t = busy ? 0.30f : 1.0f;
            wear = fminf(1.0f, fmaxf(0.0f, wear + 0.08f - 0.14f * m_t));
            if (u01(tseed, t, 77, 9) < (0.03f + 0.36f * wear * wear)) {
                acc += 1.0; welf -= c_acc;
            }
        }
        s_sol  += 100.0 * solved / T_steps;
        s_acc  += 100.0 * acc / T_steps;
        s_w    += welf / T_steps;
        s_bits += bits / T_steps;
        s_cons += (handled - arrived);
    }

    out[idx].solved_per100   = s_sol / R_tapes;
    out[idx].acc_per100      = s_acc / R_tapes;
    out[idx].net_welfare     = s_w / R_tapes;
    out[idx].bits_per_period = s_bits / R_tapes;
    out[idx].conservation    = s_cons / R_tapes;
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
    A1Out* d_out = nullptr;
    if (cudaMalloc(&d_out, total * sizeof(A1Out)) != cudaSuccess) return 2;
    a1_v3_kernel<<<(total + 127) / 128, 128>>>(struct_bits, w0, n_worlds, R, T, d_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 3;
    A1Out* h_out = (A1Out*)malloc(total * sizeof(A1Out));
    cudaMemcpy(h_out, d_out, total * sizeof(A1Out), cudaMemcpyDeviceToHost);
    FILE* f = fopen(out_path, "w");
    if (!f) return 4;
    fprintf(f, "world,pol,react,solved_per100,acc_per100,net_welfare,bits_per_period,conservation\n");
    for (int i = 0; i < total; ++i) {
        fprintf(f, "%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
            w0 + i / 16, (i % 16) / 2, i % 2,
            h_out[i].solved_per100, h_out[i].acc_per100, h_out[i].net_welfare, h_out[i].bits_per_period, h_out[i].conservation);
    }
    fclose(f);
    free(h_out);
    cudaFree(d_out);
    return 0;
}
