// MEGUMI v5 P0-4/5: Paper 2 Order-Conserving C1 + FULL 32-Cell C2 (masks 0..31!)
// - Order Conservation: Exogenous orders arrive independently of routing! If planner doesn't take an order,
//   it goes to the backup executor (lower success prob + queue wait cost) -> orders NEVER vanish!
// - Full 32-cell C2 (Focus x ExecSkill x PersonalMem x PeerRouting x 25%Reserve) with exact right-censoring flag!
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct V5CJob {
    int id;
    float exec_boost;
    float help_val;
    float acc_cost;
    float peer_lr;
    float order_rate; // exogenous order arrival rate (CONSERVED!)
};

struct V5CRes {
    float nw_c1[3];     // 0=LowSkill, 1=HighSkill(Visible), 2=HighSkill(Blind)
    float w_c2[32];     // ALL 32 cells net welfare!
    float ts_c2[32];    // ALL 32 cells sustained recovery time (capped at H)
    uint8_t cens_c2[32];// 1 if right-censored (did not sustain 128-period recovery)
};

__device__ __forceinline__ uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ float exog_u(uint64_t base, int t, int ch) {
    uint64_t x = base ^ ((uint64_t)t * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)ch * 0xbf58476d1ce4e5b9ULL);
    return (splitmix64(x) >> 40) * (1.0f / 16777216.0f);
}

__global__ void v5_c_kernel(const V5CJob *jobs, V5CRes *out, int n_jobs, int T, uint64_t seed_base) {
    int jid = blockIdx.x;
    if (jid >= n_jobs || threadIdx.x != 0) return;
    V5CJob J = jobs[jid];
    uint64_t tape = seed_base * 0x9e3779b97f4a7c15ULL + (uint64_t)J.id * 997ULL;
    int H = T / 2;
    V5CRes R;
    float base_maint = 0.0f;
    float th0 = 0.85f, mem0 = 0.85f, g0 = 0.15f, wear0 = 0.15f;

    // C1 with STRICT ORDER CONSERVATION (order arrives at rate J.order_rate; routed to planner with prob g, else backup executor!)
    for (int m = 0; m < 3; ++m) {
        float ex_sk = (m == 0) ? 0.35f : fminf(0.95f, 0.35f + J.exec_boost);
        int vis = (m != 2);
        float th = 0.85f, mem = 0.85f, g = 0.15f, wear = 0.15f;
        float nw = 0.0f, ms = 0.0f;
        for (int t = 0; t < T; ++t) {
            int ord = (exog_u(tape, t, 1) < J.order_rate) ? 1 : 0;
            int to_planner = (ord && exog_u(tape, t, 2) < g) ? 1 : 0;
            float help_f = to_planner ? (1.0f - 0.45f * th * mem) : 0.0f;
            float m_t = 1.0f - help_f;
            int solved = 0;
            if (ord) {
                if (to_planner) solved = (exog_u(tape, t, 3) < ex_sk) ? 1 : 0;
                else solved = (exog_u(tape, t, 3) < 0.50f) ? 1 : 0; // backup executor handles conserved order!
            }
            wear = fmaxf(0.0f, fminf(1.0f, wear + 0.08f - 0.14f * m_t));
            int acc = (exog_u(tape, t, 4) < (0.03f + 0.36f * wear * wear)) ? 1 : 0;
            if (vis && to_planner) {
                g = fmaxf(0.10f, fminf(0.95f, (1.0f - J.peer_lr) * g + J.peer_lr * (solved ? 0.92f : 0.12f)));
            }
            mem = 0.96f * mem + 0.04f * m_t;
            if (m == 1 && t == H - 1) { th0 = th; mem0 = mem; g0 = g; wear0 = wear; }
            if (t >= H) {
                nw += (solved ? J.help_val : 0.0f) - (acc ? J.acc_cost : 0.0f);
                ms += m_t;
            }
        }
        R.nw_c1[m] = nw / (float)H;
        if (m == 0) base_maint = ms / (float)H;
    }

    // FULL 32-Cell C2 (masks 0..31)
    float target90 = 0.90f * base_maint;
    for (int mask = 0; mask < 32; ++mask) {
        float th = ((mask >> 4) & 1) ? 0.95f : th0;
        float ex_sk = ((mask >> 3) & 1) ? 0.45f : fminf(0.95f, 0.35f + J.exec_boost);
        float mem = ((mask >> 2) & 1) ? 0.95f : mem0;
        float g = ((mask >> 1) & 1) ? 0.15f : g0;
        float res = (mask & 1) ? 0.25f : 0.0f;
        float wear = wear0;
        float nw = 0.0f, rsum = 0.0f;
        float ring[32]; for (int k = 0; k < 32; ++k) ring[k] = 0.0f;
        int streak = 0, tsust = H;
        for (int t = 0; t < H; ++t) {
            int tt = H + t;
            int ord = (exog_u(tape, tt, 1) < J.order_rate) ? 1 : 0;
            int to_planner = (ord && exog_u(tape, tt, 2) < g) ? 1 : 0;
            float help_f = to_planner ? fminf(1.0f - res, 1.0f - 0.45f * th * mem) : 0.0f;
            float m_t = 1.0f - help_f;
            int solved = 0;
            if (ord) {
                if (to_planner) solved = (exog_u(tape, tt, 3) < ex_sk) ? 1 : 0;
                else solved = (exog_u(tape, tt, 3) < 0.50f) ? 1 : 0;
            }
            wear = fmaxf(0.0f, fminf(1.0f, wear + 0.08f - 0.14f * m_t));
            int acc = (exog_u(tape, tt, 4) < (0.03f + 0.36f * wear * wear)) ? 1 : 0;
            if (to_planner) {
                g = fmaxf(0.10f, fminf(0.95f, (1.0f - J.peer_lr) * g + J.peer_lr * (solved ? 0.92f : 0.12f)));
            }
            mem = 0.96f * mem + 0.04f * m_t;
            nw += (solved ? J.help_val : 0.0f) - (acc ? J.acc_cost : 0.0f);
            rsum -= ring[t & 31]; ring[t & 31] = m_t; rsum += m_t;
            if (t >= 31 && (rsum / 32.0f) >= target90) {
                streak++;
                if (streak >= 128 && tsust == H) tsust = t - 127;
            } else streak = 0;
        }
        R.w_c2[mask] = nw / (float)H;
        R.ts_c2[mask] = (float)tsust;
        R.cens_c2[mask] = (tsust == H) ? 1 : 0;
    }
    out[jid] = R;
}

int main(int argc, char **argv) {
    int shard = atoi(argv[1]), n_shards = atoi(argv[2]);
    const char *out_path = argv[3];
    int T = (argc > 4) ? atoi(argv[4]) : 4096;
    uint64_t seed_base = (argc > 5) ? strtoull(argv[5], nullptr, 10) : 13001ULL;

    constexpr int N_ALL = 4096;
    V5CJob *all = (V5CJob *)malloc(N_ALL * sizeof(V5CJob));
    uint64_t hrng = 0x55aa33cc11223344ULL;
    auto hu01 = [&]() {
        uint64_t z = (hrng += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return ((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < N_ALL; ++i)
        all[i] = {i, 0.25f + 0.35f * hu01(), 0.40f + 0.80f * hu01(), 2.50f + 3.50f * hu01(),
                  0.02f + 0.08f * hu01(), 0.45f + 0.45f * hu01()};

    int s0 = (N_ALL * shard) / n_shards, s1 = (N_ALL * (shard + 1)) / n_shards, cnt = s1 - s0;
    if (cnt <= 0) { free(all); return 0; }
    V5CJob *d_j; V5CRes *d_o;
    cudaMalloc(&d_j, cnt * sizeof(V5CJob)); cudaMalloc(&d_o, cnt * sizeof(V5CRes));
    cudaMemcpy(d_j, all + s0, cnt * sizeof(V5CJob), cudaMemcpyHostToDevice);
    v5_c_kernel<<<cnt, 1>>>(d_j, d_o, cnt, T, seed_base);
    cudaDeviceSynchronize();
    V5CRes *h_o = (V5CRes *)malloc(cnt * sizeof(V5CRes));
    cudaMemcpy(h_o, d_o, cnt * sizeof(V5CRes), cudaMemcpyDeviceToHost);

    FILE *fp = fopen(out_path, "w");
    fprintf(fp, "id,nw0,nw1,nw2,w0,w28,w29,w30,w31,t0,t28,t29,t30,t31,c28,c29,c30,c31\n");
    for (int i = 0; i < cnt; ++i) {
        V5CRes &R = h_o[i];
        fprintf(fp, "%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d,%d\n",
                all[s0 + i].id, R.nw_c1[0], R.nw_c1[1], R.nw_c1[2],
                R.w_c2[0], R.w_c2[28], R.w_c2[29], R.w_c2[30], R.w_c2[31],
                R.ts_c2[0], R.ts_c2[28], R.ts_c2[29], R.ts_c2[30], R.ts_c2[31],
                R.cens_c2[28], R.cens_c2[29], R.cens_c2[30], R.cens_c2[31]);
    }
    fclose(fp); free(h_o); free(all); cudaFree(d_j); cudaFree(d_o);
    printf("V5_C_FULL32_OK shard=%d cnt=%d\n", shard, cnt);
    return 0;
}
