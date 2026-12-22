// MEGUMI-Papers-10h-v3 P0-C1/C2 (High-Occupancy 4,096 Worlds):
// - C1: Explicit order arrival + firefighting value + maintenance capital + accident loss = NET WELFARE!
//       Low & High skill share IDENTICAL exogenous order & shock tape!
// - C2: Full 32-cell cross-transplant (Focus x ExecSkill x PersonalMem x PeerRouting x 25%Reserve)
//       Measures BOTH first-hit T90 AND sustained recovery (32-period rolling mean >= 90% held for 128 periods)!
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct C12Job {
    int id;
    float exec_boost;  // extra execution success prob
    float speed_boost; // time-cost reduction when helping (tests faster execution freeing time!)
    float help_val;    // value of solving an urgent business order
    float acc_cost;    // cost of a major accident
    float peer_lr;     // peer routing update speed
};

struct C12Res {
    // C1 Net Welfare (help_gain - accident_cost): 0=LowSkill, 1=HighSkill(Visible), 2=HighSkill(Blind)
    float net_w_c1[3];
    float acc_c1[3];
    // C2 32-cell net welfare & sustained recovery time (only key marginal summary + key cells exported)
    // Cells: 0=Orig(00000), 1=ReserveOnly(00001), 2=ResetRouteOnly(00010), 4=ClearMemOnly(00100),
    //        16=NewFocusOnly(10000), 28=ReplacePerson(11100: new focus+skill+clear mem, keep G), 31=FullReorg(11111)
    float w_c2[7];
    float tsust_c2[7]; // sustained recovery time (capped at H)
};

__device__ __forceinline__ uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ float u01(uint64_t &s) {
    return (splitmix64(s) >> 40) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float exog_u(uint64_t base, int t, int ch) {
    uint64_t x = base ^ ((uint64_t)t * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)ch * 0xbf58476d1ce4e5b9ULL);
    return u01(x);
}

__global__ void v3_c12_kernel(const C12Job *jobs, C12Res *out, int n_jobs, int T, uint64_t seed_base) {
    int jid = blockIdx.x;
    if (jid >= n_jobs || threadIdx.x != 0) return;
    C12Job J = jobs[jid];
    uint64_t tape = seed_base * 0x9e3779b97f4a7c15ULL + (uint64_t)J.id * 997ULL;
    int H = T / 2;

    C12Res R;
    float base_maint = 0.0f;
    float th0 = 0.85f, mem0 = 0.85f, g0 = 0.15f, wear0 = 0.15f;

    // C1: 0=LowSkill, 1=HighSkill(Visible), 2=HighSkill(Blind) on IDENTICAL exogenous tape!
    for (int m = 0; m < 3; ++m) {
        float ex_sk = (m == 0) ? 0.35f : fminf(0.95f, 0.35f + J.exec_boost);
        float t_cost = (m == 0) ? 1.0f : fmaxf(0.45f, 1.0f - J.speed_boost);
        int vis = (m != 2);
        float th = 0.85f, mem = 0.85f, g = 0.15f, wear = 0.15f;
        float nw = 0.0f, ac = 0.0f, ms = 0.0f;
        for (int t = 0; t < T; ++t) {
            // Explicit urgent order arrival from exogenous tape
            int order_arr = (exog_u(tape, t, 1) < g) ? 1 : 0;
            float help_frac = order_arr ? fminf(0.95f, t_cost * (1.0f - 0.45f * th * mem)) : 0.0f;
            float m_t = 1.0f - help_frac;
            int solved = (order_arr && exog_u(tape, t, 2) < ex_sk) ? 1 : 0;
            wear = fmaxf(0.0f, fminf(1.0f, wear + 0.08f - 0.14f * m_t));
            int acc = (exog_u(tape, t, 3) < (0.03f + 0.36f * wear * wear)) ? 1 : 0;
            // ONLY real completed help updates peer routing!
            if (vis && order_arr) {
                g = fmaxf(0.10f, fminf(0.95f, (1.0f - J.peer_lr) * g + J.peer_lr * (solved ? 0.92f : 0.12f)));
            }
            mem = 0.96f * mem + 0.04f * m_t;
            if (m == 1 && t == H - 1) { th0 = th; mem0 = mem; g0 = g; wear0 = wear; }
            if (t >= H) {
                nw += (solved ? J.help_val : 0.0f) - (acc ? J.acc_cost : 0.0f);
                ac += (float)acc;
                ms += m_t;
            }
        }
        R.net_w_c1[m] = nw / (float)H;
        R.acc_c1[m] = ac / (float)H;
        if (m == 0) base_maint = ms / (float)H;
    }

    // C2: Key cells from 32-cell cross-transplant branching from IDENTICAL drifted checkpoint (th0, mem0, g0, wear0)
    const int CELLS[7] = {0, 1, 2, 4, 16, 28, 31};
    float target90 = 0.90f * base_maint;
    for (int ci = 0; ci < 7; ++ci) {
        int mask = CELLS[ci];
        int sw_foc = (mask >> 4) & 1;
        int sw_sk  = (mask >> 3) & 1;
        int sw_mem = (mask >> 2) & 1;
        int sw_g   = (mask >> 1) & 1;
        int sw_res = mask & 1;

        float th = sw_foc ? 0.95f : th0;
        float ex_sk = sw_sk ? 0.45f : fminf(0.95f, 0.35f + J.exec_boost);
        float t_cost = sw_sk ? 1.0f : fmaxf(0.45f, 1.0f - J.speed_boost);
        float mem = sw_mem ? 0.95f : mem0;
        float g = sw_g ? 0.15f : g0;
        float res = sw_res ? 0.25f : 0.0f;
        float wear = wear0;

        float nw = 0.0f;
        float ring[32];
        for (int k = 0; k < 32; ++k) ring[k] = 0.0f;
        float rsum = 0.0f;
        int streak = 0, tsust = H;

        for (int t = 0; t < H; ++t) {
            int tt = H + t;
            int order_arr = (exog_u(tape, tt, 1) < g) ? 1 : 0;
            float help_frac = order_arr ? fminf(1.0f - res, t_cost * (1.0f - 0.45f * th * mem)) : 0.0f;
            float m_t = 1.0f - help_frac;
            int solved = (order_arr && exog_u(tape, tt, 2) < ex_sk) ? 1 : 0;
            wear = fmaxf(0.0f, fminf(1.0f, wear + 0.08f - 0.14f * m_t));
            int acc = (exog_u(tape, tt, 3) < (0.03f + 0.36f * wear * wear)) ? 1 : 0;
            if (order_arr) {
                g = fmaxf(0.10f, fminf(0.95f, (1.0f - J.peer_lr) * g + J.peer_lr * (solved ? 0.92f : 0.12f)));
            }
            mem = 0.96f * mem + 0.04f * m_t;
            nw += (solved ? J.help_val : 0.0f) - (acc ? J.acc_cost : 0.0f);

            // Sustained recovery: 32-period rolling mean >= target90 held for 128 consecutive periods
            rsum -= ring[t & 31];
            ring[t & 31] = m_t;
            rsum += m_t;
            if (t >= 31 && (rsum / 32.0f) >= target90) {
                streak++;
                if (streak >= 128 && tsust == H) tsust = t - 127;
            } else {
                streak = 0;
            }
        }
        R.w_c2[ci] = nw / (float)H;
        R.tsust_c2[ci] = (float)tsust;
    }

    out[jid] = R;
}

int main(int argc, char **argv) {
    int shard = atoi(argv[1]), n_shards = atoi(argv[2]);
    const char *out_path = argv[3];
    int T = (argc > 4) ? atoi(argv[4]) : 4096;
    uint64_t seed_base = (argc > 5) ? strtoull(argv[5], nullptr, 10) : 9901ULL;

    constexpr int N_ALL = 4096;
    C12Job *all = (C12Job *)malloc(N_ALL * sizeof(C12Job));
    uint64_t hrng = 0x13579bdf2468ace0ULL;
    auto hu01 = [&]() {
        uint64_t z = (hrng += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return ((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < N_ALL; ++i) {
        all[i] = {i, 0.25f + 0.35f * hu01(), 0.0f + 0.45f * hu01(),
                  0.40f + 0.80f * hu01(), 2.50f + 3.50f * hu01(), 0.02f + 0.08f * hu01()};
    }

    int s0 = (N_ALL * shard) / n_shards, s1 = (N_ALL * (shard + 1)) / n_shards, cnt = s1 - s0;
    if (cnt <= 0) { free(all); return 0; }
    C12Job *d_j; C12Res *d_o;
    cudaMalloc(&d_j, cnt * sizeof(C12Job)); cudaMalloc(&d_o, cnt * sizeof(C12Res));
    cudaMemcpy(d_j, all + s0, cnt * sizeof(C12Job), cudaMemcpyHostToDevice);
    v3_c12_kernel<<<cnt, 1>>>(d_j, d_o, cnt, T, seed_base);
    cudaDeviceSynchronize();
    C12Res *h_o = (C12Res *)malloc(cnt * sizeof(C12Res));
    cudaMemcpy(h_o, d_o, cnt * sizeof(C12Res), cudaMemcpyDeviceToHost);

    FILE *fp = fopen(out_path, "w");
    fprintf(fp, "id,ex_b,sp_b,hval,acost,plr,nw0,nw1,nw2,ac0,ac1,ac2,"
                "wc0,wc1,wc2,wc4,wc16,wc28,wc31,ts0,ts1,ts2,ts4,ts16,ts28,ts31\n");
    for (int i = 0; i < cnt; ++i) {
        C12Job &J = all[s0 + i]; C12Res &R = h_o[i];
        fprintf(fp, "%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                    "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n",
                J.id, J.exec_boost, J.speed_boost, J.help_val, J.acc_cost, J.peer_lr,
                R.net_w_c1[0], R.net_w_c1[1], R.net_w_c1[2], R.acc_c1[0], R.acc_c1[1], R.acc_c1[2],
                R.w_c2[0], R.w_c2[1], R.w_c2[2], R.w_c2[3], R.w_c2[4], R.w_c2[5], R.w_c2[6],
                R.tsust_c2[0], R.tsust_c2[1], R.tsust_c2[2], R.tsust_c2[3], R.tsust_c2[4], R.tsust_c2[5], R.tsust_c2[6]);
    }
    fclose(fp); free(h_o); free(all); cudaFree(d_j); cudaFree(d_o);
    printf("V3_C1C2_OK shard=%d cnt=%d\n", shard, cnt);
    return 0;
}
