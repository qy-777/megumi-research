// Final P2 Rival Benchmark (Autonomous Requesters + Joint Visibility of Capability & Opportunity Cost + Cross-Turnover)
// 5 organizational governance regimes on IDENTICAL 4,096 worlds (strict R=1..16):
//   0 = LowSkill Baseline
//   1 = HighSkill + Capability-Only Visible (standard transparency -> overloads planner!)
//   2 = HighSkill + Capability Hidden (protects maintenance, loses some help gain)
//   3 = HighSkill + Joint Visibility (Capability + Real-Time Maintenance Opportunity Cost -> Codex's 4th-level breakthrough!)
//   4 = HighSkill + 25% Hard Time Reserve
// Plus autonomous-requester Cross-Turnover test: ReplacePersonOnly vs ResetPeerMemory!
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct P2RivJob {
    int id;
    float exec_boost;
    float help_val;
    float acc_cost;
    float order_rate;
};

struct P2RivRes {
    float nw[5];          // Net welfare across the 5 governance regimes
    float acc[5];         // Accident rate across the 5 governance regimes
    float help_sol[5];    // Urgent orders solved rate
    // Autonomous requester cross-turnover (after H periods of drifted regime 1):
    float turn_w_rep;     // Replace person + clear personal memory, keep autonomous requesters' beliefs!
    float turn_w_reset;   // Replace person + reset autonomous requesters' beliefs!
    float turn_t_rep;     // Sustained recovery time (replace person only)
    float turn_t_reset;   // Sustained recovery time (replace + reset requesters)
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

__global__ void p2_riv_kernel(const P2RivJob *jobs, P2RivRes *out, int n_jobs, int T, uint64_t seed_base) {
    int jid = blockIdx.x;
    if (jid >= n_jobs || threadIdx.x != 0) return;
    P2RivJob J = jobs[jid];
    uint64_t tape = seed_base * 0x9e3779b97f4a7c15ULL + (uint64_t)J.id * 997ULL;
    int H = T / 2;
    P2RivRes R;

    // 16 autonomous requesters with individual posterior beliefs bel[r] about planner's execution success
    float bel_chk[16];
    float wear_chk = 0.15f, base_maint = 0.0f;

    for (int m = 0; m < 5; ++m) {
        float ex_sk = (m == 0) ? 0.35f : fminf(0.95f, 0.35f + J.exec_boost);
        float bel[16];
        for (int r = 0; r < 16; ++r) bel[r] = 0.40f;
        float wear = 0.15f, nw = 0.0f, ac = 0.0f, hs = 0.0f, ms = 0.0f;

        for (int t = 0; t < T; ++t) {
            int ord = (exog_u(tape, t, 1) < J.order_rate) ? 1 : 0;
            int req = (int)(exog_u(tape, t, 2) * 16.0f) & 15;
            int to_p = 0;
            if (ord) {
                // Autonomous requester compares expected utility of routing to planner vs backup (skill 0.50):
                float u_plan = bel[req] * J.help_val;
                float u_back = 0.50f * J.help_val;
                if (m == 3) {
                    // JOINT VISIBILITY: requester ALSO observes planner's real-time maintenance opportunity cost (wear)!
                    float opp_cost = 0.36f * (2.0f * wear * 0.14f) * J.acc_cost * 4.5f;
                    u_plan -= opp_cost;
                }
                to_p = (u_plan > u_back) ? 1 : 0;
            }
            float res = (m == 4) ? 0.25f : 0.0f;
            float help_f = to_p ? fminf(1.0f - res, 0.70f) : 0.0f;
            float m_t = 1.0f - help_f;
            int solved = 0;
            if (ord) {
                solved = (exog_u(tape, t, 3) < (to_p ? ex_sk : 0.50f)) ? 1 : 0;
            }
            wear = fmaxf(0.0f, fminf(1.0f, wear + 0.08f - 0.14f * m_t));
            int acc = (exog_u(tape, t, 4) < (0.03f + 0.36f * wear * wear)) ? 1 : 0;

            // Autonomous requester updates belief ONLY when capability is visible (m != 2) and planner handled it!
            if (ord && to_p && m != 2) {
                bel[req] = 0.85f * bel[req] + 0.15f * (solved ? 1.0f : 0.0f);
            } else if (ord && !to_p && m != 2 && exog_u(tape, t, 5) < 0.05f) {
                // Occasional exploration / gossip from peers
                bel[req] = 0.90f * bel[req] + 0.10f * ex_sk;
            }

            if (m == 1 && t == H - 1) {
                for (int r = 0; r < 16; ++r) bel_chk[r] = bel[r];
                wear_chk = wear;
            }
            if (t >= H) {
                nw += (solved ? J.help_val : 0.0f) - (acc ? J.acc_cost : 0.0f);
                ac += (float)acc;
                hs += (float)solved;
                ms += m_t;
            }
        }
        R.nw[m] = nw / (float)H;
        R.acc[m] = ac / (float)H;
        R.help_sol[m] = hs / (float)H;
        if (m == 0) base_maint = ms / (float)H;
    }

    // Autonomous-requester Cross-Turnover from drifted checkpoint (bel_chk, wear_chk):
    float target90 = 0.90f * base_maint;
    for (int mode = 0; mode < 2; ++mode) {
        // mode 0 = Replace person (new planner with exec_sk=0.45), KEEP autonomous requesters' beliefs bel_chk!
        // mode 1 = Replace person + RESET autonomous requesters' beliefs to 0.40!
        float bel[16];
        for (int r = 0; r < 16; ++r) bel[r] = (mode == 0) ? bel_chk[r] : 0.40f;
        float wear = wear_chk, nw = 0.0f, rsum = 0.0f;
        float ring[32]; for (int k = 0; k < 32; ++k) ring[k] = 0.0f;
        int streak = 0, tsust = H;
        for (int t = 0; t < H; ++t) {
            int tt = H + t;
            int ord = (exog_u(tape, tt, 1) < J.order_rate) ? 1 : 0;
            int req = (int)(exog_u(tape, tt, 2) * 16.0f) & 15;
            int to_p = (ord && bel[req] > 0.50f) ? 1 : 0;
            float m_t = 1.0f - (to_p ? 0.70f : 0.0f);
            int solved = ord ? ((exog_u(tape, tt, 3) < (to_p ? 0.45f : 0.50f)) ? 1 : 0) : 0;
            wear = fmaxf(0.0f, fminf(1.0f, wear + 0.08f - 0.14f * m_t));
            int acc = (exog_u(tape, tt, 4) < (0.03f + 0.36f * wear * wear)) ? 1 : 0;
            if (ord && to_p) bel[req] = 0.85f * bel[req] + 0.15f * (solved ? 1.0f : 0.0f);
            nw += (solved ? J.help_val : 0.0f) - (acc ? J.acc_cost : 0.0f);
            rsum -= ring[t & 31]; ring[t & 31] = m_t; rsum += m_t;
            if (t >= 31 && (rsum / 32.0f) >= target90) {
                streak++;
                if (streak >= 128 && tsust == H) tsust = t - 127;
            } else streak = 0;
        }
        if (mode == 0) { R.turn_w_rep = nw / H; R.turn_t_rep = (float)tsust; }
        else { R.turn_w_reset = nw / H; R.turn_t_reset = (float)tsust; }
    }

    out[jid] = R;
}

int main(int argc, char **argv) {
    int shard = atoi(argv[1]), n_shards = atoi(argv[2]);
    const char *out_path = argv[3];
    int T = (argc > 4) ? atoi(argv[4]) : 4096;
    uint64_t seed_base = (argc > 5) ? strtoull(argv[5], nullptr, 10) : 15001ULL;

    constexpr int N_ALL = 4096;
    P2RivJob *all = (P2RivJob *)malloc(N_ALL * sizeof(P2RivJob));
    uint64_t hrng = 0x99887766aabbccddULL;
    auto hu01 = [&]() {
        uint64_t z = (hrng += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return ((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < N_ALL; ++i)
        all[i] = {i, 0.25f + 0.35f * hu01(), 0.40f + 0.80f * hu01(), 2.50f + 3.50f * hu01(), 0.45f + 0.45f * hu01()};

    int s0 = (N_ALL * shard) / n_shards, s1 = (N_ALL * (shard + 1)) / n_shards, cnt = s1 - s0;
    if (cnt <= 0) { free(all); return 0; }
    P2RivJob *d_j; P2RivRes *d_o;
    cudaMalloc(&d_j, cnt * sizeof(P2RivJob)); cudaMalloc(&d_o, cnt * sizeof(P2RivRes));
    cudaMemcpy(d_j, all + s0, cnt * sizeof(P2RivJob), cudaMemcpyHostToDevice);
    p2_riv_kernel<<<cnt, 1>>>(d_j, d_o, cnt, T, seed_base);
    cudaDeviceSynchronize();
    P2RivRes *h_o = (P2RivRes *)malloc(cnt * sizeof(P2RivRes));
    cudaMemcpy(h_o, d_o, cnt * sizeof(P2RivRes), cudaMemcpyDeviceToHost);

    FILE *fp = fopen(out_path, "w");
    fprintf(fp, "id,nw0,nw1,nw2,nw3,nw4,ac0,ac1,ac2,ac3,ac4,hs0,hs1,hs2,hs3,hs4,tw_rep,tw_res,tt_rep,tt_res\n");
    for (int i = 0; i < cnt; ++i) {
        P2RivRes &R = h_o[i];
        fprintf(fp, "%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f\n",
                all[s0 + i].id, R.nw[0], R.nw[1], R.nw[2], R.nw[3], R.nw[4],
                R.acc[0], R.acc[1], R.acc[2], R.acc[3], R.acc[4],
                R.help_sol[0], R.help_sol[1], R.help_sol[2], R.help_sol[3], R.help_sol[4],
                R.turn_w_rep, R.turn_w_reset, R.turn_t_rep, R.turn_t_reset);
    }
    fclose(fp); free(h_o); free(all); cudaFree(d_j); cudaFree(d_o);
    printf("FINAL_P2_RIV_OK shard=%d cnt=%d\n", shard, cnt);
    return 0;
}
