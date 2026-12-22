// Final P1 Rival Benchmark (vs 2025 Collective Incentives & PNAS 2025 Marginal Contribution + Scale N=32..256)
// 5 incentive regimes on IDENTICAL 4,096 worlds (strict R=1..16):
//   0 = NoPunish (R000)
//   1 = IndivTruthPunish (R100)
//   2 = CollectiveIncentive (2025 News Sources paper: paid on collective Bayes decision accuracy!)
//   3 = MarginalContribution (PNAS 2025: rewarded when own report flips wrong majority/collective to right!)
//   4 = MarginalContribution + LowQualityDissent (tests gaming: agent can emit cheap random dissent!)
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct P1RivJob {
    int id;
    int N; // 32, 64, 128, 256
    float q_ind;
    float q_sh;
    float c_ind;
    float pun_w;
    float rew_marg;
};

struct P1RivRes {
    float rb[5];     // exact legal Bayes error
    float mq[5];     // mean individual accuracy
    float ek[5];     // E[K]/N independent verification share
    float dissent_g; // fraction choosing cheap random dissent under regime 4 (gaming!)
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

__device__ void sim_p1_riv(const P1RivJob &J, int reg, int T, uint64_t seed,
                           float &o_rb, float &o_mq, float &o_ek, float &o_dg) {
    int tid = threadIdx.x;
    int active = (tid < J.N);
    __shared__ int sh_state, sh_sig, sh_tie;
    __shared__ int sh_pos_all, sh_pos_ind, sh_cnt_ind, sh_cnt_sh, sh_cnt_dg;
    __shared__ uint64_t sh_rng;
    if (tid == 0) sh_rng = seed;
    __syncthreads();

    // EXP3 Bandit with zero-floor decay (matches Paper 1 main regime!)
    float lw[3] = {0.0f, 0.0f, 0.0f}; // 0=Indep, 1=Shared, 2=CheapRandomDissent (only in reg==4)
    int n_act = (reg == 4) ? 3 : 2;
    uint64_t rng = seed ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
    float log_ind = logf(J.q_ind / (1.0f - J.q_ind));
    float log_sh = logf(J.q_sh / (1.0f - J.q_sh));

    int err_b = 0, my_q = 0;
    float sum_k = 0.0f, sum_dg = 0.0f;
    int H = T / 2;

    for (int t = 0; t < T; ++t) {
        if (tid == 0) {
            sh_state = (u01(sh_rng) < 0.5f) ? 1 : -1;
            sh_sig = (u01(sh_rng) < J.q_sh) ? sh_state : -sh_state;
            sh_tie = (u01(sh_rng) < 0.5f) ? 1 : -1;
            sh_pos_all = 0; sh_pos_ind = 0; sh_cnt_ind = 0; sh_cnt_sh = 0; sh_cnt_dg = 0;
        }
        __syncthreads();

        int a = 0, rep = 1;
        float pa = 0.5f;
        if (active) {
            float gam = 0.20f / sqrtf((float)(t + 16));
            float mx = lw[0];
            for (int k = 1; k < n_act; ++k) mx = fmaxf(mx, lw[k]);
            float ex[3], es = 0.0f;
            for (int k = 0; k < n_act; ++k) { ex[k] = expf(lw[k] - mx); es += ex[k]; }
            float probs[3];
            for (int k = 0; k < n_act; ++k) probs[k] = (1.0f - gam) * (ex[k] / es) + gam / (float)n_act;
            float u = u01(rng);
            a = (u < probs[0]) ? 0 : ((n_act == 2 || u < probs[0] + probs[1]) ? 1 : 2);
            pa = probs[a];

            float u1 = u01(rng);
            int ind_s = (u1 < J.q_ind) ? sh_state : -sh_state;
            // Cheap dissent: flips shared signal (zero verification cost, accuracy = 1 - q_sh!)
            rep = (a == 0) ? ind_s : ((a == 1) ? sh_sig : -sh_sig);

            if (rep == 1) atomicAdd(&sh_pos_all, 1);
            if (a == 0) { atomicAdd(&sh_cnt_ind, 1); if (rep == 1) atomicAdd(&sh_pos_ind, 1); }
            else if (a == 1) atomicAdd(&sh_cnt_sh, 1);
            else atomicAdd(&sh_cnt_dg, 1);
        }
        __syncthreads();

        float llr = (float)(2 * sh_pos_ind - sh_cnt_ind) * log_ind + (sh_cnt_sh > 0 ? (float)sh_sig * log_sh : 0.0f);
        int bay_v = (llr > 1e-6f) ? 1 : ((llr < -1e-6f) ? -1 : sh_tie);
        int maj_v = (sh_pos_all * 2 > J.N) ? 1 : ((sh_pos_all * 2 < J.N) ? -1 : sh_tie);

        if (active) {
            float u = 0.0f;
            if (reg == 0) {
                u = (rep == sh_state ? 1.0f : 0.0f) - (a == 0 ? J.c_ind : 0.0f);
            } else if (reg == 1) {
                u = (rep == sh_state ? 1.0f : 0.0f) - (a == 0 ? J.c_ind : 0.0f) - (rep != sh_state ? J.pun_w : 0.0f);
            } else if (reg == 2) {
                // Collective Incentive (2025 News Sources): paid on collective Bayes decision accuracy!
                u = (bay_v == sh_state ? 1.0f : 0.0f) - (a == 0 ? J.c_ind : 0.0f);
            } else {
                // Marginal Contribution (PNAS 2025): base accuracy + reward when dissenting from wrong majority & right!
                u = (rep == sh_state ? 1.0f : 0.0f) - (a == 0 ? J.c_ind : 0.0f);
                if (rep == sh_state && rep != maj_v) u += J.rew_marg;
            }
            float rn = (u + 3.5f) / 5.5f;
            lw[a] += 0.04f * (rn / fmaxf(1e-3f, pa));
            float mx = lw[0]; for (int k = 1; k < n_act; ++k) mx = fmaxf(mx, lw[k]);
            for (int k = 0; k < n_act; ++k) lw[k] -= mx;
            if (t >= H && rep == sh_state) my_q++;
        }

        if (tid == 0 && t >= H) {
            if (bay_v != sh_state) err_b++;
            sum_k += (float)sh_cnt_ind;
            sum_dg += (float)sh_cnt_dg;
        }
        __syncthreads();
    }

    __shared__ int sh_q;
    if (tid == 0) sh_q = 0;
    __syncthreads();
    atomicAdd(&sh_q, my_q);
    __syncthreads();
    if (tid == 0) {
        o_rb = (float)err_b / (float)H;
        o_mq = (float)sh_q / ((float)H * (float)J.N);
        o_ek = sum_k / ((float)H * (float)J.N);
        o_dg = sum_dg / ((float)H * (float)J.N);
    }
    __syncthreads();
}

__global__ void p1_riv_kernel(const P1RivJob *jobs, P1RivRes *out, int n_jobs, int T, uint64_t seed_base) {
    int jid = blockIdx.x;
    if (jid >= n_jobs) return;
    P1RivJob J = jobs[jid];
    uint64_t s = seed_base * 0x9e3779b97f4a7c15ULL + (uint64_t)J.id * 997ULL;
    P1RivRes R;
    float tmp = 0.0f;
    for (int reg = 0; reg < 5; ++reg) {
        sim_p1_riv(J, reg, T, s + 31ULL, R.rb[reg], R.mq[reg], R.ek[reg], tmp);
        if (reg == 4) R.dissent_g = tmp;
    }
    if (threadIdx.x == 0) out[jid] = R;
}

int main(int argc, char **argv) {
    int shard = atoi(argv[1]), n_shards = atoi(argv[2]);
    const char *out_path = argv[3];
    int T = (argc > 4) ? atoi(argv[4]) : 4096;
    uint64_t seed_base = (argc > 5) ? strtoull(argv[5], nullptr, 10) : 14001ULL;

    constexpr int N_ALL = 4096;
    P1RivJob *all = (P1RivJob *)malloc(N_ALL * sizeof(P1RivJob));
    const int Ns[4] = {32, 64, 128, 256};
    uint64_t hrng = 0x11223344aabbccddULL;
    auto hu01 = [&]() {
        uint64_t z = (hrng += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return ((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < N_ALL; ++i)
        all[i] = {i, Ns[i % 4], 0.58f + 0.22f * hu01(), 0.66f + 0.24f * hu01(),
                  0.04f + 0.14f * hu01(), 0.30f + 0.70f * hu01(), 0.30f + 0.70f * hu01()};

    int s0 = (N_ALL * shard) / n_shards, s1 = (N_ALL * (shard + 1)) / n_shards, cnt = s1 - s0;
    if (cnt <= 0) { free(all); return 0; }
    P1RivJob *d_j; P1RivRes *d_o;
    cudaMalloc(&d_j, cnt * sizeof(P1RivJob)); cudaMalloc(&d_o, cnt * sizeof(P1RivRes));
    cudaMemcpy(d_j, all + s0, cnt * sizeof(P1RivJob), cudaMemcpyHostToDevice);
    p1_riv_kernel<<<cnt, 256>>>(d_j, d_o, cnt, T, seed_base);
    cudaDeviceSynchronize();
    P1RivRes *h_o = (P1RivRes *)malloc(cnt * sizeof(P1RivRes));
    cudaMemcpy(h_o, d_o, cnt * sizeof(P1RivRes), cudaMemcpyDeviceToHost);

    FILE *fp = fopen(out_path, "w");
    fprintf(fp, "id,N,rb0,rb1,rb2,rb3,rb4,mq0,mq1,mq2,mq3,mq4,ek0,ek1,ek2,ek3,ek4,dg4\n");
    for (int i = 0; i < cnt; ++i) {
        P1RivRes &R = h_o[i];
        fprintf(fp, "%d,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                all[s0 + i].id, all[s0 + i].N,
                R.rb[0], R.rb[1], R.rb[2], R.rb[3], R.rb[4],
                R.mq[0], R.mq[1], R.mq[2], R.mq[3], R.mq[4],
                R.ek[0], R.ek[1], R.ek[2], R.ek[3], R.ek[4], R.dissent_g);
    }
    fclose(fp); free(h_o); free(all); cudaFree(d_j); cudaFree(d_o);
    printf("FINAL_P1_RIV_OK shard=%d cnt=%d\n", shard, cnt);
    return 0;
}
