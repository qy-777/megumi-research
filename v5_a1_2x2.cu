// MEGUMI v5 P0-1: A1 Full 2x2 Decomposition (Update Algorithm x Feedback Regime) + Zero-Floor Decay
// - 4 learners on IDENTICAL 4,096 sealed worlds (R=1..16 whitelist):
//   L0 = RegretMatch + Full-CF
//   L1 = ExpWeight   + Full-CF      (NEW: isolates algorithm vs feedback!)
//   L2 = RegretMatch + Bandit-IW    (NEW: importance-weighted RegretMatch!)
//   L3 = ExpWeight   + Bandit-IW    (EXP3 with true 1/sqrt(t) decay -> 0 floor!)
// - Mechanism Check: ZERO hardcoded strategy probabilities; agents choose purely from realized/CF payoffs!
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct V5A1Job {
    int id;
    int N;       // 32, 256
    float q_ind;
    float q_sh;
    float c_ind;
    float copy_err;
    float pun_w;
    float pun_m;
};

struct V5A1Res {
    // 4 learners (L0..L3) x 3 rules (0=R000, 1=R100 PunWrong, 2=R010 PunMin)
    float rb[4][3];
    float mq[4][3];
    float pz[4][3];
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
__device__ __forceinline__ float exact_shared_llr(int k, int m, float q_s, float e) {
    if (m <= 0) return 0.0f;
    int diff = 2 * k - m;
    if (diff == 0) return 0.0f;
    if (e <= 1e-6f) return (diff > 0 ? 1.0f : -1.0f) * logf(q_s / (1.0f - q_s));
    if (fabsf(e - 0.5f) < 1e-5f) return 0.0f;
    float log_ab = (float)diff * logf((1.0f - e) / e);
    if (log_ab > 30.0f) return logf(q_s / (1.0f - q_s));
    if (log_ab < -30.0f) return logf((1.0f - q_s) / q_s);
    float r = expf(log_ab);
    return logf((q_s * r + (1.0f - q_s)) / ((1.0f - q_s) * r + q_s));
}

__device__ void sim_v5_a1(const V5A1Job &J, int learner, int ridx, int T, uint64_t seed,
                          float &o_rb, float &o_mq, float &o_pz) {
    int pw = (ridx == 1) ? 1 : 0;
    int pm = (ridx == 2) ? 1 : 0;
    int is_exp = (learner == 1 || learner == 3);
    int is_bandit = (learner == 2 || learner == 3);

    int tid = threadIdx.x;
    int active = (tid < J.N);
    __shared__ int sh_state, sh_sig, sh_tie;
    __shared__ int sh_pos_all, sh_pos_ind, sh_cnt_ind, sh_cnt_sh, sh_pos_sh;
    __shared__ uint64_t sh_rng;
    if (tid == 0) sh_rng = seed;
    __syncthreads();

    float reg_i = 0.0f, reg_s = 0.0f;
    float lw_i = 0.0f, lw_s = 0.0f;
    uint64_t rng = seed ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
    float log_ind = logf(J.q_ind / (1.0f - J.q_ind));

    int err_b = 0, cnt_z = 0, my_q = 0;
    int H = T / 2;

    for (int t = 0; t < T; ++t) {
        if (tid == 0) {
            sh_state = (u01(sh_rng) < 0.5f) ? 1 : -1;
            sh_sig = (u01(sh_rng) < J.q_sh) ? sh_state : -sh_state;
            sh_tie = (u01(sh_rng) < 0.5f) ? 1 : -1;
            sh_pos_all = 0; sh_pos_ind = 0; sh_cnt_ind = 0; sh_cnt_sh = 0; sh_pos_sh = 0;
        }
        __syncthreads();

        int ch = 0, rep = 1, ind_sig = 1, sh_rep = 1;
        float p_ind = 0.5f;
        // True zero-floor decaying exploration for Bandit modes: gamma_t = 0.20 / sqrt(t + 16)
        float gam = is_bandit ? (0.20f / sqrtf((float)(t + 16))) : 0.0f;
        if (active) {
            float base_p;
            if (!is_exp) {
                float r0 = fmaxf(0.0f, reg_i), r1 = fmaxf(0.0f, reg_s);
                base_p = (r0 + r1 > 1e-6f) ? (r0 / (r0 + r1)) : 0.5f;
            } else {
                float mx = fmaxf(lw_i, lw_s);
                float ei = expf(lw_i - mx), es = expf(lw_s - mx);
                base_p = ei / (ei + es);
            }
            p_ind = (1.0f - gam) * base_p + 0.5f * gam;
            ch = (u01(rng) < p_ind) ? 1 : 0;
            float u1 = u01(rng), u2 = u01(rng);
            ind_sig = (u1 < J.q_ind) ? sh_state : -sh_state;
            sh_rep = (u2 < J.copy_err) ? -sh_sig : sh_sig;
            rep = ch ? ind_sig : sh_rep;

            if (rep == 1) atomicAdd(&sh_pos_all, 1);
            if (ch) { atomicAdd(&sh_cnt_ind, 1); if (rep == 1) atomicAdd(&sh_pos_ind, 1); }
            else { atomicAdd(&sh_cnt_sh, 1); if (rep == 1) atomicAdd(&sh_pos_sh, 1); }
        }
        __syncthreads();

        float llr = (float)(2 * sh_pos_ind - sh_cnt_ind) * log_ind + exact_shared_llr(sh_pos_sh, sh_cnt_sh, J.q_sh, J.copy_err);
        int bay_v = (llr > 1e-6f) ? 1 : ((llr < -1e-6f) ? -1 : sh_tie);

        if (active) {
            auto pay_cf = [&](int cand, int is_ind) {
                int pos_cf = sh_pos_all - (rep == 1 ? 1 : 0) + (cand == 1 ? 1 : 0);
                int maj_cf = (pos_cf * 2 > J.N) ? 1 : ((pos_cf * 2 < J.N) ? -1 : sh_tie);
                float u = (cand == sh_state ? 1.0f : 0.0f) - (is_ind ? J.c_ind : 0.0f);
                if (pw && cand != sh_state) u -= J.pun_w;
                if (pm && cand != maj_cf) u -= J.pun_m;
                return u;
            };
            float eta = 0.04f;
            if (!is_bandit) {
                float ui = pay_cf(ind_sig, 1), us = pay_cf(sh_rep, 0), ug = ch ? ui : us;
                if (!is_exp) {
                    reg_i = fmaxf(0.0f, reg_i + (ui - ug));
                    reg_s = fmaxf(0.0f, reg_s + (us - ug));
                } else {
                    float ri = (ui + 3.5f) / 5.5f, rs = (us + 3.5f) / 5.5f;
                    lw_i += eta * ri; lw_s += eta * rs;
                    float mx = fmaxf(lw_i, lw_s); lw_i -= mx; lw_s -= mx;
                }
            } else {
                // Bandit IW: ONLY uses realized payoff of chosen action!
                float ug = pay_cf(rep, ch);
                float rn = (ug + 3.5f) / 5.5f;
                float r_hat_i = (ch == 1) ? (rn / fmaxf(1e-3f, p_ind)) : 0.0f;
                float r_hat_s = (ch == 0) ? (rn / fmaxf(1e-3f, 1.0f - p_ind)) : 0.0f;
                if (!is_exp) {
                    float r_got = ch ? r_hat_i : r_hat_s;
                    reg_i = fmaxf(0.0f, reg_i + (r_hat_i - r_got));
                    reg_s = fmaxf(0.0f, reg_s + (r_hat_s - r_got));
                } else {
                    lw_i += eta * r_hat_i; lw_s += eta * r_hat_s;
                    float mx = fmaxf(lw_i, lw_s); lw_i -= mx; lw_s -= mx;
                }
            }
            if (t >= H && rep == sh_state) my_q++;
        }

        if (tid == 0 && t >= H) {
            if (bay_v != sh_state) err_b++;
            if (sh_cnt_ind == 0) cnt_z++;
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
        o_pz = (float)cnt_z / (float)H;
    }
    __syncthreads();
}

__global__ void v5_a1_kernel(const V5A1Job *jobs, V5A1Res *out, int n_jobs, int T, uint64_t seed_base) {
    int jid = blockIdx.x;
    if (jid >= n_jobs) return;
    V5A1Job J = jobs[jid];
    uint64_t s = seed_base * 0x9e3779b97f4a7c15ULL + (uint64_t)J.id * 997ULL;
    V5A1Res R;
    for (int l = 0; l < 4; ++l)
      for (int r = 0; r < 3; ++r)
        sim_v5_a1(J, l, r, T, s + 19ULL, R.rb[l][r], R.mq[l][r], R.pz[l][r]);
    if (threadIdx.x == 0) out[jid] = R;
}

int main(int argc, char **argv) {
    int shard = atoi(argv[1]), n_shards = atoi(argv[2]);
    const char *out_path = argv[3];
    int T = (argc > 4) ? atoi(argv[4]) : 4096;
    uint64_t seed_base = (argc > 5) ? strtoull(argv[5], nullptr, 10) : 12001ULL;

    constexpr int N_ALL = 4096;
    V5A1Job *all = (V5A1Job *)malloc(N_ALL * sizeof(V5A1Job));
    uint64_t hrng = 0xabcdef9876543210ULL;
    auto hu01 = [&]() {
        uint64_t z = (hrng += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return ((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < N_ALL; ++i)
        all[i] = {i, (i % 2 == 0) ? 32 : 256, 0.58f + 0.22f * hu01(), 0.65f + 0.25f * hu01(),
                  0.03f + 0.16f * hu01(), 0.0f + 0.12f * hu01(), 0.20f + 0.80f * hu01(), 0.20f + 0.80f * hu01()};

    int s0 = (N_ALL * shard) / n_shards, s1 = (N_ALL * (shard + 1)) / n_shards, cnt = s1 - s0;
    if (cnt <= 0) { free(all); return 0; }
    V5A1Job *d_j; V5A1Res *d_o;
    cudaMalloc(&d_j, cnt * sizeof(V5A1Job)); cudaMalloc(&d_o, cnt * sizeof(V5A1Res));
    cudaMemcpy(d_j, all + s0, cnt * sizeof(V5A1Job), cudaMemcpyHostToDevice);
    v5_a1_kernel<<<cnt, 256>>>(d_j, d_o, cnt, T, seed_base);
    cudaDeviceSynchronize();
    V5A1Res *h_o = (V5A1Res *)malloc(cnt * sizeof(V5A1Res));
    cudaMemcpy(h_o, d_o, cnt * sizeof(V5A1Res), cudaMemcpyDeviceToHost);

    FILE *fp = fopen(out_path, "w");
    fprintf(fp, "id,N,l0_rb0,l0_rb1,l0_rb2,l0_mq0,l0_mq1,l1_rb0,l1_rb1,l1_rb2,l1_mq0,l1_mq1,"
                "l2_rb0,l2_rb1,l2_rb2,l2_mq0,l2_mq1,l3_rb0,l3_rb1,l3_rb2,l3_mq0,l3_mq1\n");
    for (int i = 0; i < cnt; ++i) {
        V5A1Res &R = h_o[i];
        fprintf(fp, "%d,%d,%.5f,%.5f,%.5f,%.4f,%.4f,%.5f,%.5f,%.5f,%.4f,%.4f,%.5f,%.5f,%.5f,%.4f,%.4f,%.5f,%.5f,%.5f,%.4f,%.4f\n",
                all[s0 + i].id, all[s0 + i].N,
                R.rb[0][0], R.rb[0][1], R.rb[0][2], R.mq[0][0], R.mq[0][1],
                R.rb[1][0], R.rb[1][1], R.rb[1][2], R.mq[1][0], R.mq[1][1],
                R.rb[2][0], R.rb[2][1], R.rb[2][2], R.mq[2][0], R.mq[2][1],
                R.rb[3][0], R.rb[3][1], R.rb[3][2], R.mq[3][0], R.mq[3][1]);
    }
    fclose(fp); free(h_o); free(all); cudaFree(d_j); cudaFree(d_o);
    printf("V5_A1_2X2_OK shard=%d cnt=%d\n", shard, cnt);
    return 0;
}
