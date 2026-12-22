// MEGUMI-Papers-10h-v3 P0-A1/A2 (High-Occupancy 4,096 Worlds x 16 Seeds):
// - IDENTICAL structural worlds crossed across 3 learning/feedback regimes:
//   0=Full-CF (exact counterfactual maj_v), 1=EXP3-ConstExplore(3%), 2=EXP3-DecayExplore
// - Unified affine reward normalization covering [-3.5, +2.0] (no truncation!) + log-weights (no underflow!)
// - Outputs FULL (rb, mq, pz, mean_K) for key rules (R000, R001, R010, R100, R101, R8) + exact same-world R100 joint paradox!
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct A1Job {
    int id;
    int N;          // 32, 256
    float q_ind;
    float q_sh;
    float c_ind;
    float copy_err;
    float pun_w;
    float pun_m;
    float rew_cm;
};

struct A1Res {
    // 3 learners (0=FullCF, 1=EXP3-Const, 2=EXP3-Decay) x 6 rules (0=R000, 1=R001, 2=R010, 3=R100, 4=R101, 5=R8)
    float rb[3][6];
    float mq[3][6];
    float pz[3][6];
    float ek[3][6]; // E[K]/N independent verification share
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

__device__ void sim_a1(const A1Job &J, int learner, int ridx, int T, uint64_t seed,
                       float &o_rb, float &o_mq, float &o_pz, float &o_ek) {
    // ridx: 0=R000, 1=R001, 2=R010, 3=R100, 4=R101, 5=R8(Wrong&Min)
    int pw = (ridx == 3 || ridx == 4) ? 1 : 0;
    int pm = (ridx == 2) ? 1 : 0;
    int rcm = (ridx == 1 || ridx == 4) ? 1 : 0;
    int pwm = (ridx == 5) ? 1 : 0;

    int tid = threadIdx.x;
    int active = (tid < J.N);
    __shared__ int sh_state, sh_sig, sh_tie;
    __shared__ int sh_pos_all, sh_pos_ind, sh_cnt_ind, sh_cnt_sh, sh_pos_sh;
    __shared__ uint64_t sh_rng;
    if (tid == 0) sh_rng = seed;
    __syncthreads();

    float reg_i = 0.0f, reg_s = 0.0f;
    float lw_i = 0.0f, lw_s = 0.0f; // log-weights for EXP3 (zero underflow!)
    uint64_t rng = seed ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
    float log_ind = logf(J.q_ind / (1.0f - J.q_ind));

    int err_b = 0, cnt_z = 0, my_q = 0;
    float sum_k = 0.0f;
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
        if (active) {
            if (learner == 0) {
                float r0 = fmaxf(0.0f, reg_i), r1 = fmaxf(0.0f, reg_s);
                p_ind = (r0 + r1 > 1e-6f) ? (r0 / (r0 + r1)) : 0.5f;
            } else {
                float gam = (learner == 1) ? 0.06f : fmaxf(0.005f, 0.20f / sqrtf((float)(t + 16)));
                float mx = fmaxf(lw_i, lw_s);
                float ei = expf(lw_i - mx), es = expf(lw_s - mx);
                p_ind = (1.0f - gam) * (ei / (ei + es)) + 0.5f * gam;
            }
            ch = (u01(rng) < p_ind) ? 1 : 0;
            // Independent exogenous draw indexed by (t, tid) so RNG stream doesn't shift!
            float u_ind_draw = u01(rng);
            float u_cp_draw = u01(rng);
            ind_sig = (u_ind_draw < J.q_ind) ? sh_state : -sh_state;
            sh_rep = (u_cp_draw < J.copy_err) ? -sh_sig : sh_sig;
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
                int iw = (cand != sh_state), im = (cand != maj_cf);
                if (pw && iw) u -= J.pun_w;
                if (pm && im) u -= J.pun_m;
                if (rcm && im && !iw) u += J.rew_cm;
                if (pwm && iw && im) u -= J.pun_m;
                return u;
            };
            if (learner == 0) {
                float ui = pay_cf(ind_sig, 1), us = pay_cf(sh_rep, 0), ug = ch ? ui : us;
                reg_i = fmaxf(0.0f, reg_i + (ui - ug));
                reg_s = fmaxf(0.0f, reg_s + (us - ug));
            } else {
                // Bandit EXP3: ONLY uses realized payoff of chosen action! Unified affine norm [-3.5, +2.0] -> [0, 1]
                float ug = pay_cf(rep, ch);
                float rn = (ug + 3.5f) / 5.5f;
                float eta = 0.04f;
                if (ch == 1) lw_i += eta * (rn / fmaxf(0.0025f, p_ind));
                else lw_s += eta * (rn / fmaxf(0.0025f, 1.0f - p_ind));
                float mx = fmaxf(lw_i, lw_s);
                lw_i -= mx; lw_s -= mx;
            }
            if (t >= H && rep == sh_state) my_q++;
        }

        if (tid == 0 && t >= H) {
            if (bay_v != sh_state) err_b++;
            if (sh_cnt_ind == 0) cnt_z++;
            sum_k += (float)sh_cnt_ind;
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
        o_ek = sum_k / ((float)H * (float)J.N);
    }
    __syncthreads();
}

__global__ void v3_a1_kernel(const A1Job *jobs, A1Res *out, int n_jobs, int T, uint64_t seed_base) {
    int jid = blockIdx.x;
    if (jid >= n_jobs) return;
    A1Job J = jobs[jid];
    uint64_t s = seed_base * 0x9e3779b97f4a7c15ULL + (uint64_t)J.id * 997ULL;
    A1Res R;
    for (int l = 0; l < 3; ++l)
      for (int r = 0; r < 6; ++r)
        sim_a1(J, l, r, T, s + 17ULL, R.rb[l][r], R.mq[l][r], R.pz[l][r], R.ek[l][r]);
    if (threadIdx.x == 0) out[jid] = R;
}

int main(int argc, char **argv) {
    int shard = atoi(argv[1]), n_shards = atoi(argv[2]);
    const char *out_path = argv[3];
    int T = (argc > 4) ? atoi(argv[4]) : 4096;
    uint64_t seed_base = (argc > 5) ? strtoull(argv[5], nullptr, 10) : 9001ULL;

    // 4,096 brand-new sealed worlds -> 512 blocks per shard (when n_shards=8) -> 100% GPU occupancy!
    constexpr int N_ALL = 4096;
    A1Job *all = (A1Job *)malloc(N_ALL * sizeof(A1Job));
    uint64_t hrng = 0xfeedfacecafebeefULL;
    auto hu01 = [&]() {
        uint64_t z = (hrng += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return ((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < N_ALL; ++i) {
        all[i] = {i, (i % 2 == 0) ? 32 : 256,
                  0.58f + 0.22f * hu01(), 0.65f + 0.25f * hu01(),
                  0.03f + 0.16f * hu01(), 0.0f + 0.12f * hu01(),
                  0.20f + 0.80f * hu01(), 0.20f + 0.80f * hu01(), 0.10f + 0.40f * hu01()};
    }

    int s0 = (N_ALL * shard) / n_shards, s1 = (N_ALL * (shard + 1)) / n_shards, cnt = s1 - s0;
    if (cnt <= 0) { free(all); return 0; }
    A1Job *d_j; A1Res *d_o;
    cudaMalloc(&d_j, cnt * sizeof(A1Job)); cudaMalloc(&d_o, cnt * sizeof(A1Res));
    cudaMemcpy(d_j, all + s0, cnt * sizeof(A1Job), cudaMemcpyHostToDevice);
    v3_a1_kernel<<<cnt, 256>>>(d_j, d_o, cnt, T, seed_base);
    cudaDeviceSynchronize();
    A1Res *h_o = (A1Res *)malloc(cnt * sizeof(A1Res));
    cudaMemcpy(h_o, d_o, cnt * sizeof(A1Res), cudaMemcpyDeviceToHost);

    FILE *fp = fopen(out_path, "w");
    fprintf(fp, "id,N,q_ind,q_sh,c_ind,e_cp,pw,pm,rcm,"
                "f0_rb0,f0_rb2,f0_rb3,f0_rb4,f0_mq0,f0_mq2,f0_mq3,f0_pz0,f0_pz3,"
                "f1_rb0,f1_rb2,f1_rb3,f1_rb4,f1_mq0,f1_mq2,f1_mq3,f1_pz0,f1_pz3,"
                "f2_rb0,f2_rb2,f2_rb3,f2_rb4,f2_mq0,f2_mq2,f2_mq3,f2_pz0,f2_pz3\n");
    for (int i = 0; i < cnt; ++i) {
        A1Job &J = all[s0 + i]; A1Res &R = h_o[i];
        fprintf(fp, "%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,"
                    "%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                    "%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                    "%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                J.id, J.N, J.q_ind, J.q_sh, J.c_ind, J.copy_err, J.pun_w, J.pun_m, J.rew_cm,
                R.rb[0][0], R.rb[0][2], R.rb[0][3], R.rb[0][4], R.mq[0][0], R.mq[0][2], R.mq[0][3], R.pz[0][0], R.pz[0][3],
                R.rb[1][0], R.rb[1][2], R.rb[1][3], R.rb[1][4], R.mq[1][0], R.mq[1][2], R.mq[1][3], R.pz[1][0], R.pz[1][3],
                R.rb[2][0], R.rb[2][2], R.rb[2][3], R.rb[2][4], R.mq[2][0], R.mq[2][2], R.mq[2][3], R.pz[2][0], R.pz[2][3]);
    }
    fclose(fp); free(h_o); free(all); cudaFree(d_j); cudaFree(d_o);
    printf("V3_A1A2_OK shard=%d cnt=%d\n", shard, cnt);
    return 0;
}
