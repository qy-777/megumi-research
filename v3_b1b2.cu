// MEGUMI-Papers-10h-v3 P0-B1/B2 (High-Occupancy 4,096 Worlds):
// - B1: Clean Public vs Secret funding (ZERO rewriting perc_dec by cand==state! Identical realized payoffs!)
//       Decomposes: TotalDelta = k_fund - self_sub + non_funded_delta
// - B2: FULL 2x2 (Majority vs Bayes Decision) x (Majority vs Bayes Accountability) with EXACT counterfactual Bayes recomputation!
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct B12Job {
    int id;
    int N;       // 32, 256
    float q_ind;
    float q_sh;
    float c_ind;
    float w_org;
    float pun_m;
    int k_fund;  // 1, 4, 16
};

struct B12Res {
    // B2 4 cells: 0=(MajDec,MajAcc), 1=(MajDec,BayAcc), 2=(BayDec,MajAcc), 3=(BayDec,BayAcc)
    float err_b2[4];
    // B1: 0=Base, 1=PublicFund, 2=SecretFund (realized-payoff Bandit for Secret!)
    float err_b1[3];
    float non_funded_delta_pub; // change in non-funded agents' private checks (Public - Base)
    float non_funded_delta_sec; // change in non-funded agents' private checks (Secret - Base)
    float total_net_pub;        // (total_ind_pub - total_ind_base) / k_fund
    float total_net_sec;        // (total_ind_sec - total_ind_base) / k_fund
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

__global__ void v3_b12_kernel(const B12Job *jobs, B12Res *out, int n_jobs, int T, uint64_t seed_base) {
    int jid = blockIdx.x;
    if (jid >= n_jobs) return;
    B12Job J = jobs[jid];
    int tid = threadIdx.x;
    int active = (tid < J.N);
    __shared__ int sh_state, sh_sig, sh_tie;
    __shared__ int sh_pos_all, sh_pos_ind, sh_cnt_ind, sh_cnt_sh, sh_nonf_ind;
    __shared__ uint64_t sh_rng;

    uint64_t bs = seed_base * 0x9e3779b97f4a7c15ULL + (uint64_t)J.id * 997ULL;
    float log_ind = logf(J.q_ind / (1.0f - J.q_ind));
    float log_sh = logf(J.q_sh / (1.0f - J.q_sh));
    int H = T / 2;
    int k_f = min(J.k_fund, J.N / 4);

    B12Res R;
    // B2: 4 exact cells (dec_bay in {0,1} x acc_bay in {0,1}) with EXACT counterfactual Bayes recomputation!
    for (int cell = 0; cell < 4; ++cell) {
        int dec_bay = (cell >> 1) & 1;
        int acc_bay = cell & 1;
        float reg_i = 0.0f, reg_s = 0.0f;
        uint64_t rng = (bs + 11ULL) ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
        if (tid == 0) sh_rng = bs + 11ULL;
        __syncthreads();
        int err_c = 0;
        for (int t = 0; t < T; ++t) {
            if (tid == 0) {
                sh_state = (u01(sh_rng) < 0.5f) ? 1 : -1;
                sh_sig = (u01(sh_rng) < J.q_sh) ? sh_state : -sh_state;
                sh_tie = (u01(sh_rng) < 0.5f) ? 1 : -1;
                sh_pos_all = 0; sh_pos_ind = 0; sh_cnt_ind = 0; sh_cnt_sh = 0;
            }
            __syncthreads();
            int ch = 0, rep = sh_sig, ind_sig = sh_sig;
            if (active) {
                float r0 = fmaxf(0.0f, reg_i), r1 = fmaxf(0.0f, reg_s);
                float p_ind = (r0 + r1 > 1e-6f) ? (r0 / (r0 + r1)) : 0.5f;
                ch = (u01(rng) < p_ind) ? 1 : 0;
                ind_sig = (u01(rng) < J.q_ind) ? sh_state : -sh_state;
                rep = ch ? ind_sig : sh_sig;
                if (rep == 1) atomicAdd(&sh_pos_all, 1);
                if (ch) { atomicAdd(&sh_cnt_ind, 1); if (rep == 1) atomicAdd(&sh_pos_ind, 1); }
                else atomicAdd(&sh_cnt_sh, 1);
            }
            __syncthreads();
            int maj_v = (sh_pos_all * 2 > J.N) ? 1 : ((sh_pos_all * 2 < J.N) ? -1 : sh_tie);
            float llr = (float)(2 * sh_pos_ind - sh_cnt_ind) * log_ind + (sh_cnt_sh > 0 ? (float)sh_sig * log_sh : 0.0f);
            int bay_v = (llr > 1e-6f) ? 1 : ((llr < -1e-6f) ? -1 : sh_tie);
            int dec_v = dec_bay ? bay_v : maj_v;
            if (active) {
                auto pay_b2 = [&](int cand, int is_ind) {
                    // EXACT counterfactual recomputation of BOTH maj_cf AND bay_cf!
                    int pos_cf = sh_pos_all - (rep == 1 ? 1 : 0) + (cand == 1 ? 1 : 0);
                    int maj_cf = (pos_cf * 2 > J.N) ? 1 : ((pos_cf * 2 < J.N) ? -1 : sh_tie);
                    int ci_cf = sh_cnt_ind - ch + is_ind;
                    int pi_cf = sh_pos_ind - (ch && rep == 1 ? 1 : 0) + (is_ind && cand == 1 ? 1 : 0);
                    int cs_cf = sh_cnt_sh - (1 - ch) + (1 - is_ind);
                    float llr_cf = (float)(2 * pi_cf - ci_cf) * log_ind + (cs_cf > 0 ? (float)sh_sig * log_sh : 0.0f);
                    int bay_cf = (llr_cf > 1e-6f) ? 1 : ((llr_cf < -1e-6f) ? -1 : sh_tie);
                    int d_cf = dec_bay ? bay_cf : maj_cf;
                    int ref_cf = acc_bay ? bay_cf : maj_cf;
                    float u = J.w_org * (d_cf == sh_state ? 1.0f : 0.0f) + (1.0f - J.w_org) * (cand == sh_state ? 1.0f : 0.0f) - (is_ind ? J.c_ind : 0.0f);
                    if (cand != ref_cf) u -= J.pun_m;
                    return u;
                };
                float ui = pay_b2(ind_sig, 1), us = pay_b2(sh_sig, 0), ug = ch ? ui : us;
                reg_i = fmaxf(0.0f, reg_i + (ui - ug));
                reg_s = fmaxf(0.0f, reg_s + (us - ug));
            }
            if (tid == 0 && t >= H && dec_v != sh_state) err_c++;
            __syncthreads();
        }
        if (tid == 0) R.err_b2[cell] = (float)err_c / (float)H;
        __syncthreads();
    }

    // B1: Clean Public vs Secret funding (identical realized payoffs, ZERO rewriting perc_dec!)
    float nf_base = 0.0f, nf_pub = 0.0f, nf_sec = 0.0f;
    float tot_base = 0.0f, tot_pub = 0.0f, tot_sec = 0.0f;
    for (int mode = 0; mode < 3; ++mode) {
        // mode: 0=Base, 1=PublicFund(FullCF knows k_f), 2=SecretFund(Realized-Payoff Bandit EXP3!)
        float reg_i = 0.0f, reg_s = 0.0f;
        float lw_i = 0.0f, lw_s = 0.0f;
        uint64_t rng = (bs + 77ULL) ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
        if (tid == 0) sh_rng = bs + 77ULL;
        __syncthreads();
        int err_c = 0;
        float nf_acc = 0.0f, tot_acc = 0.0f;
        for (int t = 0; t < T; ++t) {
            if (tid == 0) {
                sh_state = (u01(sh_rng) < 0.5f) ? 1 : -1;
                sh_sig = (u01(sh_rng) < J.q_sh) ? sh_state : -sh_state;
                sh_tie = (u01(sh_rng) < 0.5f) ? 1 : -1;
                sh_pos_all = 0; sh_cnt_ind = 0; sh_nonf_ind = 0;
            }
            __syncthreads();
            int is_f = (active && mode > 0 && tid < k_f);
            int ch = 0, rep = sh_sig, ind_sig = sh_sig;
            float p_ind = 0.5f;
            if (active) {
                if (mode < 2) {
                    float r0 = fmaxf(0.0f, reg_i), r1 = fmaxf(0.0f, reg_s);
                    p_ind = (r0 + r1 > 1e-6f) ? (r0 / (r0 + r1)) : 0.5f;
                } else {
                    float mx = fmaxf(lw_i, lw_s);
                    float ei = expf(lw_i - mx), es = expf(lw_s - mx);
                    p_ind = 0.94f * (ei / (ei + es)) + 0.03f;
                }
                ch = is_f ? 1 : ((u01(rng) < p_ind) ? 1 : 0);
                ind_sig = (u01(rng) < J.q_ind) ? sh_state : -sh_state;
                rep = ch ? ind_sig : sh_sig;
                if (rep == 1) atomicAdd(&sh_pos_all, 1);
                if (ch) {
                    atomicAdd(&sh_cnt_ind, 1);
                    if (tid >= k_f) atomicAdd(&sh_nonf_ind, 1);
                }
            }
            __syncthreads();
            int maj_v = (sh_pos_all * 2 > J.N) ? 1 : ((sh_pos_all * 2 < J.N) ? -1 : sh_tie);
            if (active && !is_f) {
                auto pay_real = [&](int cand, int is_ind) {
                    int pos_cf = sh_pos_all - (rep == 1 ? 1 : 0) + (cand == 1 ? 1 : 0);
                    int maj_cf = (pos_cf * 2 > J.N) ? 1 : ((pos_cf * 2 < J.N) ? -1 : sh_tie);
                    float u = J.w_org * (maj_cf == sh_state ? 1.0f : 0.0f) + (1.0f - J.w_org) * (cand == sh_state ? 1.0f : 0.0f) - (is_ind ? J.c_ind : 0.0f);
                    if (cand != maj_cf) u -= J.pun_m;
                    return u;
                };
                if (mode < 2) {
                    float ui = pay_real(ind_sig, 1), us = pay_real(sh_sig, 0), ug = ch ? ui : us;
                    reg_i = fmaxf(0.0f, reg_i + (ui - ug));
                    reg_s = fmaxf(0.0f, reg_s + (us - ug));
                } else {
                    float ug = pay_real(rep, ch);
                    float rn = (ug + 3.5f) / 5.5f;
                    if (ch == 1) lw_i += 0.04f * (rn / fmaxf(0.03f, p_ind));
                    else lw_s += 0.04f * (rn / fmaxf(0.03f, 1.0f - p_ind));
                    float mx = fmaxf(lw_i, lw_s); lw_i -= mx; lw_s -= mx;
                }
            }
            if (tid == 0 && t >= H) {
                if (maj_v != sh_state) err_c++;
                nf_acc += (float)sh_nonf_ind;
                tot_acc += (float)sh_cnt_ind;
            }
            __syncthreads();
        }
        if (tid == 0) {
            R.err_b1[mode] = (float)err_c / (float)H;
            if (mode == 0) { nf_base = nf_acc / H; tot_base = tot_acc / H; }
            if (mode == 1) { nf_pub = nf_acc / H; tot_pub = tot_acc / H; }
            if (mode == 2) { nf_sec = nf_acc / H; tot_sec = tot_acc / H; }
        }
        __syncthreads();
    }

    if (tid == 0) {
        R.non_funded_delta_pub = nf_pub - nf_base;
        R.non_funded_delta_sec = nf_sec - nf_base;
        R.total_net_pub = (tot_pub - tot_base) / (float)max(1, k_f);
        R.total_net_sec = (tot_sec - tot_base) / (float)max(1, k_f);
        out[jid] = R;
    }
}

int main(int argc, char **argv) {
    int shard = atoi(argv[1]), n_shards = atoi(argv[2]);
    const char *out_path = argv[3];
    int T = (argc > 4) ? atoi(argv[4]) : 4096;
    uint64_t seed_base = (argc > 5) ? strtoull(argv[5], nullptr, 10) : 9501ULL;

    constexpr int N_ALL = 4096;
    B12Job *all = (B12Job *)malloc(N_ALL * sizeof(B12Job));
    uint64_t hrng = 0xdeadbeef12345678ULL;
    auto hu01 = [&]() {
        uint64_t z = (hrng += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return ((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
    };
    const int KFS[3] = {1, 4, 16};
    for (int i = 0; i < N_ALL; ++i) {
        all[i] = {i, (i % 2 == 0) ? 32 : 256,
                  0.58f + 0.22f * hu01(), 0.65f + 0.25f * hu01(),
                  0.03f + 0.15f * hu01(), 0.25f + 0.65f * hu01(),
                  0.15f + 0.85f * hu01(), KFS[i % 3]};
    }

    int s0 = (N_ALL * shard) / n_shards, s1 = (N_ALL * (shard + 1)) / n_shards, cnt = s1 - s0;
    if (cnt <= 0) { free(all); return 0; }
    B12Job *d_j; B12Res *d_o;
    cudaMalloc(&d_j, cnt * sizeof(B12Job)); cudaMalloc(&d_o, cnt * sizeof(B12Res));
    cudaMemcpy(d_j, all + s0, cnt * sizeof(B12Job), cudaMemcpyHostToDevice);
    v3_b12_kernel<<<cnt, 256>>>(d_j, d_o, cnt, T, seed_base);
    cudaDeviceSynchronize();
    B12Res *h_o = (B12Res *)malloc(cnt * sizeof(B12Res));
    cudaMemcpy(h_o, d_o, cnt * sizeof(B12Res), cudaMemcpyDeviceToHost);

    FILE *fp = fopen(out_path, "w");
    fprintf(fp, "id,N,q_ind,q_sh,c_ind,w_org,pun_m,k_f,b2_00,b2_01,b2_10,b2_11,b1_0,b1_1,b1_2,nf_pub,nf_sec,tn_pub,tn_sec\n");
    for (int i = 0; i < cnt; ++i) {
        B12Job &J = all[s0 + i]; B12Res &R = h_o[i];
        fprintf(fp, "%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f\n",
                J.id, J.N, J.q_ind, J.q_sh, J.c_ind, J.w_org, J.pun_m, J.k_fund,
                R.err_b2[0], R.err_b2[1], R.err_b2[2], R.err_b2[3],
                R.err_b1[0], R.err_b1[1], R.err_b1[2],
                R.non_funded_delta_pub, R.non_funded_delta_sec, R.total_net_pub, R.total_net_sec);
    }
    fclose(fp); free(h_o); free(all); cudaFree(d_j); cudaFree(d_o);
    printf("V3_B1B2_OK shard=%d cnt=%d\n", shard, cnt);
    return 0;
}
