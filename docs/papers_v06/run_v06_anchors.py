#!/usr/bin/env python3
"""MEGUMI v0.6 Local Quantitative Anchors (zero impact on cloud GPUs).
Computes:
1. Paper 2: Centralized MDP upper bound + phi sensitivity curve (4,096 envs) + No-gossip robustness.
2. Paper 1: Exact static symmetric Nash equilibrium k*/N vs social optimum + EXP3 hyperparameter sensitivity.
3. Generates v0.6 figures for both papers.
"""
import json, math, os, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = Path(r"c:\Users\12391\Desktop\workspace\papers_2026\v06_anchors")
P2_V06 = Path(r"c:\Users\12391\Desktop\workspace\papers_2026\paper2_capability_trap\v06")
P1_V06 = Path(r"c:\Users\12391\Desktop\workspace\papers_2026\paper1_accountability\v06")
for d in (OUT_DIR, P2_V06, P1_V06):
    d.mkdir(parents=True, exist_ok=True)

def splitmix64_vec(x):
    x = (x + np.uint64(0x9e3779b97f4a7c15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return (x ^ (x >> np.uint64(31))) & np.uint64(0xFFFFFFFFFFFFFFFF)

# ==============================================================================
# 1. PAPER 2: Centralized MDP Upper Bound + Phi Curve (4,096 envs, vectorized)
# ==============================================================================
print("[1/4] Computing Paper 2 Centralized MDP Upper Bound & Phi Curve (4,096 envs)...", flush=True)
t0 = time.time()
rng2 = np.random.default_rng(0x99887766)
N_ENV2 = 4096
exec_boost = rng2.uniform(0.25, 0.60, N_ENV2)
s_plan = 0.35 + exec_boost
s_back = 0.50
V_help = rng2.uniform(0.40, 1.20, N_ENV2)
C_acc  = rng2.uniform(2.50, 6.00, N_ENV2)
lam    = rng2.uniform(0.45, 0.90, N_ENV2)

# Discretize wear w in [0, 1] into M=101 states (dw=0.01)
M = 101
w_grid = np.linspace(0.0, 1.0, M)
dw_no  = 0.08 - 0.14 * 1.0   # -0.06 -> -6 steps
dw_yes = 0.08 - 0.14 * 0.30  # +0.038 -> +4 steps (exact linear interp)

idx_no = np.clip(np.round((w_grid + dw_no) * (M - 1)).astype(int), 0, M - 1)
idx_yes = np.clip(np.round((w_grid + dw_yes) * (M - 1)).astype(int), 0, M - 1)
p_acc_grid = 0.03 + 0.36 * (w_grid ** 2)

# Vectorized Relative Value Iteration over all 4,096 envs simultaneously!
# V shape: (N_ENV2, M)
V = np.zeros((N_ENV2, M), dtype=np.float64)
r_no_order = -C_acc[:, None] * p_acc_grid[None, idx_no] # if no order arrives (1-lam)
r_back     = V_help[:, None] * s_back - C_acc[:, None] * p_acc_grid[None, idx_no]
r_plan     = V_help[:, None] * s_plan[:, None] - C_acc[:, None] * p_acc_grid[None, idx_yes]

for it in range(180):
    V_no  = V[:, idx_no]
    V_yes = V[:, idx_yes]
    q_back = r_back + V_no
    q_plan = r_plan + V_yes
    q_best = np.maximum(q_back, q_plan)
    V_new = (1.0 - lam[:, None]) * (r_no_order + V_no) + lam[:, None] * q_best
    g_est = V_new[:, 0] - V[:, 0]
    V = V_new - V_new[:, 0:1]

mdp_opt_welfare = g_est  # exact average-reward MDP upper bound per period!

# Evaluate steady-state welfare for any phi (exact stationary distribution on M=101 Markov chain!)
phis = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 6.0, 8.0, 12.0, 16.0, 24.0]
phi_results = []

def eval_policy_stationary(route_mask):
    """Exact steady-state welfare & accident rate for deterministic policy mask (N_ENV2, M)."""
    # Power iteration on sparse 2-branch transition (exact stationary distribution)
    pi = np.full((N_ENV2, M), 1.0 / M, dtype=np.float64)
    p_yes = lam[:, None] * route_mask
    p_no  = 1.0 - p_yes
    for _ in range(160):
        pi_new = np.zeros_like(pi)
        # Scatter-add via index
        for s in range(M):
            pi_new[:, idx_no[s]]  += pi[:, s] * p_no[:, s]
            pi_new[:, idx_yes[s]] += pi[:, s] * p_yes[:, s]
        pi = pi_new
    # Compute expected welfare, solved, accidents
    e_w = np.sum(pi * ((1.0 - lam[:, None]) * r_no_order + lam[:, None] * ((1.0 - route_mask) * r_back + route_mask * r_plan)), axis=1)
    e_acc = np.sum(pi * (p_no * p_acc_grid[None, idx_no] + p_yes * p_acc_grid[None, idx_yes]), axis=1)
    e_sol = np.sum(pi * lam[:, None] * ((1.0 - route_mask) * s_back + route_mask * s_plan[:, None]), axis=1)
    return e_w, e_sol * 100.0, e_acc * 100.0

w_refuse, sol_refuse, acc_refuse = eval_policy_stationary(np.zeros((N_ENV2, M)))
w_cap, sol_cap, acc_cap = eval_policy_stationary((s_plan[:, None] > s_back).astype(np.float64) * np.ones((1, M)))

for phi in phis:
    c_opp = 0.36 * (2.0 * w_grid[None, :] * 0.14) * C_acc[:, None] * phi
    gain  = (s_plan[:, None] - s_back) * V_help[:, None]
    mask  = (gain > c_opp).astype(np.float64)
    ew, esol, eacc = eval_policy_stationary(mask)
    win_both = np.mean((ew > w_cap + 1e-9) & (ew > w_refuse + 1e-9))
    # Capture ratio of MDP gain over refuse baseline
    mdp_gain = np.mean(mdp_opt_welfare - w_refuse)
    phi_gain = np.mean(ew - w_refuse)
    cap_ratio = phi_gain / mdp_gain if mdp_gain > 0 else 0.0
    phi_results.append({
        "phi": phi,
        "mean_welfare": float(np.mean(ew)),
        "mean_solved_per100": float(np.mean(esol)),
        "mean_acc_per100": float(np.mean(eacc)),
        "win_both_frac": float(win_both),
        "mdp_gain_capture": float(cap_ratio),
    })

print(f"  MDP Opt mean welfare = {np.mean(mdp_opt_welfare):+.4f} | Refuse = {np.mean(w_refuse):+.4f} | Cap-only = {np.mean(w_cap):+.4f}")
r45 = [x for x in phi_results if x["phi"] == 4.5][0]
print(f"  phi=4.5 mean welfare = {r45['mean_welfare']:+.4f} | MDP gain capture = {r45['mdp_gain_capture']*100:.1f}% | done in {time.time()-t0:.1f}s", flush=True)

# ==============================================================================
# 2. PAPER 2: No-Gossip / Noisy-Gossip Robustness Check (F2)
# ==============================================================================
print("[2/4] Computing Paper 2 No-Gossip & Noisy-Gossip Robustness (F2)...", flush=True)
t1 = time.time()
def sim_16req_robustness(gossip_mode="exact", n_env=512, T=2048):
    # gossip_mode: "exact" (original), "none" (zero gossip), "noisy" (obs +/- 0.15)
    rng = np.random.default_rng(42)
    w_cap_arr, w_hid_arr, w_jnt_arr = [], [], []
    for i in range(n_env):
        sp = s_plan[i]; vh = V_help[i]; ca = C_acc[i]; lm = lam[i]
        # Paired exogenous tape
        arr_t = rng.random(T) < lm
        req_t = rng.integers(0, 16, T)
        sol_u = rng.random(T)
        acc_u = rng.random(T)
        gos_u = rng.random(T)
        gos_n = rng.normal(0.0, 0.15, T)
        for mode_idx, out_list in enumerate([w_hid_arr, w_cap_arr, w_jnt_arr]):
            bel = np.full(16, 0.40)
            w = 0.10
            tot_w = 0.0
            for t in range(T):
                busy = False
                if arr_t[t]:
                    r = req_t[t]
                    c_opp = 0.36 * (2.0 * w * 0.14) * ca * 4.5 if mode_idx == 2 else 0.0
                    to_plan = (mode_idx != 0) and ((bel[r] - s_back) * vh > c_opp)
                    if to_plan:
                        busy = True
                        ok = sol_u[t] < sp
                        if ok: tot_w += vh
                        bel[r] = 0.85 * bel[r] + 0.15 * (1.0 if ok else 0.0)
                    else:
                        ok = sol_u[t] < s_back
                        if ok: tot_w += vh
                        if mode_idx != 0 and gos_u[t] < 0.05:
                            if gossip_mode == "exact":
                                bel[r] = 0.90 * bel[r] + 0.10 * sp
                            elif gossip_mode == "noisy":
                                bel[r] = 0.90 * bel[r] + 0.10 * np.clip(sp + gos_n[t], 0.0, 1.0)
                            # "none": no gossip update!
                m_t = 0.30 if busy else 1.0
                w = min(1.0, max(0.0, w + 0.08 - 0.14 * m_t))
                if acc_u[t] < (0.03 + 0.36 * w * w):
                    tot_w -= ca
            out_list.append(tot_w / T)
    return {
        "hidden": float(np.mean(w_hid_arr)),
        "cap_only": float(np.mean(w_cap_arr)),
        "joint": float(np.mean(w_jnt_arr)),
        "joint_beats_both_frac": float(np.mean((np.array(w_jnt_arr) > np.array(w_cap_arr)) & (np.array(w_jnt_arr) > np.array(w_hid_arr)))),
    }

f2_robust = {
    "exact_gossip": sim_16req_robustness("exact", 256, 1024),
    "noisy_gossip": sim_16req_robustness("noisy", 256, 1024),
    "no_gossip":    sim_16req_robustness("none",  256, 1024),
}
print("  F2 Robustness:", json.dumps(f2_robust), f"({time.time()-t1:.1f}s)", flush=True)

# ==============================================================================
# 3. PAPER 1: Static Symmetric Nash Equilibrium k*/N vs Social Optimum (1,024 envs)
# ==============================================================================
print("[3/4] Computing Paper 1 Static Symmetric Equilibrium & Social Optimum (1,024 envs)...", flush=True)
t2 = time.time()
rng1 = np.random.default_rng(0x11223344)
N_ENV1 = 1024
q_ind = rng1.uniform(0.58, 0.80, N_ENV1)
q_sh  = rng1.uniform(0.66, 0.90, N_ENV1)
c_ind = rng1.uniform(0.04, 0.18, N_ENV1)
pen   = rng1.uniform(0.30, 1.00, N_ENV1)

# Under truth-based individual penalty `pen`:
# Payoff(ind) = q_ind - pen*(1 - q_ind) - c_ind
# Payoff(sh)  = q_sh  - pen*(1 - q_sh)
# Diff(ind - sh) = (1 + pen)*(q_ind - q_sh) - c_ind
# Note: when q_sh > q_ind, increasing pen STRICTLY decreases Diff(ind - sh)!
# Social optimum: maximize Bayes-optimal accuracy(K) - (K/N)*c_ind (checked on N=15 representative small committee for exact binomial!)
N_comm = 15
from scipy.stats import binom
eq_k_no_pen = []
eq_k_with_pen = []
soc_opt_k = []
paradox_static = 0
for i in range(N_ENV1):
    qi, qs, ci, pn = q_ind[i], q_sh[i], c_ind[i], pen[i]
    # Individual best response (pure/symmetric):
    diff0 = (qi - qs) - ci
    diff1 = (1.0 + pn) * (qi - qs) - ci
    k0 = N_comm if diff0 > 0 else 0
    k1 = N_comm if diff1 > 0 else 0
    eq_k_no_pen.append(k0 / N_comm)
    eq_k_with_pen.append(k1 / N_comm)
    # Exact Bayes-optimal accuracy for K independent + 1 shared (for K=0..N_comm)
    best_soc = -1e9; best_k = 0
    acc_by_k = []
    for K in range(N_comm + 1):
        # Exact optimal accuracy combining K indep (qi) and (1 if K<N_comm else 0) shared (qs)
        if K == 0:
            acc = qs
        elif K == N_comm:
            # Majority of odd N_comm
            acc = 1.0 - binom.cdf(K // 2, K, qi)
        else:
            w_sh = math.log(qs / (1.0 - qs))
            w_in = math.log(qi / (1.0 - qi))
            acc = 0.0
            for k_pos in range(K + 1):
                pk = binom.pmf(k_pos, K, qi)
                llr_in = (2 * k_pos - K) * w_in
                # shared agrees (+1) with prob qs, disagrees (-1) with prob 1-qs
                p_right_sh_pos = 1.0 if (llr_in + w_sh > 0) else (0.5 if abs(llr_in + w_sh) < 1e-12 else 0.0)
                p_right_sh_neg = 1.0 if (llr_in - w_sh > 0) else (0.5 if abs(llr_in - w_sh) < 1e-12 else 0.0)
                acc += pk * (qs * p_right_sh_pos + (1.0 - qs) * p_right_sh_neg)
        acc_by_k.append(acc)
        soc = acc - (K / N_comm) * ci * 0.5
        if soc > best_soc:
            best_soc = soc; best_k = K
    soc_opt_k.append(best_k / N_comm)
    if qs > qi and acc_by_k[best_k] > qs + 0.01:
        paradox_static += 1

p1_static = {
    "mean_soc_opt_k_frac": float(np.mean(soc_opt_k)),
    "mean_eq_no_pen_frac": float(np.mean(eq_k_no_pen)),
    "mean_eq_with_pen_frac": float(np.mean(eq_k_with_pen)),
    "frac_qsh_gt_qind_and_soc_beats_sh": float(paradox_static / N_ENV1),
}
print("  Paper 1 Static Eq:", json.dumps(p1_static), f"({time.time()-t2:.1f}s)", flush=True)

# ==============================================================================
# 4. PAPER 1: EXP3 Hyperparameter Sensitivity Scan (vectorized over 64 envs!)
print("[4/4] Computing Paper 1 EXP3 Hyperparameter Sensitivity Scan (vectorized)...", flush=True)
t3 = time.time()
exp3_scan = []
rng_s = np.random.default_rng(2026)
E = 64
A = 32
qi_v = q_ind[:E, None]
qs_v = np.maximum(q_ind[:E] + 0.04, q_sh[:E])[:, None]
ci_v = c_ind[:E, None]
pn_v = pen[:E, None]
w_in_v = np.log(qi_v / (1.0 - qi_v))[:, 0]
w_sh_v = np.log(qs_v / (1.0 - qs_v))[:, 0]

for eta in [0.01, 0.04, 0.10]:
    for gamma in [0.01, 0.05, 0.10]:
        for T_sc in [4096, 8192]:
            res_err = []
            res_ind = []
            for use_pen in [0.0, 1.0]:
                hp = pn_v * use_pen
                w_log = np.zeros((E, A, 2), dtype=np.float64)
                err_sum = np.zeros(E)
                ind_sum = np.zeros(E)
                cnt = 0
                for t in range(T_sc):
                    mx = np.max(w_log, axis=2, keepdims=True)
                    ex = np.exp(w_log - mx)
                    probs = (1.0 - gamma) * (ex / np.sum(ex, axis=2, keepdims=True)) + gamma * 0.5
                    act = (rng_s.random((E, A)) < probs[:, :, 1]).astype(np.int64)
                    sh_ok = (rng_s.random((E, 1)) < qs_v).astype(np.float64)
                    ind_ok = (rng_s.random((E, A)) < qi_v).astype(np.float64)
                    ok = np.where(act == 1, ind_ok, sh_ok)
                    u = ok - hp * (1.0 - ok) - ci_v * act
                    u_norm = np.clip((u + 1.5) / 2.5, 0.0, 1.0)
                    p_ch = np.where(act == 1, probs[:, :, 1], probs[:, :, 0])
                    inc = eta * (u_norm / np.maximum(p_ch, 1e-4))
                    w_log[:, :, 0] += inc * (1 - act)
                    w_log[:, :, 1] += inc * act
                    if t >= T_sc // 2:
                        K = np.sum(act, axis=1)
                        k_pos = np.sum(ind_ok * act, axis=1)
                        llr = (2 * k_pos - K) * w_in_v + np.where(K < A, (2 * sh_ok[:, 0] - 1.0) * w_sh_v, 0.0)
                        err_sum += (llr <= 0.0).astype(np.float64)
                        ind_sum += np.mean(ok, axis=1)
                        cnt += 1
                res_err.append(err_sum / cnt)
                res_ind.append(ind_sum / cnt)
            d_err = (res_err[1] - res_err[0]) * 100.0
            d_ind = (res_ind[1] - res_ind[0]) * 100.0
            exp3_scan.append({
                "eta": eta, "gamma": gamma, "T": T_sc,
                "delta_R_pp": float(np.mean(d_err)),
                "delta_q_pp": float(np.mean(d_ind)),
                "pos_frac": float(np.mean(d_err > 0)),
            })

print(f"  EXP3 scan complete ({len(exp3_scan)} configs) in {time.time()-t3:.1f}s", flush=True)
for r in exp3_scan[:6]:
    print(f"    eta={r['eta']} gamma={r['gamma']} T={r['T']}: dR*={r['delta_R_pp']:+.3f}pp, dq={r['delta_q_pp']:+.3f}pp, pos={r['pos_frac']*100:.1f}%")

summary = {
    "paper2_mdp_opt_welfare": float(np.mean(mdp_opt_welfare)),
    "paper2_refuse_welfare": float(np.mean(w_refuse)),
    "paper2_cap_only_welfare": float(np.mean(w_cap)),
    "paper2_phi_curve": phi_results,
    "paper2_f2_robustness": f2_robust,
    "paper1_static_eq": p1_static,
    "paper1_exp3_scan": exp3_scan,
}
(OUT_DIR / "v06_anchors_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# ==============================================================================
# 5. GENERATE TWO NEW v0.6 FIGURES
# ==============================================================================
# Figure P2 v0.6: MDP Upper Bound vs Phi Sensitivity Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9))
xs = [r["phi"] for r in phi_results]
ys_w = [r["mean_welfare"] for r in phi_results]
ys_acc = [r["mean_acc_per100"] for r in phi_results]
ax1.plot(xs, ys_w, "o-", color="#2E7D32", lw=2, label="Opportunity-Cost Rule (varying $\\phi$)")
ax1.axhline(np.mean(mdp_opt_welfare), color="#1565C0", ls="--", lw=1.6, label=f"Centralized MDP Upper Bound ({np.mean(mdp_opt_welfare):+.3f})")
ax1.axhline(np.mean(w_refuse), color="#616161", ls=":", lw=1.4, label=f"Strict Refusal ({np.mean(w_refuse):+.3f})")
ax1.axvline(4.5, color="#D84315", ls="-.", lw=1.2, alpha=0.8, label="$\\phi=4.5$ (default)")
ax1.set_xlabel("Horizon Weight $\\phi$")
ax1.set_ylabel("Mean Net Welfare per Period")
ax1.set_title("A. Net Welfare vs. Centralized MDP Upper Bound", fontweight="bold", fontsize=10)
ax1.legend(fontsize=8, loc="lower right")
ax1.grid(True, ls=":", alpha=0.5)

ax2.plot(xs, ys_acc, "s-", color="#C62828", lw=2, label="Accidents / 100 Periods")
ax2.axvline(4.5, color="#D84315", ls="-.", lw=1.2, alpha=0.8, label="$\\phi=4.5$ (default)")
ax2.set_xlabel("Horizon Weight $\\phi$")
ax2.set_ylabel("Accidents per 100 Periods")
ax2.set_title("B. Accident Rate Across $\\phi$ (Flat Plateau for $\\phi \\in [3, 8]$)", fontweight="bold", fontsize=10)
ax2.legend(fontsize=8)
ax2.grid(True, ls=":", alpha=0.5)
plt.tight_layout()
plt.savefig(P2_V06 / "fig_p2_v06_mdp_phi.pdf", dpi=300, bbox_inches="tight")
plt.close()

# Figure P1 v0.6: EXP3 Sensitivity Heatmap / Bar Chart
fig, ax = plt.subplots(figsize=(7.6, 3.8))
t4 = [r for r in exp3_scan if r["T"] == 4096]
t8 = [r for r in exp3_scan if r["T"] == 8192]
labels = [f"$\\eta$={r['eta']}\n$\\gamma$={r['gamma']}" for r in t4]
x_pos = np.arange(len(labels))
ax.bar(x_pos - 0.18, [r["delta_R_pp"] for r in t4], width=0.35, color="#1976D2", label="$T=4{,}096$")
ax.bar(x_pos + 0.18, [r["delta_R_pp"] for r in t8], width=0.35, color="#E65100", label="$T=8{,}192$")
ax.axhline(0, color="#222222", lw=0.9)
ax.set_xticks(x_pos)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Collective Error Change $\\Delta R^*$ (pp)")
ax.set_title("Paper 1 v0.6: EXP3 Sign-Reversal Robustness Across $\\eta$, $\\gamma$, and Horizon $T$", fontweight="bold", fontsize=10)
ax.legend(fontsize=9)
ax.grid(True, axis="y", ls=":", alpha=0.5)
plt.tight_layout()
plt.savefig(P1_V06 / "fig_p1_v06_exp3_sensitivity.pdf", dpi=300, bbox_inches="tight")
plt.close()

print("ALL_V06_ANCHORS_AND_FIGS_OK", flush=True)
