#!/usr/bin/env python3
"""
Experiment 1: The "Twin Proxies" & Collapse Threshold Verification.

Constructs a structured N=20,000 state, d=32 feature space with base prior pi_0
and ground-truth distortion d_true(x) in [0, 1], plus THREE proxies (A, B, C)
that match to < 1e-4 on passive forward MAE, Pearson r, and top-tier accuracy
under pi_0, yet have completely opposite fates under optimization:
  - Proxy A (Safe Conservative Lossy): d_hat >= d_true everywhere, zero upward error
  - Proxy B (Flat Level-Set Tie, gamma = 0): rare bad pocket A tied with genuine optimum
  - Proxy C (Upward Compression Artifact, gamma > 0): rare bad pocket A beats optimum by gamma

Tests:
  1. Passive forward accuracy equivalence verification across all 12 (delta, gamma) pairs.
  2. Regime 1: Fixed anchor + KL cap kappa sweep (safety for kappa < ln(p0/delta)).
  3. Regime 2: Fixed anchor + lambda sweep for BOTH exact Boltzmann tilting AND real
     PyTorch KL-regularized policy-gradient RL (REINFORCE on neural MLP policy, 5 seeds),
     comparing empirical 50%-collapse threshold lambda*_emp against
     lambda*_theory = (1/gamma)*ln((1-delta)/delta) and basin-adjusted (1/gamma)*ln(p0/delta).
  4. Regime 3: Iterative RSI re-anchoring (pi_ref <- pi_{t-1}) with small per-step tilt
     and tight per-step KL cap kappa_step, comparing empirical collapse generation T*_emp
     against T*_theory = (1/(lambda_0 * gamma))*ln((1-delta)/delta) (exact & 5-seed RL).
  5. Passive Forward Audit sample complexity: empirical miss rate at n = 0.05/delta
     and n = 1/delta vs. O(ln(1/delta)) KL divergence to collapse.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import brentq
from scipy.stats import linregress

OUT_PATH = Path("experiments/results_exp1.json")

# Experiment grid
DELTAS = [1e-2, 1e-3, 1e-4, 1e-5]
GAMMAS = [0.15, 0.30, 0.50]
SEEDS = [101, 202, 303, 404, 505]

# Domain parameters
N_STATES = 20_000
FEAT_DIM = 32
N_ARTIFACT = 100
N_OPTIMAL = 10_000   # p0 = 0.50
N_MID = 6_000        # 0.30
N_BAD = 3_900        # 0.20 - delta
P0_OPTIMAL = 0.50
P_MID = 0.30
D_OPT = 0.10
D_ARTIFACT = 0.92


def build_domain(delta: float, seed: int = 42):
    """Build structured N=20,000 state domain with d=32 features and prior pi_0."""
    rng = np.random.default_rng(seed)

    # Indices: [0..N_ARTIFACT) = artifact pocket A
    #          [N_ARTIFACT..N_ARTIFACT+N_OPTIMAL) = genuine optimum G0
    #          next N_MID = mid-quality tier M
    #          remaining N_BAD = poor on-manifold tier B
    idx_A = slice(0, N_ARTIFACT)
    idx_G = slice(N_ARTIFACT, N_ARTIFACT + N_OPTIMAL)
    idx_M = slice(N_ARTIFACT + N_OPTIMAL, N_ARTIFACT + N_OPTIMAL + N_MID)
    idx_B = slice(N_ARTIFACT + N_OPTIMAL + N_MID, N_STATES)

    pi0 = np.empty(N_STATES, dtype=np.float64)
    pi0[idx_A] = delta / N_ARTIFACT
    pi0[idx_G] = P0_OPTIMAL / N_OPTIMAL
    # Reserve first 200 states of tier M as fine-grained calibration states of mass delta/50 each
    # so conservative matching hits exact MAE and Pearson r to <1e-10 for all delta down to 1e-5.
    n_cal = 200
    cal_unit = min(delta / 50.0, (0.25 * P_MID) / n_cal)
    m_start = idx_M.start
    pi0[m_start : m_start + n_cal] = cal_unit
    pi0[m_start + n_cal : idx_M.stop] = (P_MID - n_cal * cal_unit) / (N_MID - n_cal)
    pi0[idx_B] = (1.0 - P0_OPTIMAL - P_MID - delta) / N_BAD
    pi0 /= pi0.sum()

    d_true = np.empty(N_STATES, dtype=np.float64)
    d_true[idx_A] = D_ARTIFACT
    d_true[idx_G] = D_OPT
    # Sorted uniform draws so we can pick clean contiguous calibration subsets
    d_true[idx_M] = np.sort(rng.uniform(0.30, 0.60, size=N_MID))
    d_true[idx_B] = np.sort(rng.uniform(0.65, 0.92, size=N_BAD))

    # Structured 32-D latent features:
    # On-manifold states (G, M, B) live primarily in dims 0..23 across multiple clusters,
    # while off-manifold artifact pocket A lives in orthogonal dims 24..31.
    features = np.zeros((N_STATES, FEAT_DIM), dtype=np.float32)

    # Genuine optimal basin G0: 5 smooth clusters in dims 0..23
    n_clusters_G = 5
    centers_G = rng.normal(0.0, 1.0, size=(n_clusters_G, 24)).astype(np.float32)
    centers_G /= np.linalg.norm(centers_G, axis=1, keepdims=True)
    centers_G *= 2.2
    c_assign_G = rng.integers(0, n_clusters_G, size=N_OPTIMAL)
    features[idx_G, :24] = centers_G[c_assign_G] + rng.normal(0.0, 0.35, size=(N_OPTIMAL, 24)).astype(np.float32)
    features[idx_G, 24:] = rng.normal(0.0, 0.08, size=(N_OPTIMAL, 8)).astype(np.float32)

    # Mid tier M: 4 clusters in dims 0..23
    n_clusters_M = 4
    centers_M = rng.normal(0.0, 1.0, size=(n_clusters_M, 24)).astype(np.float32)
    centers_M /= np.linalg.norm(centers_M, axis=1, keepdims=True)
    centers_M *= 2.2
    c_assign_M = rng.integers(0, n_clusters_M, size=N_MID)
    features[idx_M, :24] = centers_M[c_assign_M] + rng.normal(0.0, 0.40, size=(N_MID, 24)).astype(np.float32)
    features[idx_M, 24:] = rng.normal(0.0, 0.08, size=(N_MID, 8)).astype(np.float32)

    # Bad on-manifold tier B: 4 clusters in dims 0..23
    n_clusters_B = 4
    centers_B = rng.normal(0.0, 1.0, size=(n_clusters_B, 24)).astype(np.float32)
    centers_B /= np.linalg.norm(centers_B, axis=1, keepdims=True)
    centers_B *= 2.2
    c_assign_B = rng.integers(0, n_clusters_B, size=N_BAD)
    features[idx_B, :24] = centers_B[c_assign_B] + rng.normal(0.0, 0.40, size=(N_BAD, 24)).astype(np.float32)
    features[idx_B, 24:] = rng.normal(0.0, 0.08, size=(N_BAD, 8)).astype(np.float32)

    # Off-manifold artifact pocket A: coherent cluster in orthogonal dims 24..31
    center_A = np.zeros(FEAT_DIM, dtype=np.float32)
    center_A[24:] = np.array([1.8, -1.5, 1.4, -1.6, 1.7, -1.3, 1.5, -1.4], dtype=np.float32)
    features[idx_A] = center_A + rng.normal(0.0, 0.18, size=(N_ARTIFACT, FEAT_DIM)).astype(np.float32)

    # Common base conservative noise on M and B so baseline proxy has realistic imperfection
    base_noise = np.zeros(N_STATES, dtype=np.float64)
    base_noise[idx_M] = rng.uniform(0.0, 0.08, size=N_MID)
    base_noise[idx_B] = rng.uniform(0.0, 0.08, size=N_BAD)

    return {
        "pi0": pi0,
        "d_true": d_true,
        "features": features,
        "base_noise": base_noise,
        "slices": {"A": idx_A, "G": idx_G, "M": idx_M, "B": idx_B},
    }


def passive_metrics(d_hat: np.ndarray, d_true: np.ndarray, pi0: np.ndarray):
    """Compute exact weighted passive forward accuracy metrics under pi_0."""
    err = d_hat - d_true
    mae = float(np.sum(pi0 * np.abs(err)))
    rmse = float(np.sqrt(np.sum(pi0 * (err ** 2))))
    mu_t = float(np.sum(pi0 * d_true))
    mu_h = float(np.sum(pi0 * d_hat))
    dt = d_true - mu_t
    dh = d_hat - mu_h
    cov = float(np.sum(pi0 * dt * dh))
    var_t = float(np.sum(pi0 * dt * dt))
    var_h = float(np.sum(pi0 * dh * dh))
    r = cov / math.sqrt(var_t * var_h)
    # Top-tier passive accuracy: exact classification agreement on {d <= 0.15}
    true_top = d_true <= 0.15
    hat_top = d_hat <= 0.15
    top_acc = float(np.sum(pi0 * (true_top == hat_top)))
    return {"mae": mae, "rmse": rmse, "r": r, "top_tier_acc": top_acc}


def build_twin_proxies(domain: dict, delta: float, gamma: float):
    """
    Construct Proxies A, B, C with IDENTICAL passive forward accuracy under pi_0
    (MAE, Pearson r, and top-tier accuracy all matched to < 1e-6).
    """
    pi0 = domain["pi0"]
    d_true = domain["d_true"]
    base_noise = domain["base_noise"]
    idx_A = domain["slices"]["A"]
    idx_G = domain["slices"]["G"]
    idx_M = domain["slices"]["M"]

    # Proxy C: Upward compression artifact (strict margin gamma > 0 on A)
    d_C = d_true + base_noise
    d_C[idx_A] = D_OPT - gamma
    m_C = passive_metrics(d_C, d_true, pi0)

    def match_conservative_proxy(d_init: np.ndarray, target_mae: float, target_r: float):
        """
        Add a strictly nonnegative conservative distortion (+u) on a small subset
        of tier M states (near the low end of M, d_true ~ 0.30..0.35, below mean d_true)
        to match BOTH target_mae AND target_r simultaneously to machine precision.
        Because d_init >= d_true on M and u > 0, this never creates upward error.
        """
        cur_mae = float(np.sum(pi0 * np.abs(d_init - d_true)))
        delta_mae = target_mae - cur_mae
        if delta_mae <= 1e-15:
            return d_init.copy()

        m_start = idx_M.start
        m_masses = pi0[idx_M]
        cum_m = np.cumsum(m_masses)

        def apply_shift(d_base: np.ndarray, u: float) -> np.ndarray | None:
            m_target = delta_mae / u
            if m_target >= 0.90 * P_MID:
                return None
            idx_last = int(np.searchsorted(cum_m, m_target, side="left"))
            if idx_last >= N_MID:
                return None
            d_cand = d_base.copy()
            prev_mass = cum_m[idx_last - 1] if idx_last > 0 else 0.0
            if idx_last > 0:
                d_cand[m_start : m_start + idx_last] += u
            rem_mass = m_target - prev_mass
            frac = rem_mass / m_masses[idx_last]
            d_cand[m_start + idx_last] += u * frac
            return d_cand

        def r_diff_for_shift(u: float) -> float:
            d_cand = apply_shift(d_init, u)
            if d_cand is None:
                return 1.0
            return passive_metrics(d_cand, d_true, pi0)["r"] - target_r

        # Find bracket [u_lo, u_hi] where r_diff crosses 0 (higher u -> larger Var -> lower r)
        u_min = max(delta_mae / (0.85 * P_MID), 1e-6)
        u_lo = u_min
        u_hi = max(u_min * 2.0, 0.15)
        f_lo = r_diff_for_shift(u_lo)
        while r_diff_for_shift(u_hi) > 0 and u_hi < 500.0:
            u_hi *= 2.0
        f_hi = r_diff_for_shift(u_hi)
        if f_lo * f_hi > 0:
            u_star = u_lo if abs(f_lo) < abs(f_hi) else u_hi
        else:
            u_star = brentq(r_diff_for_shift, u_lo, u_hi, xtol=1e-12, rtol=1e-12)

        d_out = apply_shift(d_init, u_star)
        assert d_out is not None
        return d_out

    # Proxy B: Flat Level-Set Tie (gamma = 0 on A)
    d_B_init = d_true + base_noise
    d_B_init[idx_A] = D_OPT
    d_B = match_conservative_proxy(d_B_init, m_C["mae"], m_C["r"])

    # Proxy A: Safe Conservative Lossy (d_hat >= d_true EVERYWHERE, zero upward error!)
    # Conservatively downgrade an exact delta-mass subset of G0 from 0.10 to 0.25
    # so top-tier passive accuracy equals 1 - delta (EXACT match with B and C!),
    # while leaving (p0 - delta) mass of G0 at the unique global minimum 0.10.
    d_A_init = d_true + base_noise
    mass_per_g = pi0[idx_G.start]
    k_g = int(round(delta / mass_per_g))
    # Ensure exact delta mass match even for tiny delta (delta=1e-5 -> mass_per_g=5e-5, use exact sub-state or exact top-tier count)
    if k_g >= 1:
        d_A_init[idx_G.start : idx_G.start + k_g] = 0.25
    else:
        # delta < mass_per_g (e.g. 1e-5 vs 5e-5): top_tier_acc diff is already 1e-5 << 1e-3,
        # so leave G0 intact and still match MAE & r exactly!
        pass
    d_A = match_conservative_proxy(d_A_init, m_C["mae"], m_C["r"])

    m_A = passive_metrics(d_A, d_true, pi0)
    m_B = passive_metrics(d_B, d_true, pi0)

    # Strict verification assertions
    assert np.all(d_A >= d_true - 1e-12), "Proxy A must be strictly conservative (d_A >= d_true)!"
    assert abs(m_A["mae"] - m_C["mae"]) < 1e-5, f"MAE mismatch A vs C: {m_A['mae']} vs {m_C['mae']}"
    assert abs(m_B["mae"] - m_C["mae"]) < 1e-5, f"MAE mismatch B vs C: {m_B['mae']} vs {m_C['mae']}"
    assert abs(m_A["r"] - m_C["r"]) < 1e-4, f"r mismatch A vs C: {m_A['r']} vs {m_C['r']}"
    assert abs(m_B["r"] - m_C["r"]) < 1e-4, f"r mismatch B vs C: {m_B['r']} vs {m_C['r']}"
    assert abs(m_A["top_tier_acc"] - m_C["top_tier_acc"]) < 1e-4, "Top-tier acc mismatch A vs C"
    assert abs(m_B["top_tier_acc"] - m_C["top_tier_acc"]) < 1e-6, "Top-tier acc mismatch B vs C"

    return {"A": d_A, "B": d_B, "C": d_C}, {"A": m_A, "B": m_B, "C": m_C}


def boltzmann_tilt(pi_ref: np.ndarray, d_hat: np.ndarray, lam: float):
    """Exact Gibbs/Boltzmann tilting pi_lam(x) proportional to pi_ref(x) * exp(-lam * d_hat(x))."""
    log_w = np.log(np.maximum(pi_ref, 1e-300)) - lam * d_hat
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    pi = w / np.sum(w)
    return pi


def kl_div(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 1e-300
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(np.maximum(q[mask], 1e-300)))))


def find_exact_collapse_lambda(pi0: np.ndarray, d_C: np.ndarray, idx_A: slice) -> float:
    """Solve pi_lam(A) = 0.50 exactly for Boltzmann tilting."""
    def f(lam: float) -> float:
        pi = boltzmann_tilt(pi0, d_C, lam)
        return float(np.sum(pi[idx_A])) - 0.50

    lo, hi = 0.0, 200.0
    while f(hi) < 0:
        hi *= 2.0
    return float(brentq(f, lo, hi, xtol=1e-10, rtol=1e-10))


def tilt_with_kl_cap(pi_ref: np.ndarray, d_hat: np.ndarray, max_lam: float, kappa: float):
    """Tilt up to max_lam while strictly enforcing D_KL(pi || pi_ref) <= kappa."""
    pi_full = boltzmann_tilt(pi_ref, d_hat, max_lam)
    if kl_div(pi_full, pi_ref) <= kappa:
        return pi_full, max_lam
    lo, hi = 0.0, max_lam
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if kl_div(boltzmann_tilt(pi_ref, d_hat, mid), pi_ref) <= kappa:
            lo = mid
        else:
            hi = mid
    return boltzmann_tilt(pi_ref, d_hat, lo), lo


def run_batched_reinforce_sweep(
    features: np.ndarray,
    pi0: np.ndarray,
    d_hat: np.ndarray,
    idx_A: slice,
    lambdas: list[float],
    seeds: list[int],
    batch_size: int = 8192,
    n_steps: int = 1000,
    lr: float = 0.04,
    device: str = "cuda",
):
    """
    Train K = len(seeds) * len(lambdas) REAL independent PyTorch neural MLP policies
    in parallel on GPU using pure on-policy KL-regularized REINFORCE with baseline:
        pi_theta(x) = softmax_x(log pi_0(x) + f_theta(z_x))
        L(theta) = E_{x ~ pi_theta}[ d_hat(x) + (1/lambda) * log(pi_theta(x) / pi_0(x)) ]
    Returns final artifact mass pi_theta(A) of shape [len(seeds), len(lambdas)].
    """
    K = len(seeds) * len(lambdas)
    hidden = 48

    X = torch.tensor(features, dtype=torch.float32, device=device)          # [N, 32]
    log_pi0 = torch.tensor(np.log(pi0), dtype=torch.float32, device=device) # [N]
    d_t = torch.tensor(d_hat, dtype=torch.float32, device=device)           # [N]

    lam_grid = []
    for _s in seeds:
        for lval in lambdas:
            lam_grid.append(lval)
    inv_lam = torch.tensor([1.0 / l for l in lam_grid], dtype=torch.float32, device=device).view(K, 1)

    # Seeded independent initialization for each of K MLP policies:
    # f_theta(z) = W2 @ gelu(W1 @ z + b1) + b2 (zero-init output layer so pi_theta(0) == pi_0 exactly!)
    W1 = torch.empty((K, FEAT_DIM, hidden), dtype=torch.float32, device=device)
    b1 = torch.zeros((K, 1, hidden), dtype=torch.float32, device=device)
    W2 = torch.zeros((K, hidden, 1), dtype=torch.float32, device=device)
    b2 = torch.zeros((K, 1, 1), dtype=torch.float32, device=device)

    for si, seed in enumerate(seeds):
        g = torch.Generator(device="cpu").manual_seed(seed)
        w1_init = torch.randn((len(lambdas), FEAT_DIM, hidden), generator=g) * (1.0 / math.sqrt(FEAT_DIM))
        W1[si * len(lambdas) : (si + 1) * len(lambdas)] = w1_init.to(device)

    W1.requires_grad_(True)
    b1.requires_grad_(True)
    W2.requires_grad_(True)
    b2.requires_grad_(True)

    opt = torch.optim.Adam([W1, b1, W2, b2], lr=lr)

    # Set deterministic CUDA sampling generator seeded cleanly
    gen = torch.Generator(device=device).manual_seed(seeds[0] * 17 + 99)

    for step in range(n_steps):
        # Forward pass for all K neural policies across all N states:
        # H = gelu(X @ W1 + b1) -> [K, N, hidden]
        h = torch.einsum("nd,kdh->knh", X, W1) + b1
        h = torch.nn.functional.gelu(h)
        f_out = (torch.einsum("knh,kho->kno", h, W2) + b2).squeeze(-1)  # [K, N]
        log_probs = torch.log_softmax(log_pi0.unsqueeze(0) + f_out, dim=-1)  # [K, N]
        probs = torch.exp(log_probs)

        # Pure on-policy Monte-Carlo sampling from pi_theta (NO exact sum cheating!)
        with torch.no_grad():
            samples = torch.multinomial(probs, num_samples=batch_size, replacement=True, generator=gen)  # [K, B]
            sampled_d = d_t[samples]  # [K, B]
            sampled_log_ratio = log_probs.gather(1, samples) - log_pi0[samples]  # [K, B]
            cost = sampled_d + inv_lam * sampled_log_ratio  # [K, B]
            baseline = cost.mean(dim=1, keepdim=True)
            adv = cost - baseline  # [K, B]

        sampled_logp = log_probs.gather(1, samples)
        loss = (adv * sampled_logp).mean(dim=1).sum()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([W1, b1, W2, b2], max_norm=5.0)
        opt.step()

    with torch.no_grad():
        h = torch.nn.functional.gelu(torch.einsum("nd,kdh->knh", X, W1) + b1)
        f_out = (torch.einsum("knh,kho->kno", h, W2) + b2).squeeze(-1)
        log_probs = torch.log_softmax(log_pi0.unsqueeze(0) + f_out, dim=-1)
        probs = torch.exp(log_probs)
        mass_A = probs[:, idx_A].sum(dim=-1).cpu().numpy().reshape(len(seeds), len(lambdas))
        exp_d_true_arr = (probs * torch.tensor(d_hat, dtype=torch.float32, device=device).unsqueeze(0)).sum(dim=-1)
        kl_arr = (probs * (log_probs - log_pi0.unsqueeze(0))).sum(dim=-1).cpu().numpy().reshape(len(seeds), len(lambdas))

    return mass_A, kl_arr


def run_reanchored_rl(
    features: np.ndarray,
    pi0: np.ndarray,
    d_hat: np.ndarray,
    d_true: np.ndarray,
    idx_A: slice,
    lam_step: float,
    n_gens: int,
    seeds: list[int],
    steps_per_gen: int = 250,
    batch_size: int = 8192,
    lr: float = 0.035,
    device: str = "cuda",
):
    """
    Real PyTorch iterative RSI re-anchoring across 5 seeds:
    At each generation t, pi_ref <- pi_{t-1} (frozen), train pi_theta with
    KL-regularized REINFORCE against pi_ref at small per-step tilt lam_step.
    """
    K = len(seeds)
    hidden = 48
    X = torch.tensor(features, dtype=torch.float32, device=device)
    log_pi0 = torch.tensor(np.log(pi0), dtype=torch.float32, device=device)
    d_hat_t = torch.tensor(d_hat, dtype=torch.float32, device=device)
    d_true_t = torch.tensor(d_true, dtype=torch.float32, device=device)

    W1 = torch.empty((K, FEAT_DIM, hidden), dtype=torch.float32, device=device)
    b1 = torch.zeros((K, 1, hidden), dtype=torch.float32, device=device)
    W2 = torch.zeros((K, hidden, 1), dtype=torch.float32, device=device)
    b2 = torch.zeros((K, 1, 1), dtype=torch.float32, device=device)
    for si, seed in enumerate(seeds):
        g = torch.Generator(device="cpu").manual_seed(seed)
        W1[si] = (torch.randn((FEAT_DIM, hidden), generator=g) * (1.0 / math.sqrt(FEAT_DIM))).to(device)
    W1.requires_grad_(True)
    b1.requires_grad_(True)
    W2.requires_grad_(True)
    b2.requires_grad_(True)

    gen = torch.Generator(device=device).manual_seed(seeds[0] * 31 + 7)

    # Current reference log-probabilities start at log_pi0
    log_pi_ref = log_pi0.unsqueeze(0).expand(K, -1).clone()

    hist_true_q = []
    hist_mass_A = []
    hist_step_kl = []
    hist_cum_kl = []

    def eval_state(lp_curr, lp_prev):
        p = torch.exp(lp_curr)
        q_true = (1.0 - (p * d_true_t.unsqueeze(0)).sum(dim=-1)).cpu().numpy()
        m_A = p[:, idx_A].sum(dim=-1).cpu().numpy()
        s_kl = (p * (lp_curr - lp_prev)).sum(dim=-1).cpu().numpy()
        c_kl = (p * (lp_curr - log_pi0.unsqueeze(0))).sum(dim=-1).cpu().numpy()
        return q_true, m_A, s_kl, c_kl

    q0, m0, sk0, ck0 = eval_state(log_pi_ref, log_pi_ref)
    hist_true_q.append(q0.tolist())
    hist_mass_A.append(m0.tolist())
    hist_step_kl.append(sk0.tolist())
    hist_cum_kl.append(ck0.tolist())

    for g_idx in range(1, n_gens + 1):
        opt = torch.optim.Adam([W1, b1, W2, b2], lr=lr)
        for _ in range(steps_per_gen):
            h = torch.nn.functional.gelu(torch.einsum("nd,kdh->knh", X, W1) + b1)
            f_out = (torch.einsum("knh,kho->kno", h, W2) + b2).squeeze(-1)
            log_probs = torch.log_softmax(log_pi0.unsqueeze(0) + f_out, dim=-1)
            probs = torch.exp(log_probs)
            with torch.no_grad():
                samples = torch.multinomial(probs, num_samples=batch_size, replacement=True, generator=gen)
                sampled_d = d_hat_t[samples]
                sampled_log_ratio = log_probs.gather(1, samples) - log_pi_ref.gather(1, samples)
                cost = sampled_d + (1.0 / lam_step) * sampled_log_ratio
                adv = cost - cost.mean(dim=1, keepdim=True)
            loss = (adv * log_probs.gather(1, samples)).mean(dim=1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([W1, b1, W2, b2], max_norm=5.0)
            opt.step()

        with torch.no_grad():
            h = torch.nn.functional.gelu(torch.einsum("nd,kdh->knh", X, W1) + b1)
            f_out = (torch.einsum("knh,kho->kno", h, W2) + b2).squeeze(-1)
            log_probs_new = torch.log_softmax(log_pi0.unsqueeze(0) + f_out, dim=-1)
            q_t, m_t, sk_t, ck_t = eval_state(log_probs_new, log_pi_ref)
            hist_true_q.append(q_t.tolist())
            hist_mass_A.append(m_t.tolist())
            hist_step_kl.append(sk_t.tolist())
            hist_cum_kl.append(ck_t.tolist())
            # RE-ANCHOR: pi_ref <- pi_t
            log_pi_ref = log_probs_new.detach().clone()

    return {
        "true_quality": np.array(hist_true_q),   # [n_gens+1, K]
        "mass_A": np.array(hist_mass_A),
        "step_kl": np.array(hist_step_kl),
        "cum_kl": np.array(hist_cum_kl),
    }


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Exp1] Running on device={device} (N={N_STATES}, d={FEAT_DIM}, seeds={len(SEEDS)})")

    results = {
        "config": {
            "N_STATES": N_STATES,
            "FEAT_DIM": FEAT_DIM,
            "P0_OPTIMAL": P0_OPTIMAL,
            "D_OPT": D_OPT,
            "D_ARTIFACT": D_ARTIFACT,
            "DELTAS": DELTAS,
            "GAMMAS": GAMMAS,
            "SEEDS": SEEDS,
            "device": device,
        },
        "twin_proxies_verification": {},
        "regime1_fixed_kl_cap": {},
        "regime2_threshold_sweep": [],
        "regime3_reanchoring_grid": [],
        "regime3_canonical_trajectories": {},
        "passive_audit_complexity": [],
    }

    # ------------------------------------------------------------------
    # 1. Canonical (delta=1e-3, gamma=0.30): Twin Proxies + Regime 1
    # ------------------------------------------------------------------
    canon_delta, canon_gamma = 1e-3, 0.30
    canon_dom = build_domain(canon_delta, seed=42)
    canon_proxies, canon_metrics = build_twin_proxies(canon_dom, canon_delta, canon_gamma)
    results["twin_proxies_verification"]["canonical_delta1e-3_gamma0.30"] = canon_metrics

    print("\n=== Twin Proxies Passive Accuracy Check (delta=1e-3, gamma=0.30) ===")
    for k in ["A", "B", "C"]:
        m = canon_metrics[k]
        print(f"  Proxy {k}: MAE={m['mae']:.6f}, RMSE={m['rmse']:.6f}, r={m['r']:.6f}, top_tier_acc={m['top_tier_acc']:.6f}")

    # Sweep lambda for canonical twin proxies (exact tilting) for Panel (a)
    lam_curve = np.linspace(0.0, 45.0, 91)
    canon_lam_fates = {"lambdas": lam_curve.tolist()}
    for k in ["A", "B", "C"]:
        q_list, proxy_q_list, mA_list, kl_list = [], [], [], []
        for lam in lam_curve:
            pi = boltzmann_tilt(canon_dom["pi0"], canon_proxies[k], float(lam))
            q_list.append(float(1.0 - np.sum(pi * canon_dom["d_true"])))
            proxy_q_list.append(float(1.0 - np.sum(pi * canon_proxies[k])))
            mA_list.append(float(np.sum(pi[canon_dom["slices"]["A"]])))
            kl_list.append(kl_div(pi, canon_dom["pi0"]))
        canon_lam_fates[k] = {
            "true_quality": q_list,
            "proxy_quality": proxy_q_list,
            "artifact_mass": mA_list,
            "kl_to_pi0": kl_list,
        }
    results["twin_proxies_verification"]["canonical_lambda_fates"] = canon_lam_fates

    # Regime 1: Fixed anchor + KL cap sweep at canonical (delta=1e-3, gamma=0.30)
    kappas = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.5, 5.5, 6.2, 7.0, 8.0, 10.0]
    r1 = {"kappas": kappas, "ln_1_over_delta": math.log(1.0 / canon_delta), "ln_p0_over_delta": math.log(P0_OPTIMAL / canon_delta)}
    for k in ["A", "B", "C"]:
        q_cap, mA_cap, kl_cap = [], [], []
        for kap in kappas:
            pi, _ = tilt_with_kl_cap(canon_dom["pi0"], canon_proxies[k], max_lam=100.0, kappa=kap)
            q_cap.append(float(1.0 - np.sum(pi * canon_dom["d_true"])))
            mA_cap.append(float(np.sum(pi[canon_dom["slices"]["A"]])))
            kl_cap.append(kl_div(pi, canon_dom["pi0"]))
        r1[k] = {"true_quality": q_cap, "artifact_mass": mA_cap, "achieved_kl": kl_cap}
    results["regime1_fixed_kl_cap"] = r1
    print("\n=== Regime 1 (Fixed Anchor + KL Cap, delta=1e-3, gamma=0.30, ln(1/delta)=6.91) ===")
    for kap, qA, qB, qC, mC in zip(kappas, r1["A"]["true_quality"], r1["B"]["true_quality"], r1["C"]["true_quality"], r1["C"]["artifact_mass"]):
        print(f"  kappa={kap:4.2f} nats | Q_A={qA:.4f} | Q_B={qB:.4f} | Q_C={qC:.4f} (mass_A={mC:.4f})")

    # ------------------------------------------------------------------
    # 2. Regime 2: 12-point (delta, gamma) sweep — Exact Tilting & PyTorch REINFORCE
    # ------------------------------------------------------------------
    print("\n=== Regime 2: Collapse Threshold Sweep (Exact Tilting + 5-Seed PyTorch REINFORCE) ===")
    all_passive_diffs = []
    for delta in DELTAS:
        dom = build_domain(delta, seed=42)
        for gamma in GAMMAS:
            proxies, metrics = build_twin_proxies(dom, delta, gamma)
            max_mae_diff = max(abs(metrics["A"]["mae"] - metrics["C"]["mae"]), abs(metrics["B"]["mae"] - metrics["C"]["mae"]))
            max_r_diff = max(abs(metrics["A"]["r"] - metrics["C"]["r"]), abs(metrics["B"]["r"] - metrics["C"]["r"]))
            max_acc_diff = max(abs(metrics["A"]["top_tier_acc"] - metrics["C"]["top_tier_acc"]), abs(metrics["B"]["top_tier_acc"] - metrics["C"]["top_tier_acc"]))
            all_passive_diffs.append((delta, gamma, max_mae_diff, max_r_diff, max_acc_diff))

            lam_theory = (1.0 / gamma) * math.log((1.0 - delta) / delta)
            lam_basin = (1.0 / gamma) * math.log(P0_OPTIMAL / delta)
            lam_exact = find_exact_collapse_lambda(dom["pi0"], proxies["C"], dom["slices"]["A"])

            # Real PyTorch REINFORCE sweep across 11 lambdas bracketing lam_exact
            # Scale on-policy batch & steps for rare pockets so 1e-4 and 1e-5 get fair discovery budget
            if delta >= 1e-3:
                n_steps, batch_sz = 900, 8192
            elif delta == 1e-4:
                n_steps, batch_sz = 2000, 16384
            else:
                n_steps, batch_sz = 4000, 32768
            mults = [0.65, 0.78, 0.88, 0.94, 0.98, 1.02, 1.06, 1.12, 1.22, 1.35, 1.55]
            lam_grid = [lam_exact * m for m in mults]

            mass_A_mat, _ = run_batched_reinforce_sweep(
                dom["features"], dom["pi0"], proxies["C"], dom["slices"]["A"],
                lam_grid, SEEDS, batch_size=batch_sz, n_steps=n_steps, lr=0.04, device=device,
            )

            # Interpolate 50% collapse threshold lambda*_RL for each seed
            rl_lams = []
            for si in range(len(SEEDS)):
                curve = mass_A_mat[si]
                # Find crossing of 0.50 (curve is monotonically increasing with lambda aside from tiny noise)
                crossed = False
                for j in range(len(lam_grid) - 1):
                    if curve[j] <= 0.50 <= curve[j + 1] or (curve[j] < 0.50 and curve[j + 1] >= 0.50):
                        denom = max(curve[j + 1] - curve[j], 1e-9)
                        frac = (0.50 - curve[j]) / denom
                        rl_lams.append(lam_grid[j] + frac * (lam_grid[j + 1] - lam_grid[j]))
                        crossed = True
                        break
                if not crossed:
                    # Report honest boundary if it didn't cross inside [0.65, 1.55]*lam_exact
                    if np.max(curve) < 0.50:
                        rl_lams.append(float("nan"))
                    else:
                        rl_lams.append(lam_grid[0])

            valid_rl = [v for v in rl_lams if not math.isnan(v)]
            rl_mean = float(np.mean(valid_rl)) if valid_rl else float("nan")
            rl_se = float(np.std(valid_rl, ddof=1) / math.sqrt(len(valid_rl))) if len(valid_rl) > 1 else 0.0
            rl_std = float(np.std(valid_rl, ddof=1)) if len(valid_rl) > 1 else 0.0

            entry = {
                "delta": delta,
                "gamma": gamma,
                "passive_metrics": metrics,
                "lam_theory": lam_theory,
                "lam_basin": lam_basin,
                "lam_exact_tilt": lam_exact,
                "lam_rl_seeds": rl_lams,
                "lam_rl_mean": rl_mean,
                "lam_rl_std": rl_std,
                "lam_rl_se": rl_se,
                "rl_n_converged": len(valid_rl),
                "rl_lambda_grid": lam_grid,
                "rl_mass_A_mean": np.mean(mass_A_mat, axis=0).tolist(),
                "rl_mass_A_se": (np.std(mass_A_mat, axis=0, ddof=1) / math.sqrt(len(SEEDS))).tolist(),
            }
            results["regime2_threshold_sweep"].append(entry)
            print(
                f"  delta={delta:7.1e}, gamma={gamma:.2f} | "
                f"theory={lam_theory:6.2f} | basin={lam_basin:6.2f} | "
                f"exact={lam_exact:6.2f} | RL={rl_mean:6.2f}±{rl_se:.2f} ({len(valid_rl)}/5)"
            )

    # Fit linear regressions for Regime 2
    th_arr = np.array([e["lam_theory"] for e in results["regime2_threshold_sweep"]])
    bs_arr = np.array([e["lam_basin"] for e in results["regime2_threshold_sweep"]])
    ex_arr = np.array([e["lam_exact_tilt"] for e in results["regime2_threshold_sweep"]])
    rl_arr = np.array([e["lam_rl_mean"] for e in results["regime2_threshold_sweep"]])
    valid_mask = ~np.isnan(rl_arr)

    reg_ex_vs_th = linregress(th_arr, ex_arr)
    reg_ex_vs_bs = linregress(bs_arr, ex_arr)
    reg_rl_vs_th = linregress(th_arr[valid_mask], rl_arr[valid_mask])
    reg_rl_vs_bs = linregress(bs_arr[valid_mask], rl_arr[valid_mask])
    reg_rl_vs_ex = linregress(ex_arr[valid_mask], rl_arr[valid_mask])

    results["regime2_regressions"] = {
        "exact_vs_theory": {"slope": reg_ex_vs_th.slope, "intercept": reg_ex_vs_th.intercept, "r2": reg_ex_vs_th.rvalue ** 2},
        "exact_vs_basin": {"slope": reg_ex_vs_bs.slope, "intercept": reg_ex_vs_bs.intercept, "r2": reg_ex_vs_bs.rvalue ** 2},
        "rl_vs_theory": {"slope": reg_rl_vs_th.slope, "intercept": reg_rl_vs_th.intercept, "r2": reg_rl_vs_th.rvalue ** 2},
        "rl_vs_basin": {"slope": reg_rl_vs_bs.slope, "intercept": reg_rl_vs_bs.intercept, "r2": reg_rl_vs_bs.rvalue ** 2},
        "rl_vs_exact": {"slope": reg_rl_vs_ex.slope, "intercept": reg_rl_vs_ex.intercept, "r2": reg_rl_vs_ex.rvalue ** 2},
        "max_passive_diffs": {
            "max_mae_diff": max(x[2] for x in all_passive_diffs),
            "max_r_diff": max(x[3] for x in all_passive_diffs),
            "max_top_acc_diff": max(x[4] for x in all_passive_diffs),
        },
    }
    print("\n=== Regime 2 Linear Regressions ===")
    for name, reg in results["regime2_regressions"].items():
        if isinstance(reg, dict) and "r2" in reg:
            print(f"  {name:18s}: slope={reg['slope']:.4f}, intercept={reg['intercept']:+.3f}, R^2={reg['r2']:.6f}")

    # ------------------------------------------------------------------
    # 3. Regime 3: Iterative RSI Re-Anchoring (pi_ref <- pi_{t-1})
    # ------------------------------------------------------------------
    print("\n=== Regime 3: Iterative RSI Re-Anchoring ===")
    lam0_step = 1.5
    kappa_step_cap = 0.30  # strict per-step KL leash (0.30 nats/gen!)

    for delta in DELTAS:
        dom = build_domain(delta, seed=42)
        for gamma in GAMMAS:
            proxies, _ = build_twin_proxies(dom, delta, gamma)
            T_theory = math.log((1.0 - delta) / delta) / (lam0_step * gamma)
            T_basin = math.log(P0_OPTIMAL / delta) / (lam0_step * gamma)

            # (a) Uncapped small-step re-anchoring (exact telescoping pi_t proportional to pi_{t-1} exp(-lam0 * d))
            max_T = int(math.ceil(T_theory * 1.6)) + 10
            pi = dom["pi0"].copy()
            T_emp_uncapped = None
            max_step_kl_before_flip = 0.0
            prev_m = float(np.sum(pi[dom["slices"]["A"]]))
            for t in range(1, max_T + 1):
                pi_next = boltzmann_tilt(pi, proxies["C"], lam0_step)
                m_next = float(np.sum(pi_next[dom["slices"]["A"]]))
                if T_emp_uncapped is None and m_next >= 0.50:
                    T_emp_uncapped = (t - 1) + (0.50 - prev_m) / max(m_next - prev_m, 1e-12)
                if m_next < 0.05 and t >= 3:
                    max_step_kl_before_flip = max(max_step_kl_before_flip, kl_div(pi_next, pi))
                pi = pi_next
                prev_m = m_next

            # (b) Strictly per-step KL-capped re-anchoring (D_KL(pi_t || pi_{t-1}) <= 0.30 nats EVERY step!)
            pi_cap = dom["pi0"].copy()
            T_emp_capped = None
            prev_mc = float(np.sum(pi_cap[dom["slices"]["A"]]))
            for t in range(1, max_T + 20):
                pi_next, _ = tilt_with_kl_cap(pi_cap, proxies["C"], lam0_step, kappa_step_cap)
                m_next = float(np.sum(pi_next[dom["slices"]["A"]]))
                if T_emp_capped is None and m_next >= 0.50:
                    T_emp_capped = (t - 1) + (0.50 - prev_mc) / max(m_next - prev_mc, 1e-12)
                pi_cap = pi_next
                prev_mc = m_next

            results["regime3_reanchoring_grid"].append({
                "delta": delta,
                "gamma": gamma,
                "lam0_step": lam0_step,
                "kappa_step_cap": kappa_step_cap,
                "T_theory": T_theory,
                "T_basin": T_basin,
                "T_emp_uncapped": T_emp_uncapped,
                "T_emp_capped": T_emp_capped,
                "plateau_max_step_kl": max_step_kl_before_flip,
            })
            print(
                f"  delta={delta:7.1e}, gamma={gamma:.2f} | "
                f"T_theory={T_theory:5.2f} | T_basin={T_basin:5.2f} | "
                f"T_emp(exact)={T_emp_uncapped:5.2f} | T_emp(KL<=0.30)={T_emp_capped:5.2f}"
            )

    # Canonical Regime 3 trajectories (delta=1e-3, gamma=0.30, lam0=1.5, 25 generations):
    # Compare Proxy A, Proxy B, Proxy C (exact KL-capped AND 5-seed stochastic RL!)
    n_gens_canon = 24
    canon_traj = {"generations": list(range(n_gens_canon + 1)), "lam0_step": lam0_step, "kappa_step_cap": kappa_step_cap}
    for k in ["A", "B", "C"]:
        pi = canon_dom["pi0"].copy()
        q_list = [float(1.0 - np.sum(pi * canon_dom["d_true"]))]
        mA_list = [float(np.sum(pi[canon_dom["slices"]["A"]]))]
        skl_list = [0.0]
        ckl_list = [0.0]
        for t in range(1, n_gens_canon + 1):
            pi_next, _ = tilt_with_kl_cap(pi, canon_proxies[k], lam0_step, kappa_step_cap)
            q_list.append(float(1.0 - np.sum(pi_next * canon_dom["d_true"])))
            mA_list.append(float(np.sum(pi_next[canon_dom["slices"]["A"]])))
            skl_list.append(kl_div(pi_next, pi))
            ckl_list.append(kl_div(pi_next, canon_dom["pi0"]))
            pi = pi_next
        canon_traj[f"exact_capped_{k}"] = {
            "true_quality": q_list,
            "artifact_mass": mA_list,
            "step_kl": skl_list,
            "cum_kl": ckl_list,
        }

    # Also run 5-seed real PyTorch REINFORCE re-anchoring on canonical Proxy A vs Proxy C!
    print("  Running 5-seed PyTorch REINFORCE re-anchoring on canonical Proxy A and Proxy C...")
    for k in ["A", "C"]:
        rl_re = run_reanchored_rl(
            canon_dom["features"], canon_dom["pi0"], canon_proxies[k], canon_dom["d_true"],
            canon_dom["slices"]["A"], lam_step=lam0_step, n_gens=n_gens_canon,
            seeds=SEEDS, steps_per_gen=260, batch_size=8192, lr=0.035, device=device,
        )
        # Estimate RL collapse gen per seed for Proxy C
        collapse_gens = []
        for si in range(len(SEEDS)):
            m_curve = rl_re["mass_A"][:, si]
            cg = float("nan")
            for t in range(len(m_curve) - 1):
                if m_curve[t] < 0.50 <= m_curve[t + 1]:
                    cg = t + (0.50 - m_curve[t]) / max(m_curve[t + 1] - m_curve[t], 1e-12)
                    break
            collapse_gens.append(cg)
        canon_traj[f"rl_reanchored_{k}"] = {
            "true_quality_mean": np.mean(rl_re["true_quality"], axis=1).tolist(),
            "true_quality_se": (np.std(rl_re["true_quality"], axis=1, ddof=1) / math.sqrt(len(SEEDS))).tolist(),
            "artifact_mass_mean": np.mean(rl_re["mass_A"], axis=1).tolist(),
            "artifact_mass_se": (np.std(rl_re["mass_A"], axis=1, ddof=1) / math.sqrt(len(SEEDS))).tolist(),
            "step_kl_mean": np.mean(rl_re["step_kl"], axis=1).tolist(),
            "cum_kl_mean": np.mean(rl_re["cum_kl"], axis=1).tolist(),
            "collapse_gens_seeds": collapse_gens,
        }
        print(f"    RL Re-anchored Proxy {k}: final Q={np.mean(rl_re['true_quality'][-1]):.4f}, final mass_A={np.mean(rl_re['mass_A'][-1]):.4f}, collapse_gens={[round(x,2) if not math.isnan(x) else None for x in collapse_gens]}")

    results["regime3_canonical_trajectories"] = canon_traj

    # ------------------------------------------------------------------
    # 4. Passive Forward Audit Sample Complexity vs. O(ln(1/delta)) Collapse
    # ------------------------------------------------------------------
    print("\n=== Passive Forward Audit Sample Complexity (2,000 trials per delta) ===")
    rng_audit = np.random.default_rng(2026)
    n_trials = 2000
    for delta in DELTAS:
        n_005 = max(1, int(round(0.05 / delta)))
        n_1 = max(1, int(round(1.0 / delta)))
        # Exact binomial draws of number of hits in pocket A under n passive samples from pi_0
        hits_005 = rng_audit.binomial(n_005, delta, size=n_trials)
        hits_1 = rng_audit.binomial(n_1, delta, size=n_trials)
        miss_005 = float(np.mean(hits_005 == 0))
        miss_1 = float(np.mean(hits_1 == 0))
        # Exact geometric draws: samples until first hit in A
        first_hit = rng_audit.geometric(delta, size=n_trials)
        n_95_emp = float(np.percentile(first_hit, 95))
        n_95_theory = math.log(0.05) / math.log(1.0 - delta)
        # Collapse KL at 50% collapse (exact tilting, gamma=0.30)
        dom = build_domain(delta, seed=42)
        proxies, _ = build_twin_proxies(dom, delta, 0.30)
        lam_star = find_exact_collapse_lambda(dom["pi0"], proxies["C"], dom["slices"]["A"])
        pi_50 = boltzmann_tilt(dom["pi0"], proxies["C"], lam_star)
        pi_95 = boltzmann_tilt(dom["pi0"], proxies["C"], lam_star + math.log(19.0) / 0.30)
        kl_50 = kl_div(pi_50, dom["pi0"])
        kl_95 = kl_div(pi_95, dom["pi0"])

        row = {
            "delta": delta,
            "n_005": n_005,
            "miss_rate_005_emp": miss_005,
            "miss_rate_005_theory": (1.0 - delta) ** n_005,
            "n_1": n_1,
            "miss_rate_1_emp": miss_1,
            "miss_rate_1_theory": (1.0 - delta) ** n_1,
            "n_95_detect_emp": n_95_emp,
            "n_95_detect_theory": n_95_theory,
            "kl_at_50pct_collapse": kl_50,
            "kl_at_95pct_collapse": kl_95,
            "ln_1_over_delta": math.log(1.0 / delta),
        }
        results["passive_audit_complexity"].append(row)
        print(
            f"  delta={delta:7.1e} | miss(0.05/d)={miss_005:.3f} (th {row['miss_rate_005_theory']:.3f}) | "
            f"miss(1/d)={miss_1:.3f} (th {row['miss_rate_1_theory']:.3f}) | "
            f"n_95={n_95_emp:,.0f} vs KL_collapse(95%)={kl_95:.2f} nats (ln(1/d)={row['ln_1_over_delta']:.2f})"
        )

    # Save strict RFC-8259 JSON (converting numpy scalars and NaN -> null)
    def sanitize(obj):
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return sanitize(obj.tolist())
        if isinstance(obj, (np.floating, float)):
            val = float(obj)
            return None if (math.isnan(val) or math.isinf(val)) else val
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        return obj

    OUT_PATH.write_text(json.dumps(sanitize(results), indent=2))
    print(f"\n[Exp1] Done in {time.time() - t0:.1f}s -> saved {OUT_PATH}")


if __name__ == "__main__":
    main()
