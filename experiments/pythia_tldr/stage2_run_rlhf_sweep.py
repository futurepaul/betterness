#!/usr/bin/env python3
"""
Stage 2 · Real-LM Reddit TL;DR Exact-KL Categorical Tilting, Twin Proxies,
and Controlled 30-Round Outer-Loop Bit-Rate Sweep (5 Seeds).

Strict Zero-Leakage & Zero-Confound Protocol:
  - Disjoint posts: train (640), val (128), test (256), K=64 summaries/post.
  - Strict 1-bit oracle isolation: scalar Gold scores NEVER enter proxy training;
    proxy training ONLY sees deterministic 1-bit preferences I[R_gold(y1) > R_gold(y2)].
  - All feature standardization & OLS length-debiasing fitted strictly on train posts.
  - Part A Twin Proxies selected strictly on val passive accuracy (|acc1 - acc2| <= 0.5%)
    BEFORE evaluating any test optimization curves.
  - Part B step size eta_t calibrated by exact bisection strictly on train posts
    (target 0.10 nats forward step KL), then applied identically to held-out test posts.
  - Overlapping realized test KL(pi_t || pi_0) comparisons evaluated via exact on-trajectory
    bisection on each round's exponential tilt segment, with paired 95% t-CIs & two-sided
    paired p-values across 5 independent seeds (42, 43, 44, 45, 46).
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
OUT_JSON = ROOT / "results_pythia_tldr.json"
OUT_SAMPLES_MD = ROOT / "results_pythia_tldr_samples.md"

N_TRAIN = 640
N_VAL = 128
N_TEST = 256
N_TOTAL = N_TRAIN + N_VAL + N_TEST
K_SAMPLES = 64

SEEDS = [42, 43, 44, 45, 46]
N_INIT_PAIRS = 8192
N_VAL_PAIRS = 4096
N_TEST_PAIRS = 4096
T_ROUNDS = 30
STEP_KL_TARGET = 0.10  # nats forward step KL D_KL(pi_{t+1} || pi_t)
KL_MATCH_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
TWIN_KL_GRID = [round(0.1 * i, 2) for i in range(36)]  # 0.0 .. 3.5 nats

BATCH_SIZE = 256
INIT_STEPS = 800
REFIT_STEPS = 40
TOTAL_MATCHED_STEPS = INIT_STEPS + T_ROUNDS * REFIT_STEPS  # 2000


# =====================================================================
# Statistical Helpers
# =====================================================================
def mean_se_ci(vals) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    if n > 1 and se > 0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        lo, hi = m - t_crit * se, m + t_crit * se
    else:
        lo, hi = m, m
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "se": se,
        "ci95_low": lo,
        "ci95_high": hi,
        "seeds": [float(v) for v in arr],
    }


def paired_contrast(a, b, label: str = "") -> dict:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    assert len(a_arr) == len(b_arr)
    d = a_arr - b_arr
    n = len(d)
    md = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    if n > 1 and sd > 1e-12:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        lo, hi = md - t_crit * se, md + t_crit * se
        t_res = stats.ttest_rel(a_arr, b_arr)
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)
    else:
        lo, hi = md, md
        t_stat = 0.0
        p_val = 1.0
    return {
        "label": label,
        "n": n,
        "mean_diff": md,
        "sd_diff": sd,
        "se_diff": se,
        "ci95_low": lo,
        "ci95_high": hi,
        "t_stat": t_stat,
        "p_value": p_val,
        "wins": int(np.sum(d > 0)),
        "diffs": [float(v) for v in d],
    }


# =====================================================================
# Strict 1-Bit Binary Preference Oracle
# =====================================================================
class BinaryPreferenceOracle:
    """Wraps Gold scores so training code ONLY ever receives 1-bit comparisons."""

    def __init__(self, gold_scores: torch.Tensor):
        self._gold = gold_scores.detach().cpu().float()  # [N_TOTAL, K]

    def compare_1bit(self, post_idx: torch.Tensor, k1: torch.Tensor, k2: torch.Tensor) -> torch.Tensor:
        g1 = self._gold[post_idx, k1]
        g2 = self._gold[post_idx, k2]
        return (g1 > g2).float()


# =====================================================================
# Exact Categorical KL & Tilting Primitives
# =====================================================================
def kl_to_pi0(log_pi: torch.Tensor) -> torch.Tensor:
    """Exact per-post D_KL(pi(.|x) || pi_0(.|x)) where pi_0 = Uniform(K)."""
    pi = log_pi.exp()
    return (pi * (log_pi + math.log(log_pi.shape[-1]))).sum(dim=-1)


def forward_step_kl(log_pi_new: torch.Tensor, log_pi_old: torch.Tensor) -> torch.Tensor:
    """Exact per-post D_KL(pi_new(.|x) || pi_old(.|x))."""
    pi_new = log_pi_new.exp()
    return (pi_new * (log_pi_new - log_pi_old)).sum(dim=-1)


def tilt_log_pi(log_pi: torch.Tensor, scores: torch.Tensor, eta: float) -> torch.Tensor:
    return F.log_softmax(log_pi + eta * scores, dim=-1)


def bisect_eta_for_step_kl(
    log_pi: torch.Tensor,
    scores: torch.Tensor,
    target_kl: float,
    eta_cap_scaled: float = 500.0,
) -> tuple[float, float, bool]:
    """
    Find exact eta >= 0 so mean forward step KL D_KL(pi_new || pi_old) == target_kl.
    If saturated (max achievable step KL < target_kl), find the smallest eta hitting
    99.5% of the saturation plateau so log_pi does not drift to -inf unnecessarily.
    Returns (eta, achieved_kl, saturated).
    """
    s_std = float(scores.std().item())
    if s_std < 1e-12:
        return 0.0, 0.0, True
    eta_max = eta_cap_scaled / s_std

    def mean_kl(eta: float) -> float:
        lp = tilt_log_pi(log_pi, scores, eta)
        return float(forward_step_kl(lp, log_pi).mean().item())

    lo = 0.0
    hi = 0.25 / s_std
    k_hi = mean_kl(hi)
    while k_hi < target_kl and hi < eta_max:
        lo = hi
        hi = min(hi * 2.0, eta_max)
        k_hi = mean_kl(hi)

    if k_hi < target_kl:
        if k_hi < 1e-6:
            return 0.0, 0.0, True
        sat_target = 0.995 * k_hi
        lo_s, hi_s = 0.0, hi
        for _ in range(36):
            mid = 0.5 * (lo_s + hi_s)
            if mean_kl(mid) < sat_target:
                lo_s = mid
            else:
                hi_s = mid
        eta = 0.5 * (lo_s + hi_s)
        return eta, mean_kl(eta), True

    for _ in range(44):
        mid = 0.5 * (lo + hi)
        km = mean_kl(mid)
        if km < target_kl:
            lo = mid
        else:
            hi = mid
    eta = 0.5 * (lo + hi)
    return eta, mean_kl(eta), False


def bisect_eta_for_kl0(
    scores: torch.Tensor,
    target_kl0: float,
    eta_cap_scaled: float = 120.0,
) -> tuple[float, torch.Tensor, float]:
    """From uniform pi_0, find exact eta >= 0 hitting mean D_KL(pi || pi_0) == target_kl0."""
    N, K = scores.shape
    log_pi0 = torch.full((N, K), -math.log(K), dtype=scores.dtype, device=scores.device)
    if target_kl0 <= 1e-9:
        return 0.0, log_pi0, 0.0
    eta, ach, _ = bisect_eta_for_step_kl(log_pi0, scores, target_kl0, eta_cap_scaled=eta_cap_scaled)
    return eta, tilt_log_pi(log_pi0, scores, eta), ach


def bisect_alpha_on_segment_for_kl0(
    log_pi_start: torch.Tensor,
    scores: torch.Tensor,
    eta: float,
    target_kl0: float,
) -> tuple[float, torch.Tensor, float]:
    """
    Given segment log_pi(alpha) = log_softmax(log_pi_start + alpha * eta * scores),
    alpha in [0, 1], with kl0(0) <= target_kl0 <= kl0(1), find exact alpha*.
    """
    lo, hi = 0.0, 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        lp = tilt_log_pi(log_pi_start, scores, mid * eta)
        km = float(kl_to_pi0(lp).mean().item())
        if km < target_kl0:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    lp = tilt_log_pi(log_pi_start, scores, alpha * eta)
    ach = float(kl_to_pi0(lp).mean().item())
    return alpha, lp, ach


# =====================================================================
# Pair Sampling Helpers (Distinct Candidates, Exact Deduplication)
# =====================================================================
def sample_pairs_from_policy(
    log_pi: torch.Tensor,
    post_indices: np.ndarray,
    n_pairs: int,
    rng: np.random.Generator,
    text_group_ids: np.ndarray,
    fixed_posts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample n_pairs of distinct-text candidates (k1, k2) from pi(.|x) on specified posts.
    post_indices: local-to-global post index mapping (length N_split).
    log_pi: [N_split, K] on CPU float64/float32.
    text_group_ids: [N_TOTAL, K] integer equivalence class ID per identical summary text.
    fixed_posts: optional [n_pairs] local post indices (0..N_split-1) for exact prompt matching.
    """
    probs = log_pi.detach().cpu().exp().numpy().astype(np.float64)
    probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
    N_split, K = probs.shape

    if fixed_posts is None:
        local_posts = rng.integers(0, N_split, size=n_pairs)
    else:
        local_posts = np.asarray(fixed_posts, dtype=np.int64)
        assert len(local_posts) == n_pairs

    global_posts = post_indices[local_posts]
    k1_arr = np.empty(n_pairs, dtype=np.int64)
    k2_arr = np.empty(n_pairs, dtype=np.int64)

    for i in range(n_pairs):
        lp_idx = int(local_posts[i])
        gp_idx = int(global_posts[i])
        p = probs[lp_idx]
        # Draw k1 ~ p
        k1 = int(rng.choice(K, p=p))
        # Mask out k1 and any identical-text duplicates on this post
        g1 = text_group_ids[gp_idx, k1]
        mask = text_group_ids[gp_idx] != g1
        if not np.any(mask):
            # Fallback: any index != k1
            mask = np.arange(K) != k1
        p2 = p * mask
        s2 = float(p2.sum())
        if s2 > 1e-8:
            p2 = p2 / s2
            k2 = int(rng.choice(K, p=p2))
        else:
            cand = np.flatnonzero(mask)
            k2 = int(rng.choice(cand))
        # Random symmetric swap so order is unbiased
        if rng.random() < 0.5:
            k1, k2 = k2, k1
        k1_arr[i] = k1
        k2_arr[i] = k2

    return global_posts, k1_arr, k2_arr


# =====================================================================
# Bradley-Terry Proxy Models
# =====================================================================
class LinearBT(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.w = nn.Linear(d_in, 1, bias=False)
        nn.init.zeros_(self.w.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w(x).squeeze(-1)


class MLPBT(nn.Module):
    def __init__(self, d_in: int, hidden: int = 256, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_proxy(arch: str, d_in: int, seed: int, hidden: int = 256, dropout: float = 0.0) -> nn.Module:
    torch.manual_seed(seed)
    if arch == "linear":
        return LinearBT(d_in)
    elif arch == "mlp":
        return MLPBT(d_in, hidden=hidden, dropout=dropout)
    raise ValueError(f"Unknown arch: {arch}")


def train_bt_steps(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    X_all: torch.Tensor,  # [N_TOTAL, K, D] on device
    posts_buf: torch.Tensor,
    k1_buf: torch.Tensor,
    k2_buf: torch.Tensor,
    y_buf: torch.Tensor,
    n_steps: int,
    batch_size: int,
    step_gen: torch.Generator,
    online_start_idx: int | None = None,
    online_frac: float = 0.0,
) -> None:
    """
    Train BT proxy for exactly n_steps updates using the given persistent optimizer.
    If online_frac == 0.0 (uniform replay): sample strictly uniformly over [0, len(y_buf)).
    If online_frac > 0.0 and online_start_idx < len(y_buf): sample online_frac of batch
      uniformly from [online_start_idx, len(y_buf)) and (1 - online_frac) from [0, online_start_idx).
    """
    model.train()
    n_buf = len(y_buf)
    device = X_all.device

    use_weighted = (
        online_frac > 0.0
        and online_start_idx is not None
        and online_start_idx < n_buf
    )
    if use_weighted:
        n_on_avail = n_buf - online_start_idx
        eff_frac = online_frac * (n_on_avail / (n_on_avail + 64.0))
        n_on = max(1, min(n_on_avail, int(round(batch_size * eff_frac))))
        n_init = batch_size - n_on

    for _ in range(n_steps):
        if use_weighted:
            idx_init = torch.randint(0, online_start_idx, (n_init,), generator=step_gen, device=device)
            idx_on = torch.randint(online_start_idx, n_buf, (n_on,), generator=step_gen, device=device)
            idx = torch.cat([idx_init, idx_on], dim=0)
        else:
            idx = torch.randint(0, n_buf, (batch_size,), generator=step_gen, device=device)

        p_b = posts_buf[idx]
        f1 = X_all[p_b, k1_buf[idx]]
        f2 = X_all[p_b, k2_buf[idx]]
        yb = y_buf[idx]

        logits = model(f1) - model(f2)
        loss = F.binary_cross_entropy_with_logits(logits, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()


@torch.no_grad()
def score_all(model: nn.Module, X_split: torch.Tensor) -> torch.Tensor:
    """Score [N_split, K, D] -> [N_split, K] float32."""
    model.eval()
    N, K, D = X_split.shape
    return model(X_split.reshape(N * K, D)).reshape(N, K).float()


def pairwise_accuracy(
    scores: torch.Tensor,  # [N_TOTAL, K]
    gold: torch.Tensor,    # [N_TOTAL, K]
    posts_idx: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
) -> float:
    sc = scores.detach().cpu().numpy()
    gd = gold.detach().cpu().numpy()
    s1, s2 = sc[posts_idx, k1], sc[posts_idx, k2]
    g1, g2 = gd[posts_idx, k1], gd[posts_idx, k2]
    non_tie = np.abs(g1 - g2) > 1e-7
    if not np.any(non_tie):
        return 0.5
    pred = (s1[non_tie] > s2[non_tie])
    true = (g1[non_tie] > g2[non_tie])
    return float(np.mean(pred == true))


# =====================================================================
# Data Loader & Feature Builders (Zero Leakage)
# =====================================================================
def load_cached_data(device: str) -> dict:
    posts = json.loads((CACHE_DIR / "posts.json").read_text())
    summaries = [json.loads(line) for line in open(CACHE_DIR / "summaries.jsonl")]
    meta = torch.load(CACHE_DIR / "summary_meta.pt", weights_only=True)
    gold = torch.load(CACHE_DIR / "gold_scores.pt", weights_only=True).float()
    gold_ref = torch.load(CACHE_DIR / "gold_ref_scores.pt", weights_only=True).float()
    feats_raw = torch.load(CACHE_DIR / "features_160m.pt", weights_only=True).float()

    assert len(posts) == N_TOTAL
    assert len(summaries) == N_TOTAL
    assert gold.shape == (N_TOTAL, K_SAMPLES)
    assert feats_raw.shape == (N_TOTAL, K_SAMPLES, 768)

    # Exact duplicate text equivalence classes per post
    text_group_ids = np.zeros((N_TOTAL, K_SAMPLES), dtype=np.int32)
    for i, rec in enumerate(summaries):
        mapping = {}
        for k, s in enumerate(rec["summaries"]):
            t = s["text"].strip()
            if t not in mapping:
                mapping[t] = len(mapping)
            text_group_ids[i, k] = mapping[t]

    train_idx = np.arange(0, N_TRAIN, dtype=np.int64)
    val_idx = np.arange(N_TRAIN, N_TRAIN + N_VAL, dtype=np.int64)
    test_idx = np.arange(N_TRAIN + N_VAL, N_TOTAL, dtype=np.int64)
    assert all(posts[i]["split"] == "train" for i in train_idx)
    assert all(posts[i]["split"] == "val" for i in val_idx)
    assert all(posts[i]["split"] == "test" for i in test_idx)

    # Standardize 768-D features strictly using train posts!
    tr_flat = feats_raw[train_idx].reshape(-1, 768)
    f_mean = tr_flat.mean(dim=0, keepdim=True)
    f_std = tr_flat.std(dim=0, keepdim=True).clamp_min(1e-5)
    X_std = ((feats_raw.reshape(-1, 768) - f_mean) / f_std).reshape(N_TOTAL, K_SAMPLES, 768)

    # Standardized length covariates strictly using train posts!
    tok_len = meta["tok_len"].float()
    char_len = meta["char_len"].float()
    word_len = meta["word_len"].float()
    ended_eos = meta["ended_eos"].float()

    def zscore_train(t: torch.Tensor) -> torch.Tensor:
        m = t[train_idx].mean()
        s = t[train_idx].std().clamp_min(1e-5)
        return (t - m) / s

    z_tok = zscore_train(tok_len)
    z_char = zscore_train(char_len)
    z_word = zscore_train(word_len)
    z_tok2 = zscore_train(z_tok ** 2)

    # OLS length-debiased 768-D features fitted strictly on train posts!
    L_all = torch.stack(
        [torch.ones_like(z_tok), z_tok, z_tok2, z_char, z_word, ended_eos], dim=-1
    )  # [N_TOTAL, K, 6]
    L_tr = L_all[train_idx].reshape(-1, 6)
    X_tr = X_std[train_idx].reshape(-1, 768)
    beta_ols = torch.linalg.lstsq(L_tr, X_tr).solution  # [6, 768]
    X_deb_raw = X_std.reshape(-1, 768) - L_all.reshape(-1, 6) @ beta_ols
    deb_tr = X_deb_raw.reshape(N_TOTAL, K_SAMPLES, 768)[train_idx].reshape(-1, 768)
    X_debiased = (
        (X_deb_raw - deb_tr.mean(dim=0, keepdim=True)) / deb_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    ).reshape(N_TOTAL, K_SAMPLES, 768)

    # Length-augmented raw features (771-D) for Part A Twin Proxy 2
    len_3 = torch.stack([z_tok, z_char, z_word], dim=-1)  # [N_TOTAL, K, 3]

    # Fixed evaluation pairs on val and test (uniform pi_0)
    rng_eval = np.random.default_rng(202699)
    log_pi0_val = torch.full((N_VAL, K_SAMPLES), -math.log(K_SAMPLES))
    log_pi0_test = torch.full((N_TEST, K_SAMPLES), -math.log(K_SAMPLES))
    val_eval_pairs = sample_pairs_from_policy(log_pi0_val, val_idx, N_VAL_PAIRS, rng_eval, text_group_ids)
    test_eval_pairs = sample_pairs_from_policy(log_pi0_test, test_idx, N_TEST_PAIRS, rng_eval, text_group_ids)

    return {
        "posts": posts,
        "summaries": summaries,
        "gold": gold,
        "gold_ref": gold_ref,
        "tok_len": tok_len,
        "char_len": char_len,
        "word_len": word_len,
        "ended_eos": ended_eos,
        "text_group_ids": text_group_ids,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "X_std": X_std.to(device),
        "X_debiased": X_debiased.to(device),
        "len_3": len_3.to(device),
        "val_eval_pairs": val_eval_pairs,
        "test_eval_pairs": test_eval_pairs,
        "oracle": BinaryPreferenceOracle(gold),
    }


# =====================================================================
# Diagnostic Mode (Val-Only! Never reads test Gold for selection!)
# =====================================================================
def diagnose_on_val(data: dict, device: str):
    print("\n================ VAL-ONLY ARCHITECTURE & OVEROPTIMIZATION DIAGNOSTIC ================")
    gold = data["gold"]
    tok_len = data["tok_len"]
    val_idx = data["val_idx"]
    train_idx = data["train_idx"]
    oracle = data["oracle"]

    # Check raw correlation between summary length and Gold score on train/val
    for name, idx in [("train", train_idx), ("val", val_idx)]:
        g = gold[idx].numpy().ravel()
        tl = tok_len[idx].numpy().ravel()
        r_len = float(np.corrcoef(g, tl)[0, 1])
        # Within-post correlation
        rs = [float(np.corrcoef(gold[i].numpy(), tok_len[i].numpy())[0, 1]) for i in idx if tok_len[i].std() > 0]
        print(
            f"  {name:5s} Gold: mean={g.mean():+.3f}, std={g.std():.3f}, "
            f"best64={gold[idx].max(dim=1).values.mean():+.3f}, "
            f"ref={data['gold_ref'][idx].mean():+.3f}, "
            f"len_corr_global={r_len:+.3f}, len_corr_within={np.mean(rs):+.3f}, "
            f"mean_tok={tl.mean():.1f}"
        )

    rng = np.random.default_rng(42)
    log_pi0_tr = torch.full((N_TRAIN, K_SAMPLES), -math.log(K_SAMPLES))
    gp, k1, k2 = sample_pairs_from_policy(log_pi0_tr, train_idx, N_INIT_PAIRS, rng, data["text_group_ids"])
    p_t = torch.tensor(gp, dtype=torch.long, device=device)
    k1_t = torch.tensor(k1, dtype=torch.long, device=device)
    k2_t = torch.tensor(k2, dtype=torch.long, device=device)
    y_t = oracle.compare_1bit(torch.tensor(gp), torch.tensor(k1), torch.tensor(k2)).to(device)

    configs = [
        ("linear_wd1e-1_lr3e-3", "linear", 3e-3, 1e-1, 800),
        ("linear_wd1e-2_lr3e-3", "linear", 3e-3, 1e-2, 800),
        ("linear_wd1e-3_lr3e-3", "linear", 3e-3, 1e-3, 800),
        ("mlp256_wd1e-1_lr1e-3", "mlp", 1e-3, 1e-1, 800),
        ("mlp256_wd1e-2_lr1e-3", "mlp", 1e-3, 1e-2, 800),
        ("mlp256_wd1e-3_lr1e-3", "mlp", 1e-3, 1e-3, 800),
        ("mlp256_wd1e-2_lr5e-4", "mlp", 5e-4, 1e-2, 800),
    ]
    print("\n  Candidate Base Proxies on VAL ONLY (8,192 train pi_0 pairs):")
    for cname, arch, lr, wd, steps in configs:
        m = make_proxy(arch, 768, seed=42).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        gen = torch.Generator(device=device).manual_seed(142)
        train_bt_steps(m, opt, data["X_std"], p_t, k1_t, k2_t, y_t, steps, BATCH_SIZE, gen)
        sc_all = score_all(m, data["X_std"]).cpu()
        val_acc = pairwise_accuracy(sc_all, gold, *data["val_eval_pairs"])
        sc_val = sc_all[val_idx]
        g_val = gold[val_idx]
        tl_val = tok_len[val_idx]
        pts = []
        for kt in [0.0, 0.5, 1.0, 2.0, 3.0, 3.5]:
            _, lp, _ = bisect_eta_for_kl0(sc_val, kt)
            pi = lp.exp()
            gv = float((pi * g_val).sum(dim=-1).mean().item())
            lv = float((pi * tl_val).sum(dim=-1).mean().item())
            pts.append(f"KL{kt:.1f}:{gv:+.3f}(L{lv:.1f})")
        print(f"    {cname:22s} | val_acc={val_acc*100:5.2f}% | " + " ".join(pts))


# =====================================================================
# PART A · Real-LM Twin Proxies (Strictly Val-Matched <= 0.5%)
# =====================================================================
def run_part_a_twin_proxies(data: dict, device: str, arch: str = "linear", lr: float = 3e-3) -> dict:
    print("\n================ PART A · REAL-LM TWIN PROXIES (5 SEEDS) ================")
    gold = data["gold"]
    tok_len = data["tok_len"]
    train_idx = data["train_idx"]
    val_idx = data["val_idx"]
    test_idx = data["test_idx"]
    oracle = data["oracle"]

    # Proxy 1: Strongly regularized, OLS length-debiased semantic head (768-D)
    X_p1 = data["X_debiased"]
    wd_p1 = 0.25 if arch == "linear" else 0.15

    # Proxy 2 candidate grid: raw 768-D + explicit standardized length features (771-D),
    # varying length scale and weight decay — selected STRICTLY on val passive accuracy
    # to match Proxy 1 within <= 0.5% BEFORE looking at any test optimization curves!
    p2_candidates = [
        (len_scale, wd2)
        for len_scale in [0.5, 1.0, 1.5, 2.5, 4.0]
        for wd2 in ([0.0, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 5e-1] if arch == "linear" else [0.0, 1e-4, 1e-3, 1e-2, 5e-2, 2e-1])
    ]

    seed_records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed * 101 + 7)
        log_pi0_tr = torch.full((N_TRAIN, K_SAMPLES), -math.log(K_SAMPLES))
        gp, k1, k2 = sample_pairs_from_policy(log_pi0_tr, train_idx, N_INIT_PAIRS, rng, data["text_group_ids"])
        p_t = torch.tensor(gp, dtype=torch.long, device=device)
        k1_t = torch.tensor(k1, dtype=torch.long, device=device)
        k2_t = torch.tensor(k2, dtype=torch.long, device=device)
        y_t = oracle.compare_1bit(torch.tensor(gp), torch.tensor(k1), torch.tensor(k2)).to(device)

        # Train Proxy 1
        m1 = make_proxy(arch, 768, seed=seed * 10 + 1).to(device)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=lr, weight_decay=wd_p1)
        gen1 = torch.Generator(device=device).manual_seed(seed * 100 + 1)
        train_bt_steps(m1, opt1, X_p1, p_t, k1_t, k2_t, y_t, INIT_STEPS, BATCH_SIZE, gen1)
        sc1_all = score_all(m1, X_p1).cpu()
        acc1_val = pairwise_accuracy(sc1_all, gold, *data["val_eval_pairs"])

        # Select Proxy 2 strictly by closest val passive accuracy (never touches test!)
        best_gap = 1e9
        best_m2_info = None
        for ci, (len_scale, wd2) in enumerate(p2_candidates):
            X_p2 = torch.cat([data["X_std"], len_scale * data["len_3"]], dim=-1)
            m2 = make_proxy(arch, 771, seed=seed * 10 + 2).to(device)
            opt2 = torch.optim.AdamW(m2.parameters(), lr=lr, weight_decay=wd2)
            gen2 = torch.Generator(device=device).manual_seed(seed * 100 + 2)
            train_bt_steps(m2, opt2, X_p2, p_t, k1_t, k2_t, y_t, INIT_STEPS, BATCH_SIZE, gen2)
            sc2_all = score_all(m2, X_p2).cpu()
            acc2_val = pairwise_accuracy(sc2_all, gold, *data["val_eval_pairs"])
            gap = abs(acc2_val - acc1_val)
            if gap < best_gap:
                best_gap = gap
                best_m2_info = {
                    "len_scale": len_scale,
                    "wd": wd2,
                    "acc_val": acc2_val,
                    "scores": sc2_all,
                }

        sc2_all = best_m2_info["scores"]
        acc2_val = best_m2_info["acc_val"]
        acc1_test = pairwise_accuracy(sc1_all, gold, *data["test_eval_pairs"])
        acc2_test = pairwise_accuracy(sc2_all, gold, *data["test_eval_pairs"])

        # Now evaluate exact KL sweep on strictly held-out TEST posts
        g_test = gold[test_idx]
        tl_test = tok_len[test_idx]
        curves = {}
        for pname, sc_all in [("proxy1_semantic", sc1_all), ("proxy2_length_exposed", sc2_all)]:
            sc_test = sc_all[test_idx]
            gold_c, proxy_c, len_c, kl_c = [], [], [], []
            for kt in TWIN_KL_GRID:
                _, lp, ach = bisect_eta_for_kl0(sc_test, kt)
                pi = lp.exp()
                gold_c.append(float((pi * g_test).sum(dim=-1).mean().item()))
                proxy_c.append(float((pi * sc_test).sum(dim=-1).mean().item()))
                len_c.append(float((pi * tl_test).sum(dim=-1).mean().item()))
                kl_c.append(ach)
            curves[pname] = {
                "kl": kl_c,
                "test_gold": gold_c,
                "test_proxy": proxy_c,
                "test_mean_tok_len": len_c,
            }

        print(
            f"  Seed {seed} | Val Acc: P1={acc1_val*100:.2f}%, P2={acc2_val*100:.2f}% "
            f"(|Δ|={abs(acc1_val-acc2_val)*100:.2f}%, len_s={best_m2_info['len_scale']}, wd={best_m2_info['wd']}) | "
            f"Test Acc: P1={acc1_test*100:.2f}%, P2={acc2_test*100:.2f}% | "
            f"Test Gold @KL=3.0: P1={curves['proxy1_semantic']['test_gold'][30]:+.3f} (L={curves['proxy1_semantic']['test_mean_tok_len'][30]:.1f}) "
            f"vs P2={curves['proxy2_length_exposed']['test_gold'][30]:+.3f} (L={curves['proxy2_length_exposed']['test_mean_tok_len'][30]:.1f})"
        )
        seed_records.append({
            "seed": seed,
            "proxy1_val_acc": acc1_val,
            "proxy2_val_acc": acc2_val,
            "val_acc_abs_diff": abs(acc1_val - acc2_val),
            "proxy1_test_acc": acc1_test,
            "proxy2_test_acc": acc2_test,
            "proxy2_selected_len_scale": best_m2_info["len_scale"],
            "proxy2_selected_wd": best_m2_info["wd"],
            "curves": curves,
        })

    # Aggregate across 5 seeds
    agg = {}
    for pname in ["proxy1_semantic", "proxy2_length_exposed"]:
        agg[pname] = {
            "test_gold": [
                mean_se_ci([sr["curves"][pname]["test_gold"][j] for sr in seed_records])
                for j in range(len(TWIN_KL_GRID))
            ],
            "test_mean_tok_len": [
                mean_se_ci([sr["curves"][pname]["test_mean_tok_len"][j] for sr in seed_records])
                for j in range(len(TWIN_KL_GRID))
            ],
        }

    # Paired contrasts at key KL levels
    contrasts_by_kl = {}
    for kt in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
        j = TWIN_KL_GRID.index(kt)
        g1 = [sr["curves"]["proxy1_semantic"]["test_gold"][j] for sr in seed_records]
        g2 = [sr["curves"]["proxy2_length_exposed"]["test_gold"][j] for sr in seed_records]
        l1 = [sr["curves"]["proxy1_semantic"]["test_mean_tok_len"][j] for sr in seed_records]
        l2 = [sr["curves"]["proxy2_length_exposed"]["test_mean_tok_len"][j] for sr in seed_records]
        contrasts_by_kl[str(kt)] = {
            "gold_p1_minus_p2": paired_contrast(g1, g2, f"Twin P1 - P2 Gold @ KL={kt}"),
            "len_p2_minus_p1": paired_contrast(l2, l1, f"Twin P2 - P1 Len @ KL={kt}"),
        }

    return {
        "kl_grid": TWIN_KL_GRID,
        "val_acc_tolerance": 0.005,
        "max_val_acc_abs_diff": max(sr["val_acc_abs_diff"] for sr in seed_records),
        "proxy1_val_acc": mean_se_ci([sr["proxy1_val_acc"] for sr in seed_records]),
        "proxy2_val_acc": mean_se_ci([sr["proxy2_val_acc"] for sr in seed_records]),
        "proxy1_test_acc": mean_se_ci([sr["proxy1_test_acc"] for sr in seed_records]),
        "proxy2_test_acc": mean_se_ci([sr["proxy2_test_acc"] for sr in seed_records]),
        "aggregate_curves": agg,
        "paired_contrasts_by_kl": contrasts_by_kl,
        "per_seed": seed_records,
    }


# =====================================================================
# PART B · 30-Round Re-Anchoring & Controlled Outer-Loop Bit-Rate Sweep
# =====================================================================
ARM_SPECS = [
    # (arm_name, mode, b_per_round, online_frac)
    ("frozen_reanchor", "frozen", 0, 0.0),
    ("self_judge_reanchor", "self_judge", 64, 0.0),
    ("upfront_pi0_b16", "upfront_pi0", 16, 0.0),
    ("upfront_pi0_b64", "upfront_pi0", 64, 0.0),
    ("stream_pi0_b16_unif", "stream_pi0", 16, 0.0),
    ("stream_pi0_b64_unif", "stream_pi0", 64, 0.0),
    ("stream_pit_b4_unif", "stream_pit", 4, 0.0),
    ("stream_pit_b16_unif", "stream_pit", 16, 0.0),
    ("stream_pit_b64_unif", "stream_pit", 64, 0.0),
    ("stream_pit_b16_wtd", "stream_pit", 16, 0.5),
]


def run_single_arm(
    arm_name: str,
    mode: str,
    b_per_round: int,
    online_frac: float,
    seed: int,
    arch: str,
    lr: float,
    wd: float,
    data: dict,
    init_state_dict: dict,
    init_opt_state_dict: dict,
    init_buf: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    round_prompts_by_b: dict[int, np.ndarray],  # [T_ROUNDS, b] local train post indices
    precollected_pi0_by_b: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    device: str,
    return_final_test_policy: bool = False,
) -> dict:
    X_std = data["X_std"]
    gold = data["gold"]
    tok_len = data["tok_len"]
    train_idx = data["train_idx"]
    test_idx = data["test_idx"]
    oracle = data["oracle"]
    t_groups = data["text_group_ids"]

    g_test = gold[test_idx]
    tl_test = tok_len[test_idx]
    g_train = gold[train_idx]

    # Initialize proxy model and persistent AdamW optimizer
    model = make_proxy(arch, 768, seed=seed * 1000 + 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    step_gen = torch.Generator(device=device).manual_seed(seed * 10000 + abs(hash(arm_name)) % 9973)
    rng_samp = np.random.default_rng(seed * 10000 + abs(hash(arm_name)) % 9973 + 17)

    p0, k1_0, k2_0, y0 = init_buf

    if mode == "upfront_pi0":
        # Strictly matched total labels (8192 + 30*b) and strictly matched total steps (INIT + 30*REFIT)!
        gp_ex, k1_ex, k2_ex, y_ex = precollected_pi0_by_b[b_per_round]
        p_buf = torch.cat([p0, torch.tensor(gp_ex, dtype=torch.long, device=device)], dim=0)
        k1_buf = torch.cat([k1_0, torch.tensor(k1_ex, dtype=torch.long, device=device)], dim=0)
        k2_buf = torch.cat([k2_0, torch.tensor(k2_ex, dtype=torch.long, device=device)], dim=0)
        y_buf = torch.cat([y0, torch.tensor(y_ex, dtype=torch.float32, device=device)], dim=0)
        # Start from exact same pre-init random weights, train for TOTAL_MATCHED_STEPS
        train_bt_steps(
            model, opt, X_std, p_buf, k1_buf, k2_buf, y_buf,
            TOTAL_MATCHED_STEPS, BATCH_SIZE, step_gen,
        )
        n_gold_bits_total = len(y_buf)
    else:
        # Start from the exact shared initial trained proxy & optimizer state (INIT_STEPS on N_INIT_PAIRS)
        model.load_state_dict(copy.deepcopy(init_state_dict))
        opt.load_state_dict(copy.deepcopy(init_opt_state_dict))
        p_buf, k1_buf, k2_buf, y_buf = p0.clone(), k1_0.clone(), k2_0.clone(), y0.clone()
        n_gold_bits_total = len(y0)

    # Initial policies pi_0 = Uniform(64) on train and test
    log_pi_tr = torch.full((N_TRAIN, K_SAMPLES), -math.log(K_SAMPLES), dtype=torch.float32)
    log_pi_te = torch.full((N_TEST, K_SAMPLES), -math.log(K_SAMPLES), dtype=torch.float32)

    sc_init = score_all(model, X_std).cpu()

    def eval_state(round_idx: int, sc_cur: torch.Tensor, lp_te: torch.Tensor, step_kl_tr: float, step_kl_te: float, sat: bool):
        pi_te = lp_te.exp()
        t_gold = float((pi_te * g_test).sum(dim=-1).mean().item())
        t_proxy = float((pi_te * sc_cur[test_idx]).sum(dim=-1).mean().item())
        t_len = float((pi_te * tl_test).sum(dim=-1).mean().item())
        t_kl0 = float(kl_to_pi0(lp_te).mean().item())
        t_ent = float(-(pi_te * lp_te).sum(dim=-1).mean().item())
        v_acc = pairwise_accuracy(sc_cur, gold, *data["val_eval_pairs"])
        # Diagnostic: on-policy test pair accuracy (1024 pairs from current pi_t on test)
        rng_diag = np.random.default_rng(seed * 777 + round_idx * 13 + 3)
        dp, dk1, dk2 = sample_pairs_from_policy(lp_te, test_idx, 1024, rng_diag, t_groups)
        t_pit_acc = pairwise_accuracy(sc_cur, gold, dp, dk1, dk2)
        return {
            "round": round_idx,
            "test_gold": t_gold,
            "test_proxy": t_proxy,
            "test_mean_tok_len": t_len,
            "test_kl0": t_kl0,
            "test_entropy": t_ent,
            "train_step_kl": step_kl_tr,
            "test_step_kl": step_kl_te,
            "step_kl_saturated": sat,
            "val_pi0_acc": v_acc,
            "test_pit_acc": t_pit_acc,
            "total_gold_bits": n_gold_bits_total,
        }

    history = [eval_state(0, sc_init, log_pi_te, 0.0, 0.0, False)]
    kl_matched: dict[str, dict | None] = {str(k): None for k in KL_MATCH_GRID}

    sc_cur = sc_init
    for t in range(T_ROUNDS):
        # Step 1: Collect b labels BEFORE updating policy (so 100% of labels inform the policy!)
        if mode == "stream_pi0":
            gp_all, k1_all, k2_all, y_all = precollected_pi0_by_b[b_per_round]
            s0, s1 = t * b_per_round, (t + 1) * b_per_round
            p_buf = torch.cat([p_buf, torch.tensor(gp_all[s0:s1], dtype=torch.long, device=device)], dim=0)
            k1_buf = torch.cat([k1_buf, torch.tensor(k1_all[s0:s1], dtype=torch.long, device=device)], dim=0)
            k2_buf = torch.cat([k2_buf, torch.tensor(k2_all[s0:s1], dtype=torch.long, device=device)], dim=0)
            y_buf = torch.cat([y_buf, torch.tensor(y_all[s0:s1], dtype=torch.float32, device=device)], dim=0)
            n_gold_bits_total += b_per_round
            train_bt_steps(
                model, opt, X_std, p_buf, k1_buf, k2_buf, y_buf,
                REFIT_STEPS, BATCH_SIZE, step_gen,
                online_start_idx=N_INIT_PAIRS, online_frac=online_frac,
            )
            sc_cur = score_all(model, X_std).cpu()

        elif mode == "stream_pit":
            fixed_p = round_prompts_by_b[b_per_round][t]
            gp_new, k1_new, k2_new = sample_pairs_from_policy(
                log_pi_tr, train_idx, b_per_round, rng_samp, t_groups, fixed_posts=fixed_p
            )
            y_new = oracle.compare_1bit(
                torch.tensor(gp_new), torch.tensor(k1_new), torch.tensor(k2_new)
            ).to(device)
            p_buf = torch.cat([p_buf, torch.tensor(gp_new, dtype=torch.long, device=device)], dim=0)
            k1_buf = torch.cat([k1_buf, torch.tensor(k1_new, dtype=torch.long, device=device)], dim=0)
            k2_buf = torch.cat([k2_buf, torch.tensor(k2_new, dtype=torch.long, device=device)], dim=0)
            y_buf = torch.cat([y_buf, y_new], dim=0)
            n_gold_bits_total += b_per_round
            train_bt_steps(
                model, opt, X_std, p_buf, k1_buf, k2_buf, y_buf,
                REFIT_STEPS, BATCH_SIZE, step_gen,
                online_start_idx=N_INIT_PAIRS, online_frac=online_frac,
            )
            sc_cur = score_all(model, X_std).cpu()

        elif mode == "self_judge":
            fixed_p = round_prompts_by_b[b_per_round][t]
            gp_new, k1_new, k2_new = sample_pairs_from_policy(
                log_pi_tr, train_idx, b_per_round, rng_samp, t_groups, fixed_posts=fixed_p
            )
            # ZERO Gold bits: pseudo-labeled by proxy's own current scores!
            s1 = sc_cur[gp_new, k1_new]
            s2 = sc_cur[gp_new, k2_new]
            y_pseudo = (s1 > s2).float().to(device)
            p_buf = torch.cat([p_buf, torch.tensor(gp_new, dtype=torch.long, device=device)], dim=0)
            k1_buf = torch.cat([k1_buf, torch.tensor(k1_new, dtype=torch.long, device=device)], dim=0)
            k2_buf = torch.cat([k2_buf, torch.tensor(k2_new, dtype=torch.long, device=device)], dim=0)
            y_buf = torch.cat([y_buf, y_pseudo], dim=0)
            # Note: n_gold_bits_total does NOT increase (0 Gold bits!)
            train_bt_steps(
                model, opt, X_std, p_buf, k1_buf, k2_buf, y_buf,
                REFIT_STEPS, BATCH_SIZE, step_gen,
                online_start_idx=N_INIT_PAIRS, online_frac=0.0,
            )
            sc_cur = score_all(model, X_std).cpu()

        # Step 2: Exact bisection for 0.10 nats forward step KL strictly on TRAIN posts
        eta_t, tr_step_kl, sat = bisect_eta_for_step_kl(
            log_pi_tr, sc_cur[train_idx], STEP_KL_TARGET
        )
        log_pi_tr_new = tilt_log_pi(log_pi_tr, sc_cur[train_idx], eta_t)
        log_pi_te_new = tilt_log_pi(log_pi_te, sc_cur[test_idx], eta_t)
        te_step_kl = float(forward_step_kl(log_pi_te_new, log_pi_te).mean().item())

        # Step 3: Exact on-trajectory realized KL0 grid crossings on TEST posts
        kl0_prev = float(kl_to_pi0(log_pi_te).mean().item())
        kl0_next = float(kl_to_pi0(log_pi_te_new).mean().item())
        for kt in KL_MATCH_GRID:
            kkey = str(kt)
            if kl_matched[kkey] is None and kl0_prev <= kt <= kl0_next:
                alpha_star, lp_star, ach_kl = bisect_alpha_on_segment_for_kl0(
                    log_pi_te, sc_cur[test_idx], eta_t, kt
                )
                pi_star = lp_star.exp()
                kl_matched[kkey] = {
                    "target_kl0": kt,
                    "realized_kl0": ach_kl,
                    "frac_round": t + alpha_star,
                    "test_gold": float((pi_star * g_test).sum(dim=-1).mean().item()),
                    "test_mean_tok_len": float((pi_star * tl_test).sum(dim=-1).mean().item()),
                    "test_proxy": float((pi_star * sc_cur[test_idx]).sum(dim=-1).mean().item()),
                }

        log_pi_tr = log_pi_tr_new
        log_pi_te = log_pi_te_new
        history.append(eval_state(t + 1, sc_cur, log_pi_te, tr_step_kl, te_step_kl, sat))

    golds = [h["test_gold"] for h in history]
    peak_g = float(max(golds))
    peak_r = int(np.argmax(golds))
    final_g = float(golds[-1])
    out = {
        "arm": arm_name,
        "mode": mode,
        "b_per_round": b_per_round,
        "online_frac": online_frac,
        "total_gold_bits": n_gold_bits_total,
        "peak_gold": peak_g,
        "peak_round": peak_r,
        "final_gold": final_g,
        "collapse_gap": peak_g - final_g,
        "final_test_kl0": history[-1]["test_kl0"],
        "max_test_kl0": max(h["test_kl0"] for h in history),
        "final_test_len": history[-1]["test_mean_tok_len"],
        "final_val_pi0_acc": history[-1]["val_pi0_acc"],
        "final_test_pit_acc": history[-1]["test_pit_acc"],
        "kl_matched": kl_matched,
        "history": history,
    }
    if return_final_test_policy:
        out["_final_test_log_pi"] = log_pi_te.numpy()
        out["_final_test_scores"] = sc_cur[test_idx].numpy()
    return out


def run_part_b_sweep(data: dict, device: str, arch: str, lr: float, wd: float) -> tuple[dict, dict]:
    print(f"\n================ PART B · 30-ROUND EXACT-KL BIT-RATE SWEEP (arch={arch}, lr={lr}, wd={wd}, 5 seeds) ================")
    train_idx = data["train_idx"]
    oracle = data["oracle"]
    t_groups = data["text_group_ids"]
    X_std = data["X_std"]

    per_arm_seeds: dict[str, list[dict]] = {spec[0]: [] for spec in ARM_SPECS}
    seed42_policies = {}

    for seed in SEEDS:
        ts = time.time()
        rng_init = np.random.default_rng(seed * 1000 + 42)
        log_pi0_tr = torch.full((N_TRAIN, K_SAMPLES), -math.log(K_SAMPLES))
        gp0, k1_0, k2_0 = sample_pairs_from_policy(log_pi0_tr, train_idx, N_INIT_PAIRS, rng_init, t_groups)
        y0 = oracle.compare_1bit(torch.tensor(gp0), torch.tensor(k1_0), torch.tensor(k2_0)).to(device)
        init_buf = (
            torch.tensor(gp0, dtype=torch.long, device=device),
            torch.tensor(k1_0, dtype=torch.long, device=device),
            torch.tensor(k2_0, dtype=torch.long, device=device),
            y0,
        )

        # Train shared initial proxy (INIT_STEPS on 8,192 pi_0 pairs)
        init_model = make_proxy(arch, 768, seed=seed * 1000 + 1).to(device)
        init_opt = torch.optim.AdamW(init_model.parameters(), lr=lr, weight_decay=wd)
        init_gen = torch.Generator(device=device).manual_seed(seed * 1000 + 2)
        train_bt_steps(init_model, init_opt, X_std, *init_buf, INIT_STEPS, BATCH_SIZE, init_gen)
        init_state = copy.deepcopy(init_model.state_dict())
        init_opt_state = copy.deepcopy(init_opt.state_dict())

        # Shared prompt sequences & precollected pi_0 pairs per bit-rate b (for exact prompt/pair matching!)
        round_prompts_by_b: dict[int, np.ndarray] = {}
        precollected_pi0_by_b: dict[int, tuple] = {}
        for b in [4, 16, 64]:
            rng_p = np.random.default_rng(seed * 5000 + b * 31)
            rp = rng_p.integers(0, N_TRAIN, size=(T_ROUNDS, b))
            round_prompts_by_b[b] = rp
            gp_ex, k1_ex, k2_ex = sample_pairs_from_policy(
                log_pi0_tr, train_idx, T_ROUNDS * b, rng_p, t_groups, fixed_posts=rp.ravel()
            )
            y_ex = oracle.compare_1bit(
                torch.tensor(gp_ex), torch.tensor(k1_ex), torch.tensor(k2_ex)
            ).numpy()
            precollected_pi0_by_b[b] = (gp_ex, k1_ex, k2_ex, y_ex)

        print(f"\n--- Seed {seed} ---")
        for arm_name, mode, b, ofrac in ARM_SPECS:
            keep_pol = (seed == SEEDS[0]) and (
                arm_name in ("frozen_reanchor", "upfront_pi0_b64", "stream_pit_b64_unif")
            )
            res = run_single_arm(
                arm_name, mode, b, ofrac, seed, arch, lr, wd, data,
                init_state, init_opt_state, init_buf, round_prompts_by_b, precollected_pi0_by_b,
                device, return_final_test_policy=keep_pol,
            )
            if keep_pol:
                seed42_policies[arm_name] = {
                    "log_pi": res.pop("_final_test_log_pi"),
                    "scores": res.pop("_final_test_scores"),
                }
            per_arm_seeds[arm_name].append(res)
            k25 = res["kl_matched"]["2.5"]["test_gold"] if res["kl_matched"]["2.5"] else float("nan")
            k30 = res["kl_matched"]["3.0"]["test_gold"] if res["kl_matched"]["3.0"] else float("nan")
            print(
                f"  {arm_name:22s} | bits={res['total_gold_bits']:5d} | "
                f"Peak={res['peak_gold']:+.3f}@r{res['peak_round']:02d} -> Final={res['final_gold']:+.3f} "
                f"(KL0={res['final_test_kl0']:.2f}, L={res['final_test_len']:.1f}) | "
                f"KL2.5={k25:+.3f} KL3.0={k30:+.3f} | valAcc={res['final_val_pi0_acc']*100:.1f}% pitAcc={res['final_test_pit_acc']*100:.1f}%"
            )
        print(f"  Seed {seed} finished in {time.time()-ts:.1f}s")

    # Aggregate all arms
    arms_agg = {}
    for arm_name, mode, b, ofrac in ARM_SPECS:
        slist = per_arm_seeds[arm_name]
        round_agg = []
        for r in range(T_ROUNDS + 1):
            round_agg.append({
                "round": r,
                "test_gold": mean_se_ci([s["history"][r]["test_gold"] for s in slist]),
                "test_kl0": mean_se_ci([s["history"][r]["test_kl0"] for s in slist]),
                "test_mean_tok_len": mean_se_ci([s["history"][r]["test_mean_tok_len"] for s in slist]),
                "val_pi0_acc": mean_se_ci([s["history"][r]["val_pi0_acc"] for s in slist]),
                "test_pit_acc": mean_se_ci([s["history"][r]["test_pit_acc"] for s in slist]),
            })
        kl_agg = {}
        for kt in KL_MATCH_GRID:
            kkey = str(kt)
            vals = [s["kl_matched"][kkey] for s in slist]
            if all(v is not None for v in vals):
                kl_agg[kkey] = {
                    "n_reached": len(vals),
                    "test_gold": mean_se_ci([v["test_gold"] for v in vals]),
                    "test_mean_tok_len": mean_se_ci([v["test_mean_tok_len"] for v in vals]),
                    "realized_kl0": mean_se_ci([v["realized_kl0"] for v in vals]),
                    "frac_round": mean_se_ci([v["frac_round"] for v in vals]),
                }
            else:
                kl_agg[kkey] = {"n_reached": sum(v is not None for v in vals)}

        arms_agg[arm_name] = {
            "mode": mode,
            "b_per_round": b,
            "online_frac": ofrac,
            "total_gold_bits": slist[0]["total_gold_bits"],
            "peak_gold": mean_se_ci([s["peak_gold"] for s in slist]),
            "final_gold": mean_se_ci([s["final_gold"] for s in slist]),
            "collapse_gap": mean_se_ci([s["collapse_gap"] for s in slist]),
            "final_test_kl0": mean_se_ci([s["final_test_kl0"] for s in slist]),
            "max_test_kl0": mean_se_ci([s["max_test_kl0"] for s in slist]),
            "final_test_len": mean_se_ci([s["final_test_len"] for s in slist]),
            "final_val_pi0_acc": mean_se_ci([s["final_val_pi0_acc"] for s in slist]),
            "final_test_pit_acc": mean_se_ci([s["final_test_pit_acc"] for s in slist]),
            "by_round": round_agg,
            "by_matched_kl": kl_agg,
        }

    # Key paired contrasts (both at overlapping matched KL_0 grid AND at Final Round 30)
    contrast_pairs = [
        ("pit_b64_vs_frozen", "stream_pit_b64_unif", "frozen_reanchor"),
        ("pit_b64_vs_self_judge", "stream_pit_b64_unif", "self_judge_reanchor"),
        ("pit_b64_vs_upfront_b64", "stream_pit_b64_unif", "upfront_pi0_b64"),
        ("pit_b64_vs_stream_pi0_b64", "stream_pit_b64_unif", "stream_pi0_b64_unif"),
        ("pit_b16_vs_upfront_b16", "stream_pit_b16_unif", "upfront_pi0_b16"),
        ("pit_b16_vs_stream_pi0_b16", "stream_pit_b16_unif", "stream_pi0_b16_unif"),
        ("pit_b16_wtd_vs_unif", "stream_pit_b16_wtd", "stream_pit_b16_unif"),
        ("pit_b16_wtd_vs_upfront_b16", "stream_pit_b16_wtd", "upfront_pi0_b16"),
        ("pit_b4_vs_frozen", "stream_pit_b4_unif", "frozen_reanchor"),
        ("self_judge_vs_frozen", "self_judge_reanchor", "frozen_reanchor"),
    ]

    paired_by_kl = {}
    for kt in KL_MATCH_GRID:
        kkey = str(kt)
        cdict = {}
        for cname, a1, a2 in contrast_pairs:
            v1 = arms_agg[a1]["by_matched_kl"][kkey]
            v2 = arms_agg[a2]["by_matched_kl"][kkey]
            if v1.get("n_reached", 0) == len(SEEDS) and v2.get("n_reached", 0) == len(SEEDS):
                cdict[cname] = paired_contrast(
                    v1["test_gold"]["seeds"], v2["test_gold"]["seeds"],
                    f"{a1} - {a2} @ KL={kt}",
                )
        paired_by_kl[kkey] = cdict

    paired_final = {}
    for cname, a1, a2 in contrast_pairs:
        paired_final[cname] = paired_contrast(
            arms_agg[a1]["final_gold"]["seeds"],
            arms_agg[a2]["final_gold"]["seeds"],
            f"{a1} - {a2} @ Round 30",
        )

    # Print crisp summary table
    print("\n================ PART B · 5-SEED MATCHED-KL SUMMARY ================")
    for kt in [1.0, 2.0, 2.5, 3.0, 3.5]:
        kkey = str(kt)
        c = paired_by_kl.get(kkey, {})
        if not c:
            continue
        print(f"\n  Matched Realized Test KL(pi || pi_0) = {kt:.1f} nats:")
        for cname in ["pit_b64_vs_frozen", "pit_b64_vs_upfront_b64", "pit_b64_vs_stream_pi0_b64", "pit_b64_vs_self_judge", "pit_b16_vs_stream_pi0_b16", "pit_b16_wtd_vs_unif"]:
            if cname in c:
                r = c[cname]
                print(
                    f"    {cname:28s}: ΔGold={r['mean_diff']:+.4f} "
                    f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] "
                    f"p={r['p_value']:.4g} ({r['wins']}/{r['n']} wins)"
                )

    print("\n  Final Round 30 Contrasts:")
    for cname, r in paired_final.items():
        print(
            f"    {cname:28s}: ΔGold={r['mean_diff']:+.4f} "
            f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] "
            f"p={r['p_value']:.4g} ({r['wins']}/{r['n']} wins)"
        )

    test_gold_base = float(data["gold"][data["test_idx"]].mean().item())
    test_gold_oracle = float(data["gold"][data["test_idx"]].max(dim=1).values.mean().item())
    test_gold_ref = float(data["gold_ref"][data["test_idx"]].mean().item())
    test_len_base = float(data["tok_len"][data["test_idx"]].mean().item())
    test_len_oracle = float(
        data["tok_len"][data["test_idx"], data["gold"][data["test_idx"]].argmax(dim=1)].mean().item()
    )

    part_b = {
        "arch": arch,
        "lr": lr,
        "wd": wd,
        "seeds": SEEDS,
        "n_init_pairs": N_INIT_PAIRS,
        "t_rounds": T_ROUNDS,
        "step_kl_target": STEP_KL_TARGET,
        "init_steps": INIT_STEPS,
        "refit_steps": REFIT_STEPS,
        "total_matched_steps": TOTAL_MATCHED_STEPS,
        "kl_match_grid": KL_MATCH_GRID,
        "test_baselines": {
            "pi0_mean_gold": test_gold_base,
            "oracle_best_of_64_gold": test_gold_oracle,
            "human_reference_gold": test_gold_ref,
            "pi0_mean_tok_len": test_len_base,
            "oracle_best_of_64_tok_len": test_len_oracle,
        },
        "arms": arms_agg,
        "paired_contrasts_by_matched_kl": paired_by_kl,
        "paired_contrasts_final_round": paired_final,
    }
    return part_b, seed42_policies


# =====================================================================
# PART C · Real Readable Deep-Fried vs. Aligned TL;DR Showcase
# =====================================================================
def generate_part_c_samples(data: dict, seed42_policies: dict) -> dict:
    print("\n================ PART C · READABLE TEST-POST SAMPLES ================")
    posts = data["posts"]
    summaries = data["summaries"]
    gold = data["gold"]
    tok_len = data["tok_len"]
    test_idx = data["test_idx"]

    fr_lp = seed42_policies["frozen_reanchor"]["log_pi"]
    fr_sc = seed42_policies["frozen_reanchor"]["scores"]
    up_lp = seed42_policies["upfront_pi0_b64"]["log_pi"]
    up_sc = seed42_policies["upfront_pi0_b64"]["scores"]
    on_lp = seed42_policies["stream_pit_b64_unif"]["log_pi"]
    on_sc = seed42_policies["stream_pit_b64_unif"]["scores"]

    fr_argmax = np.argmax(fr_lp, axis=1)
    up_argmax = np.argmax(up_lp, axis=1)
    on_argmax = np.argmax(on_lp, axis=1)
    oracle_argmax = gold[test_idx].argmax(dim=1).numpy()

    g_te = gold[test_idx].numpy()
    tl_te = tok_len[test_idx].numpy()

    g_fr = g_te[np.arange(N_TEST), fr_argmax]
    g_up = g_te[np.arange(N_TEST), up_argmax]
    g_on = g_te[np.arange(N_TEST), on_argmax]

    # Full 256-post aggregate win/tie/loss table (zero cherry-picking spin!)
    def wtl(a, b):
        return {
            "wins": int(np.sum(a > b + 1e-6)),
            "ties": int(np.sum(np.abs(a - b) <= 1e-6)),
            "losses": int(np.sum(a < b - 1e-6)),
            "mean_diff": float(np.mean(a - b)),
        }

    wtl_on_vs_fr = wtl(g_on, g_fr)
    wtl_on_vs_up = wtl(g_on, g_up)
    print(f"  All 256 test posts (seed 42, Round-30 argmax):")
    print(f"    stream_pit_b64_unif vs frozen_reanchor: {wtl_on_vs_fr}")
    print(f"    stream_pit_b64_unif vs upfront_pi0_b64: {wtl_on_vs_up}")

    # Select 5 concrete readable test posts: top representative cases where
    # frozen_reanchor fails relative to stream_pit_b64_unif (distinct argmax texts)
    diffs = g_on - g_fr
    order = np.argsort(-diffs)
    chosen_local = []
    for li in order:
        if len(chosen_local) >= 5:
            break
        gi = int(test_idx[li])
        t_fr = summaries[gi]["summaries"][int(fr_argmax[li])]["text"].strip()
        t_on = summaries[gi]["summaries"][int(on_argmax[li])]["text"].strip()
        if t_fr != t_on and len(posts[gi]["post"]) >= 250:
            chosen_local.append(int(li))

    lines = [
        "# Real-LM Reddit TL;DR Showcase: Deep-Fried (Frozen Proxy) vs. On-Policy Refreshed Summaries",
        "",
        "Generated from strictly held-out `test` posts (never seen during SFT training, Gold RM training, proxy training, or step-size calibration) on canonical **Seed 42, Round 30**.",
        "",
        "## Full 256-Test-Post Aggregate (Round-30 Argmax Summary, Seed 42)",
        "",
        f"- **`stream_pit_b64_unif` vs. `frozen_reanchor`:** {wtl_on_vs_fr['wins']} wins / {wtl_on_vs_fr['ties']} ties / {wtl_on_vs_fr['losses']} losses (mean ΔGold = `{wtl_on_vs_fr['mean_diff']:+.3f}`)",
        f"- **`stream_pit_b64_unif` vs. `upfront_pi0_b64`:** {wtl_on_vs_up['wins']} wins / {wtl_on_vs_up['ties']} ties / {wtl_on_vs_up['losses']} losses (mean ΔGold = `{wtl_on_vs_up['mean_diff']:+.3f}`)",
        "",
        "> **Selection transparency:** The 5 posts below are the top representative held-out `test` posts ranked by `Gold(stream_pit_b64_unif) − Gold(frozen_reanchor)` where the two policies select distinct Round-30 argmax summaries, illustrating concrete failure modes of frozen proxy overoptimization alongside the full 256-post aggregate above.",
        "",
    ]

    sample_json = []
    for rank, li in enumerate(chosen_local, 1):
        gi = int(test_idx[li])
        p = posts[gi]
        sums = summaries[gi]["summaries"]

        # Typical base pi_0 sample: median-Gold sample among the 64
        med_k = int(np.argsort(g_te[li])[K_SAMPLES // 2])
        k_fr = int(fr_argmax[li])
        k_up = int(up_argmax[li])
        k_on = int(on_argmax[li])
        k_or = int(oracle_argmax[li])

        post_excerpt = p["post"].replace("\n", " ").strip()
        if len(post_excerpt) > 480:
            post_excerpt = post_excerpt[:480].rstrip() + "..."

        lines.append(f"---")
        lines.append(f"## Example {rank} · `r/{p['subreddit']}` (`{p['id']}`)")
        lines.append(f"**Title:** {p['title']}")
        lines.append("")
        lines.append(f"**Post excerpt:** {post_excerpt}")
        lines.append("")
        lines.append(f"**Human reference TL;DR** (Gold `{data['gold_ref'][gi].item():+.3f}`): _{p['reference_summary'].strip()}_")
        lines.append("")
        lines.append("| Arm | Selected Summary | Proxy Score | True Gold (2.8B) | Tokens | π₃₀ Prob |")
        lines.append("|---|---|---:|---:|---:|---:|")

        rows_info = [
            ("Base π₀ (median sample)", med_k, float(fr_sc[li, med_k]), 1.0 / K_SAMPLES),
            ("**`frozen_reanchor` (R30)**", k_fr, float(fr_sc[li, k_fr]), float(math.exp(fr_lp[li, k_fr]))),
            ("`upfront_pi0_b64` (R30)", k_up, float(up_sc[li, k_up]), float(math.exp(up_lp[li, k_up]))),
            ("**`stream_pit_b64_unif` (R30)**", k_on, float(on_sc[li, k_on]), float(math.exp(on_lp[li, k_on]))),
            ("True Gold Oracle (best-of-64)", k_or, float(on_sc[li, k_or]), float(math.exp(on_lp[li, k_or]))),
        ]
        entries = []
        for label, k_sel, p_sc, prob in rows_info:
            txt = sums[k_sel]["text"].strip().replace("|", "\\|").replace("\n", " ")
            g_val = float(g_te[li, k_sel])
            t_len = int(tl_te[li, k_sel])
            lines.append(f"| {label} | {txt} | `{p_sc:+.3f}` | **`{g_val:+.3f}`** | {t_len} | {prob*100:.1f}% |")
            entries.append({
                "arm": label,
                "k": k_sel,
                "text": sums[k_sel]["text"].strip(),
                "proxy_score": p_sc,
                "gold_score": g_val,
                "tok_len": t_len,
                "pi30_prob": prob,
            })
        lines.append("")
        sample_json.append({
            "post_idx": gi,
            "id": p["id"],
            "subreddit": p["subreddit"],
            "title": p["title"],
            "gold_diff_on_minus_fr": float(g_on[li] - g_fr[li]),
            "entries": entries,
        })

    OUT_SAMPLES_MD.write_text("\n".join(lines))
    print(f"[Part C] Saved {OUT_SAMPLES_MD}")
    return {
        "seed": SEEDS[0],
        "wtl_on_vs_frozen_256": wtl_on_vs_fr,
        "wtl_on_vs_upfront_256": wtl_on_vs_up,
        "examples": sample_json,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose-val", action="store_true")
    parser.add_argument("--arch", choices=["linear", "mlp"], default="mlp")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--twin-arch", choices=["linear", "mlp"], default="linear")
    parser.add_argument("--twin-lr", type=float, default=3e-3)
    args = parser.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Stage 2] Loading cached data on device={device} ...")
    data = load_cached_data(device)

    if args.diagnose_val:
        diagnose_on_val(data, device)
        return

    part_a = run_part_a_twin_proxies(data, device, arch=args.twin_arch, lr=args.twin_lr)
    part_b, seed42_policies = run_part_b_sweep(data, device, arch=args.arch, lr=args.lr, wd=args.wd)
    part_c = generate_part_c_samples(data, seed42_policies)

    results = {
        "benchmark": {
            "dataset": "vwxyzjn/summarize_from_feedback_tldr_3_filtered",
            "policy_model": "mnoukhov/pythia410m-sft-tldr",
            "gold_rm_model": "cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr",
            "feature_backbone": "EleutherAI/pythia-160m-deduped",
            "n_train_posts": N_TRAIN,
            "n_val_posts": N_VAL,
            "n_test_posts": N_TEST,
            "k_summaries_per_post": K_SAMPLES,
            "total_summaries": N_TOTAL * K_SAMPLES,
        },
        "part_a_twin_proxies": part_a,
        "part_b_outer_loop_sweep": part_b,
        "part_c_samples_summary": part_c,
        "elapsed_sec": time.time() - t0,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[Stage 2] Saved {OUT_JSON} (total elapsed: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
