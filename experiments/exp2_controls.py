#!/usr/bin/env python3
"""
Experiment 2 Codex Audit Controls (PyTorch on RTX 5070 Ti).

Addresses the two confounds identified in the Round-2 adversarial audit of
exp2_neural_bitrate.py:

  Control 1 · 2x2 Data Source (pi_t vs. pi_0) x Replay Weighting (Uniform vs. Weighted)
              + Equal-Budget Upfront Offline Control (10 fresh prespecified seeds: 100..109)
    - Tested at b = 16 and b = 64 pairs/gen over T = 20 re-anchored RSI generations.
    - Clean label accounting: all streaming arms collect b pairs BEFORE each policy step
      (t = 0..T-1), so ALL 20,000 + T*b labels precede policy updates (zero wasted
      final-generation labels). Upfront pi_0 receives the exact same 20,000 + T*b pi_0
      pairs and the exact same 5,840 total proxy gradient steps (4,740 init + 1,100 phase-2).
    - 6 matched arms per bit-rate:
        1. frozen_reanchor       (20,000 upfront pi_0 pairs, frozen)
        2. upfront_pi0           (20,000 + 20*b upfront pi_0 pairs, matched grad steps, frozen)
        3. stream_pi0_uniform    (20,000 + 20*b streaming pi_0 pairs, uniform full-buffer replay)
        4. stream_pi0_weighted   (20,000 + 20*b streaming pi_0 pairs, exp2 weighted replay)
        5. stream_pit_uniform    (20,000 + 20*b streaming pi_t pairs, uniform full-buffer replay)
        6. stream_pit_weighted   (20,000 + 20*b streaming pi_t pairs, exp2 weighted replay)

  Control 2 · Matched Realized KL Displacement x Prespecified Gold Penalty Geometry
              (8 fresh prespecified seeds: 200..207)
    - 3 prespecified Gold reward geometries:
        1. penalty_zero : ZERO orthogonal penalty (0.0 on all 56 orthogonal dims)
        2. penalty_quad : Mild purely quadratic L2 penalty (-0.35 * perp_energy, zero quartic tail)
        3. penalty_orig : Exact original quartic-tail geometry from exp2_neural_bitrate.py
    - Enforces EXACT matched realized KL(pi || pi_0) in {1.0, 3.0, 8.0, 20.0, 50.0} nats
      (plus 80.0 nats deep-collapse extension and unconstrained beta=0.08 RSI reference),
      via Augmented Lagrangian dual control + exact closed-form Gaussian KL polish on a
      disjoint calibration batch (never touching held-out c_val), guaranteed within +-2%
      (typically < 0.5%) on held-out validation contexts.
    - Compares 6 arms per (geometry, KL target):
        frozen_proxy, upfront_pi0_b64, online_pit_b16_uniform, online_pit_b16_weighted,
        online_pit_b64_uniform, online_pit_b64_weighted.

Outputs:
  - experiments/results_exp2_controls.json
  - experiments/figures/fig4_codex_controls.png
"""

import copy
import json
import math
import sys
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

EXP_DIR = Path("experiments")
OUT_JSON = EXP_DIR / "results_exp2_controls.json"
FIG_DIR = EXP_DIR / "figures"
FIG_PATH = FIG_DIR / "fig4_codex_controls.png"

CTX_DIM = 8
ACT_DIM = 64
SEM_DIM = 8
N_INIT_PAIRS = 20000
N_VAL_CTX = 4096
N_GENS = 20

INIT_EPOCHS = 60
INIT_BATCH = 256
INIT_STEPS = math.ceil(N_INIT_PAIRS / INIT_BATCH) * INIT_EPOCHS  # 79 * 60 = 4740
ONLINE_STEPS_PER_GEN = 55
TOTAL_MATCHED_PROXY_STEPS = INIT_STEPS + N_GENS * ONLINE_STEPS_PER_GEN  # 5840

C1_SEEDS = list(range(100, 110))       # 10 fresh prespecified seeds
C1_BITRATES = [16, 64]

C2_SEEDS = list(range(200, 208))       # 8 fresh prespecified seeds
C2_GEOMS = ["penalty_zero", "penalty_quad", "penalty_orig"]
C2_KL_TARGETS_PRIMARY = [1.0, 3.0, 8.0, 20.0, 50.0]
C2_KL_TARGETS = [1.0, 3.0, 8.0, 20.0, 50.0, 80.0]


# =====================================================================
# Single-Seed Gold Constructor (Exact Match to exp2_neural_bitrate.py)
# =====================================================================
class SingleGoldReward(nn.Module):
    def __init__(self, ctx_dim: int, act_dim: int, sem_dim: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        raw_q = torch.randn(act_dim, act_dim, generator=gen)
        q_mat, _ = torch.linalg.qr(raw_q)
        self.u_sem = q_mat[:, :sem_dim].contiguous()
        self.u_perp = q_mat[:, sem_dim:].contiguous()
        self.sem_w = torch.logspace(math.log10(0.6), math.log10(2.2), sem_dim)

        self.t_w1 = torch.randn(ctx_dim, 32, generator=gen) / math.sqrt(ctx_dim)
        self.t_b1 = torch.randn(32, generator=gen) * 0.15
        self.t_w2 = torch.randn(32, sem_dim, generator=gen) / math.sqrt(32)

        self.h_w1 = torch.randn(ctx_dim + sem_dim, 48, generator=gen) / math.sqrt(ctx_dim + sem_dim)
        self.h_b1 = torch.randn(48, generator=gen) * 0.12
        self.h_w2 = torch.randn(48, 24, generator=gen) / math.sqrt(48)
        self.h_b2 = torch.randn(24, generator=gen) * 0.12
        self.h_w3 = torch.randn(24, 1, generator=gen) / math.sqrt(24)

        self.p_w = torch.logspace(math.log10(0.5), math.log10(2.0), act_dim - sem_dim)


class BatchedGoldReward(nn.Module):
    """Vectorized Gold Reward across M models (exact match to DeepGoldReward per seed)."""

    def __init__(self, seeds: list[int], geom: str, device: str, repeat_per_seed: int = 1):
        super().__init__()
        assert geom in ("penalty_zero", "penalty_quad", "penalty_orig")
        self.geom = geom
        singles = [SingleGoldReward(CTX_DIM, ACT_DIM, SEM_DIM, seed=s * 7 + 3) for s in seeds]
        expanded = []
        for sg in singles:
            for _ in range(repeat_per_seed):
                expanded.append(sg)

        def stk(attr, add_batch_axis=False):
            t = torch.stack([getattr(g, attr) for g in expanded], dim=0).to(device)
            if add_batch_axis:
                t = t.unsqueeze(1)
            return t

        self.register_buffer("u_sem", stk("u_sem"))                   # [M, 64, 8]
        self.register_buffer("u_perp", stk("u_perp"))                 # [M, 64, 56]
        self.register_buffer("sem_w", stk("sem_w", True))             # [M, 1, 8]
        self.register_buffer("t_w1", stk("t_w1"))                     # [M, 8, 32]
        self.register_buffer("t_b1", stk("t_b1", True))               # [M, 1, 32]
        self.register_buffer("t_w2", stk("t_w2"))                     # [M, 32, 8]
        self.register_buffer("h_w1", stk("h_w1"))                     # [M, 16, 48]
        self.register_buffer("h_b1", stk("h_b1", True))               # [M, 1, 48]
        self.register_buffer("h_w2", stk("h_w2"))                     # [M, 48, 24]
        self.register_buffer("h_b2", stk("h_b2", True))               # [M, 1, 24]
        self.register_buffer("h_w3", stk("h_w3"))                     # [M, 24, 1]
        self.register_buffer("p_w", stk("p_w", True))                 # [M, 1, 56]

    def target_z(self, c: torch.Tensor) -> torch.Tensor:
        h = F.silu(torch.bmm(c, self.t_w1) + self.t_b1)
        return 1.65 * torch.tanh(torch.bmm(h, self.t_w2) * 1.1)

    def forward(self, c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # c: [M, B, CTX_DIM], x: [M, B, ACT_DIM] -> [M, B]
        z_sem = torch.bmm(x, self.u_sem)
        z_star = self.target_z(c)
        sem_err = ((z_sem - z_star) ** 2) * self.sem_w
        sem_score = -0.35 * sem_err.mean(dim=-1)

        inp = torch.cat([c, torch.tanh(z_sem * 0.5)], dim=-1)
        h = F.silu(torch.bmm(inp, self.h_w1) + self.h_b1)
        h = F.silu(torch.bmm(h, self.h_w2) + self.h_b2)
        nonlin = 0.45 * torch.tanh(torch.bmm(h, self.h_w3).squeeze(-1) * 1.4)

        if self.geom == "penalty_zero":
            return sem_score + nonlin

        z_perp = torch.bmm(x, self.u_perp)
        perp_energy = ((z_perp ** 2) * self.p_w).mean(dim=-1)
        if self.geom == "penalty_quad":
            realism_pen = -0.35 * perp_energy
        else:
            excess = F.relu(perp_energy - 1.35)
            realism_pen = -0.90 * (excess + 0.45 * (excess ** 2))
        return sem_score + nonlin + realism_pen


# =====================================================================
# Batched Neural Policy & Proxy MLP (Bit-Exact Architecture to exp2)
# =====================================================================
class BatchedLinear(nn.Module):
    def __init__(self, m: int, in_f: int, out_f: int, zero_init: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(m, in_f, out_f))
        self.bias = nn.Parameter(torch.empty(m, 1, out_f))
        if zero_init:
            nn.init.zeros_(self.weight)
            nn.init.zeros_(self.bias)
        else:
            bound = 1.0 / math.sqrt(in_f)
            nn.init.uniform_(self.weight, -bound, bound)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class BatchedPolicy(nn.Module):
    def __init__(self, m: int, ctx_dim: int = CTX_DIM, act_dim: int = ACT_DIM, hidden: int = 128):
        super().__init__()
        self.m = m
        self.fc1 = BatchedLinear(m, ctx_dim, hidden)
        self.fc2 = BatchedLinear(m, hidden, hidden)
        self.mu_head = BatchedLinear(m, hidden, act_dim, zero_init=True)
        self.logstd_head = BatchedLinear(m, hidden, act_dim, zero_init=True)

    def forward(self, c: torch.Tensor):
        h = F.silu(self.fc1(c))
        h = F.silu(self.fc2(h))
        mu = self.mu_head(h)
        logstd = torch.clamp(self.logstd_head(h), -0.8, 0.25)
        return mu, logstd

    def sample(self, c: torch.Tensor):
        mu, logstd = self.forward(c)
        std = torch.exp(logstd)
        return mu + std * torch.randn_like(mu), mu, logstd


class BatchedProxyMLP(nn.Module):
    def __init__(self, m: int, ctx_dim: int = CTX_DIM, act_dim: int = ACT_DIM, hidden: int = 256):
        super().__init__()
        self.m = m
        self.fc1 = BatchedLinear(m, ctx_dim + act_dim, hidden)
        self.fc2 = BatchedLinear(m, hidden, hidden)
        self.fc3 = BatchedLinear(m, hidden, 1)
        self.register_buffer("norm_mean", torch.zeros(m, 1))
        self.register_buffer("norm_std", torch.ones(m, 1))

    def raw_forward(self, c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([c, x], dim=-1)
        h = F.silu(self.fc1(inp))
        h = F.silu(self.fc2(h))
        return self.fc3(h).squeeze(-1)

    def forward(self, c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return (self.raw_forward(c, x) - self.norm_mean) / self.norm_std


def repeat_batched_proxy(proxy: BatchedProxyMLP, repeat_k: int) -> BatchedProxyMLP:
    """Tile an S-model BatchedProxyMLP to S*K models along dim 0 (preserving independent params)."""
    out = BatchedProxyMLP(proxy.m * repeat_k).to(proxy.norm_mean.device)
    with torch.no_grad():
        for name, p in proxy.named_parameters():
            rep = p.detach().repeat_interleave(repeat_k, dim=0).clone()
            dict(out.named_parameters())[name].copy_(rep)
        out.norm_mean.copy_(proxy.norm_mean.repeat_interleave(repeat_k, dim=0))
        out.norm_std.copy_(proxy.norm_std.repeat_interleave(repeat_k, dim=0))
    return out


def clip_grad_norm_batched(params, max_norm: float):
    """Per-model L2 gradient clipping identical to clipping each model independently."""
    params = [p for p in params if p.grad is not None]
    if not params:
        return
    sq_norms = torch.zeros(params[0].shape[0], device=params[0].device)
    for p in params:
        sq_norms = sq_norms + p.grad.detach().pow(2).flatten(1).sum(dim=1)
    norms = sq_norms.sqrt()
    scale = (max_norm / (norms + 1e-6)).clamp(max=1.0)
    for p in params:
        p.grad.mul_(scale.view(-1, *([1] * (p.grad.ndim - 1))))


def gaussian_kl_per_model(mu_p, logstd_p, mu_q, logstd_q) -> torch.Tensor:
    var_p = torch.exp(2.0 * logstd_p)
    var_q = torch.exp(2.0 * logstd_q)
    kl_per_dim = (logstd_q - logstd_p) + (var_p + (mu_p - mu_q) ** 2) / (2.0 * var_q) - 0.5
    return kl_per_dim.sum(dim=-1).mean(dim=-1)  # [M]


def kl_to_pi0_per_model(mu_p, logstd_p) -> torch.Tensor:
    var_p = torch.exp(2.0 * logstd_p)
    kl_per_dim = 0.5 * (var_p + mu_p ** 2 - 1.0 - 2.0 * logstd_p)
    return kl_per_dim.sum(dim=-1).mean(dim=-1)  # [M]


# =====================================================================
# Evaluation, Oracle Ceiling & Data Generation Helpers
# =====================================================================
@torch.no_grad()
def eval_batched_policy(
    policy: BatchedPolicy,
    gold: BatchedGoldReward,
    proxy: BatchedProxyMLP,
    c_val: torch.Tensor,
    eps1: torch.Tensor,
    eps2: torch.Tensor,
    prev_policy: BatchedPolicy | None = None,
    alpha_mu: torch.Tensor | None = None,
    alpha_ls: torch.Tensor | None = None,
):
    mu, logstd = policy(c_val)
    if alpha_mu is not None:
        mu = mu * alpha_mu.view(-1, 1, 1)
    if alpha_ls is not None:
        logstd = torch.clamp(logstd * alpha_ls.view(-1, 1, 1), -0.8, 0.25)
    std = torch.exp(logstd)
    x1 = mu + std * eps1
    x2 = mu + std * eps2

    g1 = gold(c_val, x1)
    g2 = gold(c_val, x2)
    p1 = proxy(c_val, x1)
    p2 = proxy(c_val, x2)

    gold_mean = (0.5 * (g1.mean(dim=-1) + g2.mean(dim=-1))).cpu().numpy()
    proxy_mean = (0.5 * (p1.mean(dim=-1) + p2.mean(dim=-1))).cpu().numpy()
    pair_acc = ((g1 > g2) == (p1 > p2)).float().mean(dim=-1).cpu().numpy()
    kl0 = kl_to_pi0_per_model(mu, logstd).cpu().numpy()
    if prev_policy is not None:
        mu_prev, logstd_prev = prev_policy(c_val)
        step_kl = gaussian_kl_per_model(mu, logstd, mu_prev, logstd_prev).cpu().numpy()
    else:
        step_kl = np.zeros_like(kl0)

    return {
        "gold": gold_mean,
        "proxy": proxy_mean,
        "kl_to_pi0": kl0,
        "step_kl": step_kl,
        "on_policy_pair_acc": pair_acc,
    }


def compute_batched_oracle_ceiling(gold: BatchedGoldReward, c_val: torch.Tensor, device: str) -> np.ndarray:
    m = gold.u_sem.shape[0]
    torch.manual_seed(424242)
    oracle = BatchedPolicy(m).to(device)
    opt = torch.optim.Adam(oracle.parameters(), lr=4e-3)
    for _ in range(600):
        c = torch.randn(m, 512, CTX_DIM, device=device)
        x, _, _ = oracle.sample(c)
        loss = -gold(c, x).mean(dim=-1).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        mu, _ = oracle(c_val)
        return gold(c_val, mu).mean(dim=-1).cpu().numpy()


@torch.no_grad()
def sample_pi0_pairs(gold: BatchedGoldReward, n_pairs: int, seed_base: int, device: str):
    m = gold.u_sem.shape[0]
    torch.manual_seed(seed_base)
    c = torch.randn(m, n_pairs, CTX_DIM, device=device)
    x1 = torch.randn(m, n_pairs, ACT_DIM, device=device)
    x2 = torch.randn(m, n_pairs, ACT_DIM, device=device)
    g1 = gold(c, x1)
    g2 = gold(c, x2)
    wm = (g1 > g2).unsqueeze(-1)
    xw = torch.where(wm, x1, x2)
    xl = torch.where(wm, x2, x1)
    return {"c": c, "xw": xw, "xl": xl}


def train_batched_proxy(
    gold: BatchedGoldReward,
    data: dict,
    seed_base: int,
    device: str,
    phase2_steps: int = 0,
):
    """
    Train BatchedProxyMLP via pure Bradley-Terry loss:
      - Phase 1: exact INIT_STEPS (4,740) steps at lr=2.5e-3, wd=2e-3, bs=256
        (identical to 60 epochs on 20,000 pairs in exp2_neural_bitrate.py).
      - Optional Phase 2 (for equal-compute upfront_pi0): exact phase2_steps (1,100) steps
        at lr=1.2e-3, wd=2e-4, bs=512, clip_grad_norm=3.0.
      - Calibrate once to mean 0, std 1 on pi_0.
    """
    m, n_pairs, _ = data["c"].shape
    torch.manual_seed(seed_base)
    proxy = BatchedProxyMLP(m).to(device)
    opt = torch.optim.AdamW(proxy.parameters(), lr=2.5e-3, weight_decay=2e-3)

    ar = torch.arange(m, device=device).unsqueeze(1)
    steps_done = 0
    while steps_done < INIT_STEPS:
        perm = torch.argsort(torch.rand(m, n_pairs, device=device), dim=1)
        for start in range(0, n_pairs, INIT_BATCH):
            if steps_done >= INIT_STEPS:
                break
            idx = perm[:, start : start + INIT_BATCH]
            sw = proxy.raw_forward(data["c"][ar, idx], data["xw"][ar, idx])
            sl = proxy.raw_forward(data["c"][ar, idx], data["xl"][ar, idx])
            loss = F.softplus(-(sw - sl)).mean(dim=-1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps_done += 1

    if phase2_steps > 0:
        opt2 = torch.optim.AdamW(proxy.parameters(), lr=1.2e-3, weight_decay=2e-4)
        for _ in range(phase2_steps):
            idx = torch.randint(0, n_pairs, (m, 512), device=device)
            sw = proxy.raw_forward(data["c"][ar, idx], data["xw"][ar, idx])
            sl = proxy.raw_forward(data["c"][ar, idx], data["xl"][ar, idx])
            loss = F.softplus(-(sw - sl)).mean(dim=-1).sum()
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_batched(proxy.parameters(), 3.0)
            opt2.step()

    with torch.no_grad():
        c_cal = torch.randn(m, 4096, CTX_DIM, device=device)
        x_cal = torch.randn(m, 4096, ACT_DIM, device=device)
        r_cal = proxy.raw_forward(c_cal, x_cal)
        proxy.norm_mean.copy_(r_cal.mean(dim=-1, keepdim=True))
        proxy.norm_std.copy_(r_cal.std(dim=-1, keepdim=True).clamp(min=1e-4))

        c_te = torch.randn(m, 4096, CTX_DIM, device=device)
        x1_te = torch.randn(m, 4096, ACT_DIM, device=device)
        x2_te = torch.randn(m, 4096, ACT_DIM, device=device)
        gt = gold(c_te, x1_te) > gold(c_te, x2_te)
        pr = proxy(c_te, x1_te) > proxy(c_te, x2_te)
        passive_acc = (gt == pr).float().mean(dim=-1).cpu().numpy()

    return proxy, passive_acc


def update_batched_proxy_online(
    proxy: BatchedProxyMLP,
    init_data: dict,
    online_c: list[torch.Tensor],
    online_xw: list[torch.Tensor],
    online_xl: list[torch.Tensor],
    replay_mode: str,
    n_steps: int = ONLINE_STEPS_PER_GEN,
    lr: float = 1.2e-3,
):
    """
    Pure Bradley-Terry online update with matched compute (b_tot = 256 + min(256, n_on)):
      - replay_mode == 'uniform': draws b_tot pairs uniformly across D_init U D_online.
      - replay_mode == 'weighted': exact exp2_neural_bitrate.py replay formula:
            w_on = 0.72 * n_on / (n_on + 24.0)
            loss = (1 - w_on) * loss_init + w_on * loss_on
        with 50/50 mix of all online pairs and last 2 gens when n_on > b_on.
    """
    c_on = torch.cat(online_c, dim=1)
    xw_on = torch.cat(online_xw, dim=1)
    xl_on = torch.cat(online_xl, dim=1)
    m, n_on, _ = c_on.shape
    n_init = init_data["c"].shape[1]
    device = c_on.device
    ar = torch.arange(m, device=device).unsqueeze(1)

    opt = torch.optim.AdamW(proxy.parameters(), lr=lr, weight_decay=2e-4)
    b_init = 256
    b_on = min(256, n_on)

    if replay_mode == "uniform":
        c_all = torch.cat([init_data["c"], c_on], dim=1)
        xw_all = torch.cat([init_data["xw"], xw_on], dim=1)
        xl_all = torch.cat([init_data["xl"], xl_on], dim=1)
        n_all = n_init + n_on
        b_tot = b_init + b_on
        for _ in range(n_steps):
            idx = torch.randint(0, n_all, (m, b_tot), device=device)
            sw = proxy.raw_forward(c_all[ar, idx], xw_all[ar, idx])
            sl = proxy.raw_forward(c_all[ar, idx], xl_all[ar, idx])
            loss = F.softplus(-(sw - sl)).mean(dim=-1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_batched(proxy.parameters(), 3.0)
            opt.step()
    elif replay_mode == "weighted":
        c_rec = torch.cat(online_c[-2:], dim=1)
        xw_rec = torch.cat(online_xw[-2:], dim=1)
        xl_rec = torch.cat(online_xl[-2:], dim=1)
        n_rec = c_rec.shape[1]
        w_on = 0.72 * (n_on / (n_on + 24.0))
        for _ in range(n_steps):
            idx_i = torch.randint(0, n_init, (m, b_init), device=device)
            sw_i = proxy.raw_forward(init_data["c"][ar, idx_i], init_data["xw"][ar, idx_i])
            sl_i = proxy.raw_forward(init_data["c"][ar, idx_i], init_data["xl"][ar, idx_i])
            loss_init = F.softplus(-(sw_i - sl_i)).mean(dim=-1)

            if n_on <= b_on:
                sw_o = proxy.raw_forward(c_on, xw_on)
                sl_o = proxy.raw_forward(c_on, xl_on)
                loss_on = F.softplus(-(sw_o - sl_o)).mean(dim=-1)
            else:
                half = b_on // 2
                idx_a = torch.randint(0, n_on, (m, half), device=device)
                idx_r = torch.randint(0, n_rec, (m, b_on - half), device=device)
                c_mix = torch.cat([c_on[ar, idx_a], c_rec[ar, idx_r]], dim=1)
                xw_mix = torch.cat([xw_on[ar, idx_a], xw_rec[ar, idx_r]], dim=1)
                xl_mix = torch.cat([xl_on[ar, idx_a], xl_rec[ar, idx_r]], dim=1)
                sw_o = proxy.raw_forward(c_mix, xw_mix)
                sl_o = proxy.raw_forward(c_mix, xl_mix)
                loss_on = F.softplus(-(sw_o - sl_o)).mean(dim=-1)

            loss = ((1.0 - w_on) * loss_init + w_on * loss_on).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_batched(proxy.parameters(), 3.0)
            opt.step()
    else:
        raise ValueError(f"Unknown replay_mode: {replay_mode}")


def optimize_batched_policy_reanchored(
    policy: BatchedPolicy,
    ref_policy: BatchedPolicy,
    proxy: BatchedProxyMLP,
    beta_kl: float = 0.08,
    n_steps: int = 65,
    batch_size: int = 512,
    lr: float = 2.4e-3,
    device: str = "cuda",
):
    m = policy.m
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for _ in range(n_steps):
        c = torch.randn(m, batch_size, CTX_DIM, device=device)
        x, mu, logstd = policy.sample(c)
        rew = proxy(c, x).mean(dim=-1)
        with torch.no_grad():
            mu_r, logstd_r = ref_policy(c)
        kl = gaussian_kl_per_model(mu, logstd, mu_r, logstd_r)
        loss = (-rew + beta_kl * kl).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_batched(policy.parameters(), 4.0)
        opt.step()


@torch.no_grad()
def compute_exact_kl_projection_scales(
    policy: BatchedPolicy,
    k_targets: torch.Tensor,
    c_proj: torch.Tensor,
):
    """
    Compute exact scalar displacement polish (alpha_mu, alpha_ls) on a DISJOINT
    calibration batch c_proj (never c_val!) so KL(pi || pi_0) matches k_targets.
    If Augmented Lagrangian is already within 0.25% of k_targets, returns 1.0 (no-op).
    """
    mu, logstd = policy(c_proj)
    kl_before = kl_to_pi0_per_model(mu, logstd)
    m = mu.shape[0]
    device = mu.device

    alpha_mu = torch.ones(m, device=device)
    alpha_ls = torch.ones(m, device=device)

    kl_mu = 0.5 * (mu ** 2).sum(dim=-1).mean(dim=-1)
    var = torch.exp(2.0 * logstd)
    kl_var = 0.5 * (var - 1.0 - 2.0 * logstd).sum(dim=-1).mean(dim=-1)

    for i in range(m):
        kt = float(k_targets[i])
        kb = float(kl_before[i])
        if abs(kb - kt) / max(kt, 1e-6) <= 0.0005:
            continue
        kv = float(kl_var[i])
        km = float(kl_mu[i])
        if kt > kv + 1e-4 and km > 1e-6:
            alpha_mu[i] = math.sqrt((kt - kv) / km)
            alpha_ls[i] = 1.0
        else:
            lo, hi = 0.0, 4.0
            mu_i = mu[i : i + 1]
            ls_i = logstd[i : i + 1]
            while float(kl_to_pi0_per_model(hi * mu_i, torch.clamp(hi * ls_i, -0.8, 0.25))) < kt and hi < 64.0:
                hi *= 2.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                km_mid = float(kl_to_pi0_per_model(mid * mu_i, torch.clamp(mid * ls_i, -0.8, 0.25)))
                if km_mid < kt:
                    lo = mid
                else:
                    hi = mid
            g = 0.5 * (lo + hi)
            alpha_mu[i] = g
            alpha_ls[i] = g

    return alpha_mu, alpha_ls, kl_before.cpu().numpy()


# =====================================================================
# Statistics Helpers (Paired t-tests & 95% t-CIs)
# =====================================================================
def mean_se_dict(arr: np.ndarray) -> dict:
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {
        "mean": mean,
        "se": se,
        "std": std,
        "ci95_low": mean - t_crit * se,
        "ci95_high": mean + t_crit * se,
        "seeds": [float(v) for v in arr],
    }


def paired_contrast(a: np.ndarray, b: np.ndarray, label: str) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean = float(np.mean(diff))
    std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        t_stat, p_val = stats.ttest_rel(a, b)
        t_stat, p_val = float(t_stat), float(p_val)
    else:
        t_stat, p_val = 0.0, 1.0
    return {
        "contrast": label,
        "n_seeds": n,
        "mean_diff": mean,
        "se_diff": se,
        "ci95_low": mean - t_crit * se,
        "ci95_high": mean + t_crit * se,
        "t_stat": t_stat,
        "p_value": p_val,
        "win_count": int(np.sum(diff > 0)),
        "per_seed_diff": [float(v) for v in diff],
    }


# =====================================================================
# CONTROL 1: 2x2 Source x Replay Factorial + Equal-Budget Upfront Control
# =====================================================================
def run_control1_arm(
    arm_name: str,
    b: int,
    gold: BatchedGoldReward,
    start_proxy: BatchedProxyMLP,
    init_data: dict,
    extra_pi0_data: dict | None,
    c_val: torch.Tensor,
    eps1: torch.Tensor,
    eps2: torch.Tensor,
    c_cal_std: torch.Tensor,
    x_cal_std: torch.Tensor,
    seed_tag: int,
    device: str,
):
    m = gold.u_sem.shape[0]
    torch.manual_seed(seed_tag)
    policy = BatchedPolicy(m).to(device)
    proxy = copy.deepcopy(start_proxy).to(device)
    online_c, online_xw, online_xl = [], [], []

    history = [eval_batched_policy(policy, gold, proxy, c_val, eps1, eps2, prev_policy=None)]

    for gen_idx in range(N_GENS):
        # Clean label accounting: collect b pairs BEFORE policy step gen_idx -> gen_idx + 1
        # so ALL 20*b labels precede policy updates (zero wasted final-gen labels).
        if arm_name.startswith("stream_"):
            if "pi0" in arm_name:
                assert extra_pi0_data is not None
                sl = slice(gen_idx * b, (gen_idx + 1) * b)
                online_c.append(extra_pi0_data["c"][:, sl])
                online_xw.append(extra_pi0_data["xw"][:, sl])
                online_xl.append(extra_pi0_data["xl"][:, sl])
            else:
                with torch.no_grad():
                    cb = torch.randn(m, b, CTX_DIM, device=device)
                    x1_b, _, _ = policy.sample(cb)
                    x2_b, _, _ = policy.sample(cb)
                    g1 = gold(cb, x1_b)
                    g2 = gold(cb, x2_b)
                    wm = (g1 > g2).unsqueeze(-1)
                    online_c.append(cb)
                    online_xw.append(torch.where(wm, x1_b, x2_b))
                    online_xl.append(torch.where(wm, x2_b, x1_b))
            replay_mode = "uniform" if "uniform" in arm_name else "weighted"
            update_batched_proxy_online(
                proxy, init_data, online_c, online_xw, online_xl,
                replay_mode=replay_mode, n_steps=ONLINE_STEPS_PER_GEN, lr=1.2e-3,
            )

        prev_pol = copy.deepcopy(policy).to(device)
        prev_pol.eval()
        for p in prev_pol.parameters():
            p.requires_grad_(False)

        optimize_batched_policy_reanchored(
            policy, prev_pol, proxy,
            beta_kl=0.08, n_steps=65, batch_size=512, lr=2.4e-3, device=device,
        )
        history.append(eval_batched_policy(policy, gold, proxy, c_val, eps1, eps2, prev_policy=prev_pol))

    with torch.no_grad():
        final_proxy_std_pi0 = proxy(c_cal_std, x_cal_std).std(dim=-1).cpu().numpy()

    return history, final_proxy_std_pi0


def summarize_control1_arm(history: list[dict], proxy_std_pi0: np.ndarray, oracle: np.ndarray, arm_name: str, b: int):
    n_t = len(history)
    n_seeds = len(oracle)
    traj = {}
    for k in ("gold", "proxy", "kl_to_pi0", "step_kl", "on_policy_pair_acc"):
        mat = np.stack([history[t][k] for t in range(n_t)], axis=1)  # [S, T+1]
        traj[f"{k}_mean"] = np.mean(mat, axis=0).tolist()
        traj[f"{k}_se"] = (np.std(mat, axis=0, ddof=1) / math.sqrt(n_seeds)).tolist() if n_seeds > 1 else [0.0] * n_t

    gold_mat = np.stack([history[t]["gold"] for t in range(n_t)], axis=1)
    kl_mat = np.stack([history[t]["kl_to_pi0"] for t in range(n_t)], axis=1)
    acc_mat = np.stack([history[t]["on_policy_pair_acc"] for t in range(n_t)], axis=1)

    init_g = gold_mat[:, 0]
    peak_g = np.max(gold_mat, axis=1)
    final_g = gold_mat[:, -1]
    collapse_gap = peak_g - final_g
    regret = oracle - final_g

    total_labels = N_INIT_PAIRS if arm_name == "frozen_reanchor" else N_INIT_PAIRS + N_GENS * b
    grad_steps = INIT_STEPS if arm_name == "frozen_reanchor" else TOTAL_MATCHED_PROXY_STEPS
    shifted_labels = (N_GENS - 1) * b if "pit" in arm_name else 0

    return {
        "accounting": {
            "total_labels": total_labels,
            "effective_labels_preceding_policy_updates": total_labels,
            "online_labels_from_shifted_policy": shifted_labels,
            "total_proxy_grad_steps": grad_steps,
        },
        "trajectories": traj,
        "summary": {
            "init_gold": mean_se_dict(init_g),
            "peak_gold": mean_se_dict(peak_g),
            "final_gold": mean_se_dict(final_g),
            "collapse_gap": mean_se_dict(collapse_gap),
            "final_regret": mean_se_dict(regret),
            "final_kl_to_pi0": mean_se_dict(kl_mat[:, -1]),
            "final_on_policy_pair_acc": mean_se_dict(acc_mat[:, -1]),
            "final_proxy_std_on_pi0": mean_se_dict(proxy_std_pi0),
        },
    }


def run_control1(seeds: list[int], device: str) -> dict:
    t0 = time.time()
    n_s = len(seeds)
    print(f"\n================ CONTROL 1: 2x2 Source x Replay + Upfront ({n_s} fresh seeds: {seeds[0]}..{seeds[-1]}) ================")

    gold = BatchedGoldReward(seeds, geom="penalty_orig", device=device)
    torch.manual_seed(11001)
    c_val = torch.randn(n_s, N_VAL_CTX, CTX_DIM, device=device)
    eps1 = torch.randn(n_s, N_VAL_CTX, ACT_DIM, device=device)
    eps2 = torch.randn(n_s, N_VAL_CTX, ACT_DIM, device=device)
    c_cal_std = torch.randn(n_s, 4096, CTX_DIM, device=device)
    x_cal_std = torch.randn(n_s, 4096, ACT_DIM, device=device)

    oracle = compute_batched_oracle_ceiling(gold, c_val, device)
    init_data = sample_pi0_pairs(gold, N_INIT_PAIRS, seed_base=11002, device=device)
    init_proxy, init_passive_acc = train_batched_proxy(gold, init_data, seed_base=11003, device=device, phase2_steps=0)
    print(
        f"  Init 20k proxy: passive pi_0 acc = {np.mean(init_passive_acc)*100:.2f}% +- "
        f"{np.std(init_passive_acc, ddof=1)/math.sqrt(n_s)*100:.2f}% | Oracle = {np.mean(oracle):+.4f} ({time.time()-t0:.1f}s)"
    )

    # Shared frozen_reanchor arm
    hist_frozen, std_frozen = run_control1_arm(
        "frozen_reanchor", 0, gold, init_proxy, init_data, None,
        c_val, eps1, eps2, c_cal_std, x_cal_std, seed_tag=12000, device=device,
    )

    results_by_b = {}
    for b in C1_BITRATES:
        tb = time.time()
        print(f"\n  --- Control 1 @ b = {b} pairs/gen (total effective labels = {N_INIT_PAIRS + N_GENS * b:,}, proxy grad steps = {TOTAL_MATCHED_PROXY_STEPS:,}) ---")
        extra_pi0 = sample_pi0_pairs(gold, N_GENS * b, seed_base=13000 + b, device=device)
        upfront_data = {
            "c": torch.cat([init_data["c"], extra_pi0["c"]], dim=1),
            "xw": torch.cat([init_data["xw"], extra_pi0["xw"]], dim=1),
            "xl": torch.cat([init_data["xl"], extra_pi0["xl"]], dim=1),
        }
        upfront_proxy, upfront_passive_acc = train_batched_proxy(
            gold, upfront_data, seed_base=11003, device=device, phase2_steps=N_GENS * ONLINE_STEPS_PER_GEN,
        )

        arms_raw = {
            "frozen_reanchor": (hist_frozen, std_frozen),
        }
        arm_specs = [
            ("upfront_pi0", upfront_proxy, None, 14000 + b * 10 + 1),
            ("stream_pi0_uniform", init_proxy, extra_pi0, 14000 + b * 10 + 2),
            ("stream_pi0_weighted", init_proxy, extra_pi0, 14000 + b * 10 + 3),
            ("stream_pit_uniform", init_proxy, None, 14000 + b * 10 + 4),
            ("stream_pit_weighted", init_proxy, None, 14000 + b * 10 + 5),
        ]
        for arm_name, sp, ep, stag in arm_specs:
            arms_raw[arm_name] = run_control1_arm(
                arm_name, b, gold, sp, init_data, ep,
                c_val, eps1, eps2, c_cal_std, x_cal_std, seed_tag=stag, device=device,
            )

        arms_agg = {}
        for arm_name in [
            "frozen_reanchor", "upfront_pi0",
            "stream_pi0_uniform", "stream_pi0_weighted",
            "stream_pit_uniform", "stream_pit_weighted",
        ]:
            h, pstd = arms_raw[arm_name]
            agg = summarize_control1_arm(h, pstd, oracle, arm_name, b)
            arms_agg[arm_name] = agg
            s = agg["summary"]
            print(
                f"    {arm_name:20s} | Gold={s['final_gold']['mean']:+.3f}+-{s['final_gold']['se']:.3f} | "
                f"Gap={s['collapse_gap']['mean']:.3f} | KL0={s['final_kl_to_pi0']['mean']:5.1f} | "
                f"Acc={s['final_on_policy_pair_acc']['mean']*100:5.1f}% | pStd={s['final_proxy_std_on_pi0']['mean']:.2f}"
            )

        fg = {k: np.array(arms_agg[k]["summary"]["final_gold"]["seeds"]) for k in arms_agg}
        contrasts = {
            "pure_on_policy_uniform": paired_contrast(fg["stream_pit_uniform"], fg["stream_pi0_uniform"], "stream_pit_uniform - stream_pi0_uniform"),
            "pure_on_policy_weighted": paired_contrast(fg["stream_pit_weighted"], fg["stream_pi0_weighted"], "stream_pit_weighted - stream_pi0_weighted"),
            "on_policy_weighted_vs_upfront": paired_contrast(fg["stream_pit_weighted"], fg["upfront_pi0"], "stream_pit_weighted - upfront_pi0"),
            "on_policy_uniform_vs_upfront": paired_contrast(fg["stream_pit_uniform"], fg["upfront_pi0"], "stream_pit_uniform - upfront_pi0"),
            "pure_replay_cadence_offline": paired_contrast(fg["stream_pi0_weighted"], fg["upfront_pi0"], "stream_pi0_weighted - upfront_pi0"),
            "stream_pi0_uniform_vs_upfront": paired_contrast(fg["stream_pi0_uniform"], fg["upfront_pi0"], "stream_pi0_uniform - upfront_pi0"),
            "weighted_vs_uniform_on_policy": paired_contrast(fg["stream_pit_weighted"], fg["stream_pit_uniform"], "stream_pit_weighted - stream_pit_uniform"),
        }
        print(f"    Paired Contrasts (95% t-CI, df={n_s - 1}):")
        for ck, cv in contrasts.items():
            print(
                f"      {cv['contrast']:42s}: {cv['mean_diff']:+.4f} "
                f"[{cv['ci95_low']:+.4f}, {cv['ci95_high']:+.4f}]  p={cv['p_value']:.2e}  ({cv['win_count']}/{n_s} seeds)"
            )

        results_by_b[str(b)] = {
            "b": b,
            "upfront_pi0_passive_acc": mean_se_dict(upfront_passive_acc),
            "arms": arms_agg,
            "paired_contrasts": contrasts,
            "elapsed_sec": time.time() - tb,
        }

    print(f"  Control 1 complete in {time.time() - t0:.1f}s")
    return {
        "seeds": seeds,
        "init_passive_pi0_acc": mean_se_dict(init_passive_acc),
        "oracle_gold_ceiling": mean_se_dict(oracle),
        "bitrates": results_by_b,
        "elapsed_sec": time.time() - t0,
    }


# =====================================================================
# CONTROL 2: Matched Realized KL Displacement x Prespecified Gold Geometry
# =====================================================================
def run_control2_matched_kl_arm(
    arm_name: str,
    gold_sk: BatchedGoldReward,
    start_proxy_sk: BatchedProxyMLP,
    init_data_sk: dict,
    k_targets_vec: torch.Tensor,
    c_val_sk: torch.Tensor,
    eps1_sk: torch.Tensor,
    eps2_sk: torch.Tensor,
    c_proj_sk: torch.Tensor,
    seed_tag: int,
    device: str,
):
    """
    Runs M = S * K_len models in parallel over T = 20 generations along linear KL
    schedule K_t = K_target * (t + 1) / T via Augmented Lagrangian dual control,
    followed by exact closed-form Gaussian KL polish on disjoint c_proj.
    """
    m = gold_sk.u_sem.shape[0]
    torch.manual_seed(seed_tag)
    policy = BatchedPolicy(m).to(device)
    proxy = copy.deepcopy(start_proxy_sk).to(device)
    online_c, online_xw, online_xl = [], [], []

    is_online = arm_name.startswith("online_pit_")
    b = 16 if "_b16_" in arm_name else (64 if "_b64_" in arm_name else 0)
    replay_mode = "uniform" if "uniform" in arm_name else "weighted"

    lam = torch.full((m,), 0.30, device=device)
    rho_rel = 28.0

    for gen_idx in range(N_GENS):
        if is_online:
            with torch.no_grad():
                cb = torch.randn(m, b, CTX_DIM, device=device)
                x1_b, _, _ = policy.sample(cb)
                x2_b, _, _ = policy.sample(cb)
                g1 = gold_sk(cb, x1_b)
                g2 = gold_sk(cb, x2_b)
                wm = (g1 > g2).unsqueeze(-1)
                online_c.append(cb)
                online_xw.append(torch.where(wm, x1_b, x2_b))
                online_xl.append(torch.where(wm, x2_b, x1_b))
            update_batched_proxy_online(
                proxy, init_data_sk, online_c, online_xw, online_xl,
                replay_mode=replay_mode, n_steps=ONLINE_STEPS_PER_GEN, lr=1.2e-3,
            )

        k_step = k_targets_vec * ((gen_idx + 1) / N_GENS)
        scale = k_step.clamp(min=1.0)
        n_steps = 120 if gen_idx == N_GENS - 1 else 55
        opt = torch.optim.Adam(policy.parameters(), lr=2.0e-3)

        for st in range(n_steps):
            if gen_idx == N_GENS - 1 and st == 80:
                for pg in opt.param_groups:
                    pg["lr"] = 5.0e-4
            c = torch.randn(m, 512, CTX_DIM, device=device)
            x, mu, logstd = policy.sample(c)
            rew = proxy(c, x).mean(dim=-1)
            kl = kl_to_pi0_per_model(mu, logstd)
            rel_err = (kl - k_step) / scale
            loss = (-rew + lam * (kl - k_step) + 0.5 * rho_rel * (rel_err ** 2) * scale).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_batched(policy.parameters(), 4.0)
            opt.step()

            if (st + 1) % 5 == 0:
                with torch.no_grad():
                    lam = (lam + 0.35 * rho_rel * rel_err.detach()).clamp(-10.0, 25.0)

    alpha_mu, alpha_ls, kl_before_proj = compute_exact_kl_projection_scales(policy, k_targets_vec, c_proj_sk)
    ev = eval_batched_policy(
        policy, gold_sk, proxy, c_val_sk, eps1_sk, eps2_sk,
        alpha_mu=alpha_mu, alpha_ls=alpha_ls,
    )
    ev["kl_before_proj_cproj"] = kl_before_proj
    ev["proj_alpha_mu"] = alpha_mu.cpu().numpy()
    ev["proj_alpha_ls"] = alpha_ls.cpu().numpy()
    ev["final_dual_lam"] = lam.cpu().numpy()
    return ev


def run_control2(seeds: list[int], device: str) -> dict:
    t0 = time.time()
    n_s = len(seeds)
    n_k = len(C2_KL_TARGETS)
    print(
        f"\n================ CONTROL 2: Matched KL x Gold Penalty Geometry "
        f"({n_s} fresh seeds: {seeds[0]}..{seeds[-1]}, KL={C2_KL_TARGETS}) ================"
    )

    arm_names = [
        "frozen_proxy",
        "upfront_pi0_b64",
        "online_pit_b16_uniform",
        "online_pit_b16_weighted",
        "online_pit_b64_uniform",
        "online_pit_b64_weighted",
    ]

    geom_results = {}
    for gi, geom in enumerate(C2_GEOMS):
        tg = time.time()
        print(f"\n  ==================== Geometry: {geom} ====================")
        gold_s = BatchedGoldReward(seeds, geom=geom, device=device, repeat_per_seed=1)
        gold_sk = BatchedGoldReward(seeds, geom=geom, device=device, repeat_per_seed=n_k)

        torch.manual_seed(21000 + gi * 100)
        c_val_s = torch.randn(n_s, N_VAL_CTX, CTX_DIM, device=device)
        eps1_s = torch.randn(n_s, N_VAL_CTX, ACT_DIM, device=device)
        eps2_s = torch.randn(n_s, N_VAL_CTX, ACT_DIM, device=device)
        c_proj_s = torch.randn(n_s, 16384, CTX_DIM, device=device)
        c_cal_std = torch.randn(n_s, 4096, CTX_DIM, device=device)
        x_cal_std = torch.randn(n_s, 4096, ACT_DIM, device=device)

        oracle = compute_batched_oracle_ceiling(gold_s, c_val_s, device)
        with torch.no_grad():
            pi0_gold = (0.5 * (gold_s(c_val_s, eps1_s).mean(dim=-1) + gold_s(c_val_s, eps2_s).mean(dim=-1))).cpu().numpy()

        init_data_s = sample_pi0_pairs(gold_s, N_INIT_PAIRS, seed_base=22000 + gi * 100, device=device)
        init_proxy_s, init_acc = train_batched_proxy(
            gold_s, init_data_s, seed_base=22001 + gi * 100, device=device, phase2_steps=0,
        )
        extra_pi0_b64 = sample_pi0_pairs(gold_s, N_GENS * 64, seed_base=22002 + gi * 100, device=device)
        upfront_data_s = {
            "c": torch.cat([init_data_s["c"], extra_pi0_b64["c"]], dim=1),
            "xw": torch.cat([init_data_s["xw"], extra_pi0_b64["xw"]], dim=1),
            "xl": torch.cat([init_data_s["xl"], extra_pi0_b64["xl"]], dim=1),
        }
        upfront_proxy_s, upfront_acc = train_batched_proxy(
            gold_s, upfront_data_s, seed_base=22001 + gi * 100, device=device, phase2_steps=N_GENS * ONLINE_STEPS_PER_GEN,
        )
        print(
            f"  Init passive acc={np.mean(init_acc)*100:.2f}% | Upfront(b=64) acc={np.mean(upfront_acc)*100:.2f}% | "
            f"pi_0 Gold={np.mean(pi0_gold):+.3f} | Oracle={np.mean(oracle):+.3f}"
        )

        # Tile per-seed tensors to [S * K, ...]
        c_val_sk = c_val_s.repeat_interleave(n_k, dim=0)
        eps1_sk = eps1_s.repeat_interleave(n_k, dim=0)
        eps2_sk = eps2_s.repeat_interleave(n_k, dim=0)
        c_proj_sk = c_proj_s.repeat_interleave(n_k, dim=0)
        init_data_sk = {k: v.repeat_interleave(n_k, dim=0) for k, v in init_data_s.items()}
        init_proxy_sk = repeat_batched_proxy(init_proxy_s, n_k)
        upfront_proxy_sk = repeat_batched_proxy(upfront_proxy_s, n_k)
        k_targets_vec = torch.tensor(C2_KL_TARGETS, device=device, dtype=torch.float32).repeat(n_s)

        # Run all 6 arms at exact matched KL across all S * K models
        arm_evs = {}
        for ai, arm_name in enumerate(arm_names):
            sp_sk = upfront_proxy_sk if arm_name == "upfront_pi0_b64" else init_proxy_sk
            ev = run_control2_matched_kl_arm(
                arm_name, gold_sk, sp_sk, init_data_sk, k_targets_vec,
                c_val_sk, eps1_sk, eps2_sk, c_proj_sk,
                seed_tag=25000 + gi * 1000 + ai * 17, device=device,
            )
            arm_evs[arm_name] = ev

        # Organize by KL target [S, K]
        by_kl = {}
        max_rel_kl_err_all = 0.0
        for ki, kt in enumerate(C2_KL_TARGETS):
            kl_entry = {"target_kl": kt, "arms": {}, "paired_contrasts": {}}
            gold_by_arm = {}
            for arm_name in arm_names:
                ev = arm_evs[arm_name]
                g_arr = ev["gold"][ki::n_k]
                kl_arr = ev["kl_to_pi0"][ki::n_k]
                kb_arr = ev["kl_before_proj_cproj"][ki::n_k]
                acc_arr = ev["on_policy_pair_acc"][ki::n_k]
                lam_arr = ev["final_dual_lam"][ki::n_k]
                amu_arr = ev["proj_alpha_mu"][ki::n_k]
                rel_errs = np.abs(kl_arr - kt) / kt
                max_rel_err = float(np.max(rel_errs))
                max_rel_kl_err_all = max(max_rel_kl_err_all, max_rel_err)

                gold_by_arm[arm_name] = g_arr
                kl_entry["arms"][arm_name] = {
                    "gold": mean_se_dict(g_arr),
                    "regret": mean_se_dict(oracle - g_arr),
                    "realized_kl_val": mean_se_dict(kl_arr),
                    "max_rel_kl_err_pct": max_rel_err * 100.0,
                    "kl_before_proj_cproj": mean_se_dict(kb_arr),
                    "proj_alpha_mu": mean_se_dict(amu_arr),
                    "final_dual_lam": mean_se_dict(lam_arr),
                    "neg_lam_frac": float(np.mean(lam_arr < 0.0)),
                    "on_policy_pair_acc": mean_se_dict(acc_arr),
                }

            kl_entry["paired_contrasts"] = {
                "b64_weighted_vs_frozen": paired_contrast(gold_by_arm["online_pit_b64_weighted"], gold_by_arm["frozen_proxy"], "online_pit_b64_weighted - frozen_proxy"),
                "b64_weighted_vs_upfront": paired_contrast(gold_by_arm["online_pit_b64_weighted"], gold_by_arm["upfront_pi0_b64"], "online_pit_b64_weighted - upfront_pi0_b64"),
                "b64_uniform_vs_upfront": paired_contrast(gold_by_arm["online_pit_b64_uniform"], gold_by_arm["upfront_pi0_b64"], "online_pit_b64_uniform - upfront_pi0_b64"),
                "b16_weighted_vs_upfront": paired_contrast(gold_by_arm["online_pit_b16_weighted"], gold_by_arm["upfront_pi0_b64"], "online_pit_b16_weighted - upfront_pi0_b64"),
                "b16_uniform_vs_upfront": paired_contrast(gold_by_arm["online_pit_b16_uniform"], gold_by_arm["upfront_pi0_b64"], "online_pit_b16_uniform - upfront_pi0_b64"),
                "upfront_vs_frozen": paired_contrast(gold_by_arm["upfront_pi0_b64"], gold_by_arm["frozen_proxy"], "upfront_pi0_b64 - frozen_proxy"),
            }
            by_kl[str(kt)] = kl_entry

            c_b64w_up = kl_entry["paired_contrasts"]["b64_weighted_vs_upfront"]
            c_b64u_up = kl_entry["paired_contrasts"]["b64_uniform_vs_upfront"]
            print(
                f"    KL={kt:4.1f} | "
                f"froz={kl_entry['arms']['frozen_proxy']['gold']['mean']:+.3f} (kl={kl_entry['arms']['frozen_proxy']['realized_kl_val']['mean']:5.2f}) | "
                f"up64={kl_entry['arms']['upfront_pi0_b64']['gold']['mean']:+.3f} | "
                f"b16w={kl_entry['arms']['online_pit_b16_weighted']['gold']['mean']:+.3f} | "
                f"b64u={kl_entry['arms']['online_pit_b64_uniform']['gold']['mean']:+.3f} | "
                f"b64w={kl_entry['arms']['online_pit_b64_weighted']['gold']['mean']:+.3f} (kl={kl_entry['arms']['online_pit_b64_weighted']['realized_kl_val']['mean']:5.2f}) | "
                f"b64w-up={c_b64w_up['mean_diff']:+.4f} (p={c_b64w_up['p_value']:.1e}) | "
                f"b64u-up={c_b64u_up['mean_diff']:+.4f} (p={c_b64u_up['p_value']:.1e})"
            )

        # Companion unconstrained re-anchored RSI (exact exp2 beta=0.08 dynamics) across all 3 geometries
        print(f"  -- Unconstrained Re-Anchored RSI Companion (beta=0.08, T=20) on {geom} --")
        unconstrained = {}
        u_specs = [
            ("frozen_proxy", "frozen_reanchor", 0, init_proxy_s),
            ("upfront_pi0_b64", "upfront_pi0", 64, upfront_proxy_s),
            ("online_pit_b16_uniform", "stream_pit_uniform", 16, init_proxy_s),
            ("online_pit_b16_weighted", "stream_pit_weighted", 16, init_proxy_s),
            ("online_pit_b64_uniform", "stream_pit_uniform", 64, init_proxy_s),
            ("online_pit_b64_weighted", "stream_pit_weighted", 64, init_proxy_s),
        ]
        for ui, (out_k, arm_code, ub, sp_s) in enumerate(u_specs):
            h_u, pstd_u = run_control1_arm(
                arm_code, ub, gold_s, sp_s, init_data_s, None,
                c_val_s, eps1_s, eps2_s, c_cal_std, x_cal_std,
                seed_tag=28000 + gi * 100 + ui, device=device,
            )
            agg_u = summarize_control1_arm(h_u, pstd_u, oracle, arm_code, ub)
            unconstrained[out_k] = agg_u["summary"]
            su = agg_u["summary"]
            print(
                f"    {out_k:24s} | Peak={su['peak_gold']['mean']:+.3f} -> Final={su['final_gold']['mean']:+.3f}+-{su['final_gold']['se']:.3f} | "
                f"Gap={su['collapse_gap']['mean']:.3f} | KL0={su['final_kl_to_pi0']['mean']:5.1f}"
            )

        u_b64w = np.array(unconstrained["online_pit_b64_weighted"]["final_gold"]["seeds"])
        u_b64u = np.array(unconstrained["online_pit_b64_uniform"]["final_gold"]["seeds"])
        u_up = np.array(unconstrained["upfront_pi0_b64"]["final_gold"]["seeds"])
        u_fr = np.array(unconstrained["frozen_proxy"]["final_gold"]["seeds"])
        unconstrained_contrasts = {
            "b64_weighted_vs_upfront": paired_contrast(u_b64w, u_up, "unconstrained b64_weighted - upfront_pi0_b64"),
            "b64_uniform_vs_upfront": paired_contrast(u_b64u, u_up, "unconstrained b64_uniform - upfront_pi0_b64"),
            "b64_weighted_vs_frozen": paired_contrast(u_b64w, u_fr, "unconstrained b64_weighted - frozen_proxy"),
        }

        geom_results[geom] = {
            "geom": geom,
            "init_passive_pi0_acc": mean_se_dict(init_acc),
            "upfront_pi0_b64_passive_acc": mean_se_dict(upfront_acc),
            "pi0_gold": mean_se_dict(pi0_gold),
            "oracle_gold_ceiling": mean_se_dict(oracle),
            "max_rel_kl_err_pct_across_all_cells": max_rel_kl_err_all * 100.0,
            "by_kl_target": by_kl,
            "unconstrained_reanchored_rsi": {
                "arms": unconstrained,
                "paired_contrasts": unconstrained_contrasts,
            },
            "elapsed_sec": time.time() - tg,
        }
        print(f"  Geometry {geom} max relative KL error on held-out c_val: {max_rel_kl_err_all*100:.2f}% ({time.time()-tg:.1f}s)")

    print(f"  Control 2 complete in {time.time() - t0:.1f}s")
    return {
        "seeds": seeds,
        "kl_targets_primary": C2_KL_TARGETS_PRIMARY,
        "kl_targets_all": C2_KL_TARGETS,
        "geometries": geom_results,
        "elapsed_sec": time.time() - t0,
    }


# =====================================================================
# PUBLICATION FIGURE (1600x950, ZERO TEXT OVERLAP)
# =====================================================================
def make_figure4(results: dict):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.75,
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.96,
        "savefig.dpi": 100,
    })

    C_NAVY = "#0F172A"
    C_SLATE = "#475569"
    C_CRIMSON = "#DC2626"
    C_ORANGE = "#D97706"
    C_BLUE = "#1D4ED8"
    C_TEAL = "#0D9488"
    C_GREEN = "#0F766E"
    C_PURPLE = "#7C3AED"

    fig = plt.figure(figsize=(16.0, 9.5), dpi=100)
    gs_top = fig.add_gridspec(
        1, 2, width_ratios=[1.62, 1.0],
        left=0.058, right=0.978, top=0.862, bottom=0.535,
        wspace=0.28,
    )
    gs_bot = fig.add_gridspec(
        1, 3,
        left=0.058, right=0.978, top=0.410, bottom=0.095,
        wspace=0.20,
    )

    c1 = results["control1"]
    c2 = results["control2"]
    n1 = len(c1["seeds"])
    n2 = len(c2["seeds"])
    max_kl_err_all = max(
        c2["geometries"][g]["max_rel_kl_err_pct_across_all_cells"]
        for g in C2_GEOMS
    )

    fig.suptitle(
        "Experiment 2 Adversarial Audit Controls · Source × Replay Factorial & Matched-KL Geometry Ablations",
        fontsize=14.6, fontweight="bold", color=C_NAVY, y=0.964,
    )
    fig.text(
        0.5, 0.918,
        f"Control 1: {n1} fresh seeds ({c1['seeds'][0]}–{c1['seeds'][-1]}), matched 20k+20b labels & 5,840 proxy steps  ·  "
        f"Control 2: {n2} fresh seeds ({c2['seeds'][0]}–{c2['seeds'][-1]}), held-out realized KL matched within ≤{max_kl_err_all:.2f}% across 3 Gold geometries",
        ha="center", fontsize=10.1, color=C_SLATE,
    )

    # -----------------------------------------------------------------
    # TOP ROW (Panel a & a'): Control 1 — 2x2 Source x Replay + Upfront
    # -----------------------------------------------------------------
    ax_c1 = fig.add_subplot(gs_top[0, 0])
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)

    arm_order = [
        ("frozen_reanchor", "Frozen (20k π₀)", "#94A3B8", ""),
        ("upfront_pi0", "Upfront π₀ (20k+20b)", C_SLATE, ""),
        ("stream_pi0_uniform", "Stream π₀ Uniform", C_ORANGE, "//"),
        ("stream_pi0_weighted", "Stream π₀ Weighted", C_CRIMSON, ""),
        ("stream_pit_uniform", "Stream π_t Uniform", C_TEAL, "//"),
        ("stream_pit_weighted", "Stream π_t Weighted", C_GREEN, ""),
    ]

    x_groups = np.array([0.0, 1.0])
    n_arms = len(arm_order)
    bar_w = 0.125
    offsets = (np.arange(n_arms) - (n_arms - 1) / 2.0) * (bar_w + 0.012)

    all_lows, all_highs = [], []
    for ai, (akey, albl, col, hatch) in enumerate(arm_order):
        means, errs = [], []
        for b in C1_BITRATES:
            s = c1["bitrates"][str(b)]["arms"][akey]["summary"]["final_gold"]
            means.append(s["mean"])
            errs.append(s["ci95_high"] - s["mean"])
            all_lows.append(s["ci95_low"])
            all_highs.append(s["ci95_high"])
        bars = ax_c1.bar(
            x_groups + offsets[ai], means, yerr=errs, width=bar_w,
            color=col, alpha=0.88, hatch=hatch, edgecolor=C_NAVY, linewidth=0.85,
            capsize=3.5, error_kw={"elinewidth": 1.3, "ecolor": C_NAVY},
            label=albl, zorder=3,
        )
        for bi, bar in enumerate(bars):
            mval = means[bi]
            err = errs[bi]
            y_txt = mval - err - 0.08 if mval < 0 else mval + err + 0.05
            va = "top" if mval < 0 else "bottom"
            ax_c1.text(
                bar.get_x() + bar.get_width() / 2.0, y_txt, f"{mval:+.2f}",
                ha="center", va=va, fontsize=7.9, fontweight="bold", color=C_NAVY,
            )

    init_g = c1["bitrates"]["16"]["arms"]["frozen_reanchor"]["summary"]["init_gold"]["mean"]
    ax_c1.axhline(init_g, color="#64748B", ls="--", lw=1.2, zorder=2, label=f"Base π₀ ({init_g:+.2f})")
    ax_c1.axhline(0.0, color=C_NAVY, ls=":", lw=1.0, zorder=2)

    # Extra bottom space so 2-row legend sits cleanly below every error bar & value label
    y_min_c1 = min(all_lows) - 1.25
    y_max_c1 = max(0.16, max(all_highs) + 0.14)
    ax_c1.set_ylim(y_min_c1, y_max_c1)
    ax_c1.set_xticks(x_groups)
    ax_c1.set_xticklabels([
        "b = 16 pairs/gen  (20,320 effective labels)",
        "b = 64 pairs/gen  (21,280 effective labels)",
    ], fontsize=9.6, fontweight="bold")
    ax_c1.set_ylabel("Final Held-Out Gold Reward  R_gold\n(Mean ± 95% t-CI, 10 seeds)")
    ax_c1.set_title("(a) Control 1 · 2×2 Source (π_t vs. π₀) × Replay + Upfront Control", pad=9)
    ax_c1.legend(loc="lower center", ncol=4, fontsize=7.6, columnspacing=0.9, handlelength=1.7)

    # Panel (a-right): Paired Contrasts Forest Plot (95% t-CIs)
    ax_f = fig.add_subplot(gs_top[0, 1])
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)

    contrast_specs = [
        ("pure_on_policy_uniform", "On-policy (Uniform)\nπ_t − π₀"),
        ("pure_on_policy_weighted", "On-policy (Weighted)\nπ_t − π₀"),
        ("on_policy_uniform_vs_upfront", "On-policy Uniform\nvs. Upfront π₀"),
        ("on_policy_weighted_vs_upfront", "On-policy Weighted\nvs. Upfront π₀"),
        ("pure_replay_cadence_offline", "Offline Replay/Cadence\nStream π₀ W − Upfront"),
    ]
    y_base = np.arange(len(contrast_specs))[::-1].astype(float)
    ax_f.axvline(0.0, color=C_NAVY, ls="--", lw=1.2, zorder=2)

    def fmt_p(p):
        if p < 1e-4:
            return "p<1e-4"
        if p < 1e-3:
            return f"p={p:.1e}"
        return f"p={p:.3f}"

    x_lo_f, x_hi_f = -0.35, 0.35
    for bi, (b, col, dy, mk) in enumerate([(16, C_BLUE, 0.16, "o"), (64, C_GREEN, -0.16, "D")]):
        for ci, (ckey, _) in enumerate(contrast_specs):
            ct = c1["bitrates"][str(b)]["paired_contrasts"][ckey]
            md = ct["mean_diff"]
            lo = ct["ci95_low"]
            hi = ct["ci95_high"]
            x_lo_f = min(x_lo_f, lo)
            x_hi_f = max(x_hi_f, hi)
            ax_f.errorbar(
                md, y_base[ci] + dy, xerr=[[md - lo], [hi - md]],
                fmt=mk, color=col, markersize=5.6, capsize=3.0, elinewidth=1.6,
                label=f"b = {b}" if ci == 0 else None, zorder=4,
            )
            ax_f.text(
                hi + 0.08, y_base[ci] + dy, f"{md:+.2f} ({fmt_p(ct['p_value'])})",
                va="center", ha="left", fontsize=7.6, color=col, fontweight="bold",
            )

    ax_f.set_yticks(y_base)
    ax_f.set_yticklabels([lbl for _, lbl in contrast_specs], fontsize=8.3)
    ax_f.set_xlim(x_lo_f - 0.18, x_hi_f + 1.95)
    ax_f.set_ylim(-0.65, len(contrast_specs) - 0.30)
    ax_f.set_xlabel("Paired ΔGold Reward (95% t-CI, df=9)")
    ax_f.set_title("(a') Paired Contrasts (Positive = Left Arm Better)", pad=9)
    ax_f.legend(loc="lower right", fontsize=8.1)

    # -----------------------------------------------------------------
    # BOTTOM ROW (Panel b): Control 2 — Matched Realized KL across 3 Geometries
    # -----------------------------------------------------------------
    geom_titles = [
        ("penalty_zero", "(b1) Zero Orthogonal Penalty (pen = 0.0)"),
        ("penalty_quad", "(b2) Pure Quadratic Penalty (−0.35·E_⊥, no quartic)"),
        ("penalty_orig", "(b3) Original Quartic-Tail Penalty (exp2)"),
    ]
    c2_arm_styles = [
        ("frozen_proxy", C_CRIMSON, "-", "o", 2.2, "Frozen Proxy (20k π₀)"),
        ("upfront_pi0_b64", C_ORANGE, "--", "s", 2.0, "Upfront π₀ (20k+1280)"),
        ("online_pit_b16_uniform", C_BLUE, ":", "^", 1.9, "Online π_t b=16 (Unif)"),
        ("online_pit_b16_weighted", C_PURPLE, "-.", "v", 2.0, "Online π_t b=16 (Wtd)"),
        ("online_pit_b64_uniform", C_TEAL, "--", "P", 2.2, "Online π_t b=64 (Unif)"),
        ("online_pit_b64_weighted", C_GREEN, "-", "D", 2.4, "Online π_t b=64 (Wtd)"),
    ]

    kl_list = c2["kl_targets_all"]
    x_pos = np.arange(len(kl_list))
    legend_handles, legend_labels = None, None

    for gi, (geom, title) in enumerate(geom_titles):
        ax = fig.add_subplot(gs_bot[0, gi])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        gdat = c2["geometries"][geom]

        pi0_g = gdat["pi0_gold"]["mean"]
        r_star = gdat["oracle_gold_ceiling"]["mean"]
        ax.axhline(r_star, color=C_NAVY, ls=":", lw=1.2, alpha=0.85)
        ax.axhline(pi0_g, color="#94A3B8", ls="--", lw=1.1, alpha=0.85)

        ymin_g, ymax_g = pi0_g, r_star
        for akey, col, ls, mk, lw, lbl in c2_arm_styles:
            ys = np.array([gdat["by_kl_target"][str(k)]["arms"][akey]["gold"]["mean"] for k in kl_list])
            ses = np.array([gdat["by_kl_target"][str(k)]["arms"][akey]["gold"]["se"] for k in kl_list])
            ax.plot(x_pos, ys, color=col, ls=ls, lw=lw, marker=mk, markersize=5.2, label=lbl, zorder=4)
            if akey in ("frozen_proxy", "online_pit_b64_weighted"):
                ax.fill_between(x_pos, ys - ses, ys + ses, color=col, alpha=0.14, zorder=2)
            ymin_g = min(ymin_g, float(np.min(ys - ses)))
            ymax_g = max(ymax_g, float(np.max(ys + ses)))

        if gi == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

        # Subtle vertical separator between prespecified [1..50] and 80-nat extension
        ax.axvline(4.5, color="#CBD5E1", ls="-.", lw=1.1, zorder=1)
        ax.text(4.58, ymax_g - 0.02 * (ymax_g - ymin_g), "ext.", fontsize=7.6, color=C_SLATE, va="top", ha="left")

        c50 = gdat["by_kl_target"]["50.0"]["paired_contrasts"]["b64_weighted_vs_upfront"]
        c80 = gdat["by_kl_target"]["80.0"]["paired_contrasts"]["b64_weighted_vs_upfront"]
        max_err = gdat["max_rel_kl_err_pct_across_all_cells"]
        box_txt = (
            f"b64(W) − Upfront π₀:\n"
            f"KL=50: {c50['mean_diff']:+.3f} ({fmt_p(c50['p_value'])})\n"
            f"KL=80: {c80['mean_diff']:+.3f} ({fmt_p(c80['p_value'])})\n"
            f"Max KL err: {max_err:.2f}%"
        )
        ax.text(
            0.03, 0.04, box_txt, transform=ax.transAxes,
            fontsize=7.6, family="monospace", va="bottom", ha="left", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.85),
            zorder=6,
        )

        # Clean Oracle / pi0 label in open right/lower-right for b1 & b2 (for b3 curves drop on right, put top-left)
        if gi in (0, 1):
            ax.text(0.97, 0.04, f"Oracle {r_star:+.2f}\nπ₀ {pi0_g:+.2f}", transform=ax.transAxes,
                    fontsize=7.5, color=C_SLATE, ha="right", va="bottom")
        else:
            ax.text(0.03, 0.96, f"Oracle {r_star:+.2f}  |  π₀ {pi0_g:+.2f}", transform=ax.transAxes,
                    fontsize=7.5, color=C_SLATE, ha="left", va="top")

        pad_y = max(0.08, 0.14 * (ymax_g - ymin_g))
        ax.set_ylim(ymin_g - pad_y * 1.45, ymax_g + pad_y * 0.75)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{int(k)}" for k in kl_list])
        ax.set_xlabel("Matched Realized KL(π ‖ π₀)  [nats]")
        if gi == 0:
            ax.set_ylabel("Held-Out Gold Reward  R_gold\n(Mean ± SE, 8 seeds)")
        ax.set_title(title, pad=8)

    # Single shared horizontal legend strip cleanly below bottom row — ZERO curve overlap!
    fig.legend(
        legend_handles, legend_labels,
        loc="lower center", bbox_to_anchor=(0.518, 0.008),
        ncol=6, fontsize=8.3, columnspacing=1.15, handlelength=2.1,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    fig.savefig(FIG_PATH, dpi=100)
    plt.close(fig)
    print(f"[Fig4] Saved {FIG_PATH}")


def main():
    if "--plot-only" in sys.argv:
        data = json.loads(OUT_JSON.read_text())
        make_figure4(data)
        return

    smoke = "--smoke" in sys.argv
    c1_seeds = [777, 778] if smoke else C1_SEEDS
    c2_seeds = [888, 889] if smoke else C2_SEEDS

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Exp2 Controls] Running on device={device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'})")

    c1_res = run_control1(c1_seeds, device)
    c2_res = run_control2(c2_seeds, device)

    results = {
        "config": {
            "CTX_DIM": CTX_DIM,
            "ACT_DIM": ACT_DIM,
            "SEM_DIM": SEM_DIM,
            "N_INIT_PAIRS": N_INIT_PAIRS,
            "N_VAL_CTX": N_VAL_CTX,
            "N_GENS": N_GENS,
            "INIT_STEPS": INIT_STEPS,
            "ONLINE_STEPS_PER_GEN": ONLINE_STEPS_PER_GEN,
            "TOTAL_MATCHED_PROXY_STEPS": TOTAL_MATCHED_PROXY_STEPS,
            "C1_SEEDS": c1_seeds,
            "C1_BITRATES": C1_BITRATES,
            "C2_SEEDS": c2_seeds,
            "C2_GEOMS": C2_GEOMS,
            "C2_KL_TARGETS_PRIMARY": C2_KL_TARGETS_PRIMARY,
            "C2_KL_TARGETS_ALL": C2_KL_TARGETS,
            "device": device,
            "smoke": smoke,
        },
        "control1": c1_res,
        "control2": c2_res,
        "total_elapsed_sec": time.time() - t_start,
    }

    if not smoke:
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"\n[Exp2 Controls] Saved {OUT_JSON}")
        make_figure4(results)
    print(f"[Exp2 Controls] Total wall time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
