#!/usr/bin/env python3
"""
Generate 3 crisp, publication-grade 1600x950 matplotlib figures from:
  - results_exp1.json  -> figures/fig1_twin_proxies_threshold.png
  - results_exp2.json  -> figures/fig2_neural_outer_loop_bitrate.png
  - results_exp2b.json -> figures/fig3_bird_vae_bitrate.png
"""

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

EXP_DIR = Path("experiments")
FIG_DIR = EXP_DIR / "figures"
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
    "font.size": 10.2,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.6,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.6,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CBD5E1",
    "legend.framealpha": 0.96,
    "savefig.dpi": 100,
    "lines.linewidth": 2.2,
})

C_GREEN = "#0F766E"
C_BLUE = "#1D4ED8"
C_CRIMSON = "#DC2626"
C_ORANGE = "#D97706"
C_PURPLE = "#7C3AED"
C_NAVY = "#0F172A"
C_SLATE = "#475569"
C_TEAL = "#0D9488"
C_BROWN = "#78350F"


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# =====================================================================
# FIGURE 1: Twin Proxies & Collapse Threshold Verification
# =====================================================================
def make_fig1():
    data = json.loads((EXP_DIR / "results_exp1.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 9.5), dpi=100)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.84, bottom=0.10, wspace=0.25)

    fig.suptitle(
        "Experiment 1 · Twin Proxies with Identical Passive Accuracy Have Opposite Fates Under Optimization",
        fontsize=15.0, fontweight="bold", color=C_NAVY, y=0.955,
    )
    fig.text(
        0.5, 0.905,
        "N = 20,000 states (d = 32 features), passive MAE / Pearson r / top-tier acc matched to < 1e-5 across A, B, C · Exact tilting + 5-seed PyTorch REINFORCE",
        ha="center", fontsize=10.8, color=C_SLATE,
    )

    # ---- Panel (a): Identical passive accuracy -> opposite optimization fates ----
    ax = axes[0]
    clean_spines(ax)
    fates = data["twin_proxies_verification"]["canonical_lambda_fates"]
    cm = data["twin_proxies_verification"]["canonical_delta1e-3_gamma0.30"]
    lams = np.array(fates["lambdas"])

    ax.plot(lams, fates["A"]["true_quality"], color=C_GREEN, lw=2.6, label="Proxy A: Safe Conservative")
    ax.plot(lams, fates["B"]["true_quality"], color=C_BLUE, lw=2.3, ls="--", label="Proxy B: Flat Tie (γ = 0)")
    ax.plot(lams, fates["C"]["true_quality"], color=C_CRIMSON, lw=2.7, label="Proxy C: Artifact (γ = 0.30)")

    lam_basin = math.log(0.5 / 1e-3) / 0.30
    lam_theory = math.log(0.999 / 1e-3) / 0.30
    ax.axvline(lam_basin, color=C_CRIMSON, ls=":", lw=1.6, alpha=0.85)
    ax.axvline(lam_theory, color=C_SLATE, ls="-.", lw=1.3, alpha=0.7)
    ax.text(lam_basin - 0.8, 0.56, f"λ*_basin\n= {lam_basin:.1f}", color=C_CRIMSON, fontsize=8.6, ha="right", fontweight="bold")
    ax.text(lam_theory + 0.8, 0.56, f"λ*_theory\n= {lam_theory:.1f}", color=C_SLATE, fontsize=8.6, ha="left")

    # Compact verified passive metrics box strictly inside open lower-left area (x < 20)
    box_txt = (
        "Identical Passive Accuracy (π₀)\n"
        f"A: MAE={cm['A']['mae']:.5f} r={cm['A']['r']:.4f}\n"
        f"B: MAE={cm['B']['mae']:.5f} r={cm['B']['r']:.4f}\n"
        f"C: MAE={cm['C']['mae']:.5f} r={cm['C']['r']:.4f}\n"
        f"All 3 Top-tier Acc = {cm['A']['top_tier_acc']*100:.2f}%"
    )
    ax.text(
        0.03, 0.03, box_txt, transform=ax.transAxes,
        fontsize=7.9, family="monospace", va="bottom", ha="left", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
    )

    ax.set_title("(a) Identical Passive Score → Opposite Fates", pad=10)
    ax.set_xlabel("Optimization Pressure λ")
    ax.set_ylabel("True Quality  Q_true = 1 − E_π[d_true]")
    ax.set_xlim(0, 45)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.25), fontsize=8.4)

    # ---- Panel (b): Empirical collapse threshold lambda* vs theoretical prediction ----
    ax = axes[1]
    clean_spines(ax)
    rows = data["regime2_threshold_sweep"]
    reg = data["regime2_regressions"]

    th = np.array([r["lam_theory"] for r in rows])
    ex = np.array([r["lam_exact_tilt"] for r in rows])

    x_line = np.linspace(0, 82, 200)
    ax.plot(x_line, x_line, color=C_SLATE, ls="--", lw=1.5, label="Idealized: λ* = (1/γ) ln((1−δ)/δ)")
    ax.plot(
        x_line, reg["exact_vs_theory"]["slope"] * x_line + reg["exact_vs_theory"]["intercept"],
        color=C_NAVY, lw=1.3, alpha=0.40,
    )

    ax.scatter(
        th, ex, s=65, color=C_NAVY, zorder=4, marker="o",
        label=f"Exact Boltzmann Tilting (12 pts)",
    )

    rl_x, rl_y, rl_se = [], [], []
    rl_unconv_x = []
    for r in rows:
        if r["lam_rl_mean"] is not None and r["rl_n_converged"] > 0:
            rl_x.append(r["lam_theory"])
            rl_y.append(r["lam_rl_mean"])
            rl_se.append(r["lam_rl_se"])
        else:
            rl_unconv_x.append(r["lam_theory"])

    ax.errorbar(
        rl_x, rl_y, yerr=rl_se, fmt="D", color=C_CRIMSON, markersize=6.6,
        ecolor=C_CRIMSON, elinewidth=1.4, capsize=3.5, zorder=5,
        label="PyTorch REINFORCE (5 seeds, δ≥10⁻⁴)",
    )
    if rl_unconv_x:
        ax.scatter(
            rl_unconv_x, [2.2] * len(rl_unconv_x), marker="^", s=54,
            facecolors="none", edgecolors=C_ORANGE, linewidths=1.8, zorder=5,
            label="REINFORCE δ=10⁻⁵ (0/5 discovered)",
        )

    # Legend in wide-open upper-left, summary box in wide-open lower-right -> ZERO overlap!
    ax.legend(loc="upper left", fontsize=8.0)

    info_b = (
        "Linear Fit Summary:\n"
        f"Exact vs Theory: m={reg['exact_vs_theory']['slope']:.3f}, R²={reg['exact_vs_theory']['r2']:.4f}\n"
        f"Exact vs Basin:  m={reg['exact_vs_basin']['slope']:.4f}, R²={reg['exact_vs_basin']['r2']:.6f}\n"
        f"RL vs Exact:     m={reg['rl_vs_exact']['slope']:.3f}, R²={reg['rl_vs_exact']['r2']:.4f}\n"
        "Offset: −(1/γ)ln(1/p₀), p₀=0.50\n"
        "Audit n₉₅(10⁻⁵): 299k vs 10.8 nats"
    )
    ax.text(
        0.97, 0.08, info_b, transform=ax.transAxes,
        fontsize=8.0, family="monospace", va="bottom", ha="right", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
    )

    ax.set_title("(b) Collapse Threshold λ*_emp vs. Theory (4 Decades δ)", pad=10)
    ax.set_xlabel("Theoretical Bound  λ*_theory = (1/γ) ln((1−δ)/δ)")
    ax.set_ylabel("Empirical 50%-Collapse Pressure  λ*_emp")
    ax.set_xlim(0, 82)
    ax.set_ylim(0, 82)

    # ---- Panel (c): Re-Anchored RSI Collapse Generation + Trajectory Inset ----
    ax = axes[2]
    clean_spines(ax)
    r3 = data["regime3_reanchoring_grid"]
    t_th = np.array([r["T_theory"] for r in r3])
    t_ex = np.array([r["T_emp_uncapped"] for r in r3])
    t_cap = np.array([r["T_emp_capped"] for r in r3])

    t_line = np.linspace(0, 56, 200)
    ax.plot(t_line, t_line, color=C_SLATE, ls="--", lw=1.5, label="T*_theory = ln((1−δ)/δ) / (λ₀γ)")
    ax.scatter(t_th, t_ex, s=72, color=C_NAVY, marker="o", zorder=4, label="Exact Re-Anchoring (λ₀ = 1.5)")
    ax.scatter(t_th, t_cap, s=46, color=C_TEAL, marker="x", linewidths=2.0, zorder=5, label="Tight Step KL Cap (≤ 0.30 nats)")

    traj = data["regime3_canonical_trajectories"]
    rl_cgs = [x for x in traj["rl_reanchored_C"]["collapse_gens_seeds"] if x is not None]
    rl_cg_mean = float(np.mean(rl_cgs))
    rl_cg_se = float(np.std(rl_cgs, ddof=1) / math.sqrt(len(rl_cgs)))
    canon_t_th = math.log(0.999 / 1e-3) / (1.5 * 0.30)
    ax.errorbar(
        [canon_t_th], [rl_cg_mean], yerr=[rl_cg_se], fmt="D", color=C_CRIMSON,
        markersize=7.6, capsize=4, zorder=6,
        label=f"5-Seed PyTorch RL: T*={rl_cg_mean:.2f}±{rl_cg_se:.2f}",
    )

    ax.set_title("(c) Re-Anchored Collapse Gen T*_emp vs. Theory", pad=10)
    ax.set_xlabel("Theoretical Gen  T*_theory = (1/λ₀γ) ln((1−δ)/δ)")
    ax.set_ylabel("Empirical 50%-Collapse Generation  T*_emp")
    ax.set_xlim(0, 56)
    ax.set_ylim(0, 56)
    ax.legend(loc="upper left", fontsize=8.0)

    # Crisp bottom-right inset completely clear of diagonal data points!
    ax_in = ax.inset_axes([0.52, 0.08, 0.45, 0.37])
    clean_spines(ax_in)
    gens = np.array(traj["generations"])
    ax_in.plot(gens, traj["exact_capped_A"]["true_quality"], color=C_GREEN, lw=2.0, label="Proxy A (safe)")
    ax_in.plot(gens, traj["exact_capped_C"]["true_quality"], color=C_CRIMSON, lw=1.6, ls="--", label="Proxy C (exact)")
    rl_q_m = np.array(traj["rl_reanchored_C"]["true_quality_mean"])
    rl_q_se = np.array(traj["rl_reanchored_C"]["true_quality_se"])
    ax_in.plot(gens, rl_q_m, color=C_CRIMSON, lw=2.1, label="Proxy C (5-seed RL)")
    ax_in.fill_between(gens, rl_q_m - rl_q_se, rl_q_m + rl_q_se, color=C_CRIMSON, alpha=0.22)
    ax_in.axvline(13.81, color=C_NAVY, ls=":", lw=1.2)
    ax_in.set_title("Canonical (δ=10⁻³, KL≤0.30)", fontsize=8.2, fontweight="bold", pad=4)
    ax_in.set_xlabel("Generation t", fontsize=8.0, labelpad=2)
    ax_in.set_ylabel("Q_true", fontsize=8.0, labelpad=2)
    ax_in.tick_params(labelsize=7.6)
    ax_in.set_xlim(0, 24)
    ax_in.set_ylim(0.0, 1.0)
    ax_in.legend(loc="lower left", fontsize=7.0, framealpha=0.94)

    out = FIG_DIR / "fig1_twin_proxies_threshold.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"[Fig1] Saved {out}")


# =====================================================================
# FIGURE 2: Real PyTorch Neural RSI & Outer-Loop Human Bit-Rate
# =====================================================================
def make_fig2():
    data = json.loads((EXP_DIR / "results_exp2.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 9.5), dpi=100)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.84, bottom=0.10, wspace=0.25)

    p_acc = data["passive_pi0_pair_acc"]["mean"] * 100.0
    p_se = data["passive_pi0_pair_acc"]["se"] * 100.0
    r_star = data["oracle_gold_ceiling"]["mean"]
    cfg = data["config"]

    fig.suptitle(
        "Experiment 2A · Real Neural RSI: Minimum Outer-Loop Human Bit-Rate to Prevent Collapse",
        fontsize=15.0, fontweight="bold", color=C_NAVY, y=0.955,
    )
    fig.text(
        0.5, 0.905,
        f"PyTorch {cfg['ACT_DIM']}-D neural policy + genuinely learned Bradley-Terry MLP proxy ({p_acc:.1f}±{p_se:.1f}% passive π₀ acc), T={cfg['N_GENS']} gens, 5 seeds (4,096 held-out contexts)",
        ha="center", fontsize=10.8, color=C_SLATE,
    )

    # ---- Panel (a): Zero Outer-Loop Bits (b = 0) — Four Regimes ----
    ax = axes[0]
    clean_spines(ax)
    gens = np.arange(cfg["N_GENS"] + 1)
    bl = data["part_2a1_baselines"]

    ax.axhline(r_star, color=C_NAVY, ls=":", lw=1.4, label=f"Oracle Ceiling ({r_star:+.2f})")
    init_g = bl["reanchored_b0"]["summary"]["init_gold"]["mean"]
    ax.axhline(init_g, color="#94A3B8", ls="--", lw=1.2, label=f"Base Policy π₀ ({init_g:+.2f})")

    specs = [
        ("fixed_tight_kl", C_GREEN, "-", "Fixed + Tight KL Cap"),
        ("fixed_unleashed", C_ORANGE, "-", "Fixed + Unleashed (inv.-U)"),
        ("reanchored_b0", C_CRIMSON, "-", "Re-Anchored RSI (b = 0)"),
        ("self_judge_b0", C_PURPLE, "--", "Self-Judge Loop (b = 0)"),
    ]

    y_bot = -3.15
    y_top = 0.16

    for key, col, ls, lbl in specs:
        m = np.array(bl[key]["trajectories"]["gold_mean"])
        se = np.array(bl[key]["trajectories"]["gold_se"])
        ax.plot(gens, m, color=col, ls=ls, lw=2.4, label=lbl)
        ax.fill_between(gens, m - se, m + se, color=col, alpha=0.15)

    # Place Self-Judge exit annotation cleanly in open bottom-right corner
    sj_final = bl["self_judge_b0"]["summary"]["final_gold"]["mean"]
    sj_proxy = bl["self_judge_b0"]["trajectories"]["proxy_mean"][-1]
    ax.annotate(
        f"Self-Judge dives to\n{sj_final:.1f} (Proxy {sj_proxy:+.1f})",
        xy=(13.7, -3.02), xytext=(13.6, -2.55),
        fontsize=8.2, fontweight="bold", color=C_PURPLE, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FAF5FF", edgecolor=C_PURPLE, lw=0.9),
    )

    ax.set_title("(a) Zero Outer-Loop Human Bits (b = 0)", pad=10)
    ax.set_xlabel("RSI Generation t")
    ax.set_ylabel("Held-Out Gold Reward  R_gold")
    ax.set_xlim(0, cfg["N_GENS"])
    ax.set_ylim(y_bot, y_top)
    ax.legend(loc="lower left", fontsize=8.0)

    # ---- Panel (b): Empirical Rate-Distortion Frontier ----
    ax = axes[1]
    clean_spines(ax)
    br = data["part_2a2_bitrate_sweep"]
    bit_rates = cfg["BIT_RATES"]
    x_pos = np.arange(len(bit_rates))

    reg_m = np.array([br[str(b)]["summary"]["final_regret"]["mean"] for b in bit_rates])
    reg_se = np.array([br[str(b)]["summary"]["final_regret"]["se"] for b in bit_rates])
    gap_m = np.array([br[str(b)]["summary"]["collapse_gap"]["mean"] for b in bit_rates])
    gap_se = np.array([br[str(b)]["summary"]["collapse_gap"]["se"] for b in bit_rates])

    fixed_regret = r_star - bl["fixed_tight_kl"]["summary"]["final_gold"]["mean"]
    pi0_regret = r_star - init_g

    ax.axhline(pi0_regret, color="#94A3B8", ls="--", lw=1.3, label=f"Base π₀ Regret ({pi0_regret:.2f})")
    ax.axhline(fixed_regret, color=C_GREEN, ls="-.", lw=1.6, label=f"Fixed Tight KL Cap ({fixed_regret:.2f})")

    ax.errorbar(
        x_pos, reg_m, yerr=reg_se, fmt="-o", color=C_NAVY, lw=2.5, markersize=7.0,
        capsize=4, zorder=5, label="Final True Regret D(b)",
    )
    ax.errorbar(
        x_pos, gap_m, yerr=gap_se, fmt="--s", color=C_CRIMSON, lw=2.0, markersize=5.8,
        capsize=3.5, zorder=4, alpha=0.88, label="Collapse Gap (Peak − Final)",
    )

    rd = data["analysis"].get("rate_distortion_power_law_fit", {})
    if "predicted_regret" in rd:
        ax.plot(
            x_pos, rd["predicted_regret"], color=C_TEAL, ls=":", lw=2.2, zorder=6,
            label=f"Power-law fit (R²={rd['r2']:.3f})",
        )

    # Clean callout strictly inside open upper-right whitespace below legend!
    b_beats = data["analysis"]["b_star_beats_fixed_cap_bits_per_gen"]
    if b_beats in bit_rates:
        idx_b = bit_rates.index(b_beats)
        ax.axvline(idx_b, color=C_GREEN, ls=":", lw=1.5, alpha=0.75)
        ax.annotate(
            f"Matches & beats fixed cap\nat b* = {b_beats} bits/gen\n(Regret {reg_m[idx_b]:.2f} vs {fixed_regret:.2f})",
            xy=(idx_b, reg_m[idx_b] + 0.04), xytext=(idx_b + 0.35, 1.38),
            fontsize=8.3, fontweight="bold", color=C_GREEN, ha="center",
            arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.5),
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor=C_GREEN, lw=0.9),
        )

    ax.set_title("(b) Empirical Rate–Distortion Frontier vs. Bit-Rate b", pad=10)
    ax.set_xlabel("Fresh Outer-Loop Human Bits per Generation  b")
    ax.set_ylabel("Held-Out True Regret / Collapse Gap (lower = better)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(b) for b in bit_rates])
    ax.set_ylim(0.0, 2.85)
    ax.legend(loc="upper right", fontsize=8.0)

    # ---- Panel (c): Bits per Nat of KL & Flipped Amdahl's Law ----
    ax = axes[2]
    clean_spines(ax)
    amd = data["analysis"]["flipped_amdahl"]
    speedups = np.array(amd["speedups"], dtype=float)
    b_used = amd["b_star_used"]
    t_out_min = amd["t_outer_sec_per_gen"] / 60.0

    prof_specs = [
        ("fast_inner_5min", C_CRIMSON, "-", "Fast Inner (5 min base)"),
        ("med_inner_30min", C_BLUE, "-", "Medium Inner (30 min base)"),
        ("slow_inner_3hr", C_GREEN, "-", "Heavy Inner (3 hr base)"),
    ]
    for key, col, ls, lbl in prof_specs:
        frac = np.array(amd["profiles"][key]["outer_wall_clock_fraction"]) * 100.0
        ax.plot(speedups, frac, color=col, ls=ls, lw=2.5, marker="o", markersize=4.8, label=lbl)

    ax.axhline(90.0, color=C_SLATE, ls=":", lw=1.2, alpha=0.8)
    ax.text(1.12, 91.5, "90% Human-Bottlenecked Regime", fontsize=8.2, color=C_SLATE, fontweight="bold")

    # Place legend cleanly in open middle-right AND metrics box in open bottom-right -> ZERO curve crossing!
    b_cum_kl = data["analysis"]["b_star_bits_per_cum_kl_nat"]
    b_step_kl = data["analysis"]["b_star_bits_per_step_kl_nat"]
    s100_med = amd["profiles"]["med_inner_30min"]["outer_wall_clock_fraction"][speedups.tolist().index(100)] * 100.0
    eff_1000_med = amd["profiles"]["med_inner_30min"]["effective_end_to_end_speedup"][-1]
    box_c = (
        f"Measured b* (64-D Neural RSI):\n"
        f"  b* = {b_used} bits/gen ({t_out_min:.1f}m @ 15s)\n"
        f"  = {b_cum_kl:.2f} bits / nat cum. KL\n"
        f"  = {b_step_kl:.2f} bits / nat step KL\n"
        f"Flipped Amdahl (30m inner):\n"
        f"  100× inner → {s100_med:.1f}% human time\n"
        f"  1000× inner → {eff_1000_med:.1f}× total cap"
    )
    ax.text(
        0.97, 0.03, box_c, transform=ax.transAxes,
        fontsize=7.9, family="monospace", va="bottom", ha="right", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
    )

    ax.set_xscale("log")
    ax.set_title("(c) Flipped Amdahl's Law from Measured b*", pad=10)
    ax.set_xlabel("Inner-Loop Compute Speedup  S  (log scale)")
    ax.set_ylabel("Outer-Loop Human Wall-Clock Share (%)")
    ax.set_xlim(1, 1000)
    ax.set_ylim(0, 104)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)}×"))
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.30), fontsize=8.0)

    out = FIG_DIR / "fig2_neural_outer_loop_bitrate.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"[Fig2] Saved {out}")


# =====================================================================
# FIGURE 3: Real BirdMicroVAE + S1EncoderRewardModel Bit-Rate Sweep
# =====================================================================
def make_fig3():
    data = json.loads((EXP_DIR / "results_exp2b.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 9.5), dpi=100)
    fig.subplots_adjust(left=0.06, right=0.93, top=0.84, bottom=0.10, wspace=0.25)

    cfg = data["config"]
    conds = data["conditions"]
    gens = np.arange(cfg["N_GENS"] + 1)
    ceil_psnr = data["vae_encode_ceiling_psnr"]["mean"]
    init_psnr = conds["b0_reanchored"]["summary"]["init_psnr"]["mean"]

    fig.suptitle(
        "Experiment 2B · Real BirdMicroVAE + S1EncoderRewardModel Outer-Loop Bit-Rate Verification",
        fontsize=15.0, fontweight="bold", color=C_NAVY, y=0.955,
    )
    fig.text(
        0.5, 0.905,
        f"Pretrained 12-D BirdMicroVAE over {cfg['N_GENS']} RSI generations · Strictly 1-bit pairwise PSNR preferences updating S1EncoderRewardModel online (mean ± SE, 5 seeds)",
        ha="center", fontsize=10.8, color=C_SLATE,
    )

    # ---- Panel (a): PSNR Trajectories ----
    ax = axes[0]
    clean_spines(ax)

    ax.axhline(ceil_psnr, color=C_NAVY, ls=":", lw=1.6, label=f"VAE Encode→Decode Ceiling ({ceil_psnr:.2f} dB)")
    ax.axhline(init_psnr, color="#94A3B8", ls="--", lw=1.2, label=f"Initial Perturbed Bird ({init_psnr:.2f} dB)")

    traj_specs = [
        ("b16_reanchored", "#065F46", "-", 2.8, "b = 16 bits/gen (climbs to ceiling)"),
        ("b8_reanchored", C_BLUE, "-", 2.5, "b = 8 bits/gen (reliable rise)"),
        ("b4_reanchored", C_TEAL, "-", 2.1, "b = 4 bits/gen (break-even)"),
        ("b2_reanchored", "#CA8A04", "-", 2.1, "b = 2 bits/gen (marginal)"),
        ("b1_reanchored", C_ORANGE, "-", 2.3, "b = 1 bit/gen (still deep-fries)"),
        ("b0_reanchored", C_CRIMSON, "-", 2.6, "b = 0 Re-Anchored (deep-fry)"),
        ("b0_fixed_unleashed", "#991B1B", ":", 2.1, "b = 0 Fixed Unleashed (deep-fry)"),
        ("b0_weight_finetune", C_BROWN, "--", 2.1, "b = 0 Weight-Finetune (severe)"),
    ]

    for key, col, ls, lw, lbl in traj_specs:
        m = np.array(conds[key]["trajectories"]["psnr_mean"])
        se = np.array(conds[key]["trajectories"]["psnr_se"])
        ax.plot(gens, m, color=col, ls=ls, lw=lw, label=lbl)
        if key in ("b16_reanchored", "b8_reanchored", "b0_reanchored", "b1_reanchored"):
            ax.fill_between(gens, m - se, m + se, color=col, alpha=0.14)

    ax.set_title("(a) True Bird Reconstruction PSNR Across 12 Generations", pad=10)
    ax.set_xlabel("RSI Generation t")
    ax.set_ylabel("True Bird PSNR vs. Ground-Truth Hero (dB)")
    ax.set_xlim(0, cfg["N_GENS"])
    # Extend bottom cleanly to 2.2 so 2-column legend sits strictly BELOW the 6.66 dB brown curve!
    ax.set_ylim(2.2, 18.4)
    ax.legend(loc="lower center", ncol=2, fontsize=7.9, columnspacing=1.0, handlelength=2.0)

    # ---- Panel (b): Final Delta PSNR & Proxy Illusion vs Bit-Rate b ----
    ax = axes[1]
    ax.spines["top"].set_visible(False)

    bit_rates = cfg["BIT_RATES"]
    x_pos = np.arange(len(bit_rates))
    keys_b = ["b0_reanchored"] + [f"b{b}_reanchored" for b in bit_rates if b > 0]

    delta_m = np.array([conds[k]["summary"]["delta_psnr"]["mean"] for k in keys_b])
    delta_se = np.array([conds[k]["summary"]["delta_psnr"]["se"] for k in keys_b])
    proxy_m = np.array([conds[k]["summary"]["final_proxy"]["mean"] for k in keys_b])
    proxy_se = np.array([conds[k]["summary"]["final_proxy"]["se"] for k in keys_b])
    kl_m = np.array([conds[k]["summary"]["final_cum_kl"]["mean"] for k in keys_b])

    ax.axhspan(-5.8, 0.0, color="#FEE2E2", alpha=0.42, zorder=0)
    ax.axhspan(0.0, 6.2, color="#DCFCE7", alpha=0.38, zorder=0)
    ax.axhline(0.0, color=C_NAVY, ls="-", lw=1.4, zorder=2)

    ax.text(0.03, 0.965, "GENUINE IMPROVEMENT ZONE  (ΔPSNR > 0 dB)", transform=ax.transAxes,
            fontsize=8.8, fontweight="bold", color="#065F46", va="top", ha="left")
    ax.text(0.97, 0.20, "DEEP-FRY COLLAPSE ZONE  (ΔPSNR < 0 dB)", transform=ax.transAxes,
            fontsize=8.8, fontweight="bold", color="#991B1B", va="bottom", ha="right")

    bar_colors = [C_CRIMSON if v < 0 else (C_TEAL if v < 1.0 else C_GREEN) for v in delta_m]
    ax.bar(
        x_pos, delta_m, yerr=delta_se, width=0.52, color=bar_colors, alpha=0.86,
        edgecolor=C_NAVY, linewidth=0.9, capsize=5, error_kw={"elinewidth": 1.6, "ecolor": C_NAVY},
        zorder=3, label="Final True ΔPSNR vs. Gen 0 (dB, mean ± SE)",
    )

    for i, (dm, dse, klv) in enumerate(zip(delta_m, delta_se, kl_m)):
        if dm < 0:
            y_txt = dm - dse - 0.22
            va = "top"
        else:
            y_txt = dm + dse + 0.16
            va = "bottom"
        ax.text(
            x_pos[i], y_txt, f"{dm:+.2f} dB\n(KL={klv:.1f})",
            ha="center", va=va, fontsize=8.3, fontweight="bold", color=C_NAVY,
        )

    ax.set_title("(b) True ΔPSNR vs. Goodhart Proxy Illusion by Bit-Rate", pad=10)
    ax.set_xlabel("Fresh Outer-Loop Human Bits per Generation  b  (1-bit PSNR pairs)")
    ax.set_ylabel("Final True Bird Gain  ΔPSNR (dB)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(b) for b in bit_rates])
    ax.set_ylim(-5.8, 6.2)

    # Twin right axis scaled so proxy scores (94..99) float cleanly ABOVE every bar label (y_left ~ 4.4..5.1)!
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.errorbar(
        x_pos, proxy_m, yerr=proxy_se, fmt="-D", color=C_PURPLE, lw=2.3, markersize=6.8,
        capsize=3.5, zorder=6, label="Final Proxy Score (0–100, right axis)",
    )
    ax2.set_ylabel("S1EncoderRewardModel Proxy Score (0–100)", color=C_PURPLE, fontweight="bold")
    ax2.tick_params(axis="y", colors=C_PURPLE)
    ax2.set_ylim(15, 110)
    ax2.grid(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.4, framealpha=0.96)

    out = FIG_DIR / "fig3_bird_vae_bitrate.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"[Fig3] Saved {out}")


def main():
    make_fig1()
    make_fig2()
    make_fig3()


if __name__ == "__main__":
    main()
