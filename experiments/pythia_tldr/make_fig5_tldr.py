#!/usr/bin/env python3
"""
Generate publication-grade 1600x950 figure:
  experiments/figures/fig5_pythia_tldr_rlhf.png

Panels:
  (a) Real-LM Twin Proxies (Val-matched passive accuracy <= 0.5% -> divergence under exact KL)
      - (a1) Held-out Test Gold Reward vs Exact KL(pi || pi_0)
      - (a2) Mean Summary Token Length vs Exact KL(pi || pi_0)
  (b) Held-Out Test Gold Reward vs Overlapping Realized KL(pi_t || pi_0) (5 seeds, +-SE)
  (c) Controlled Paired Contrasts & Bit-Rate Response:
      - (c1) Paired On-Policy Advantage (Delta Gold at matched high KL_0, 95% t-CI, df=4)
      - (c2) Outer-Loop Bit-Rate Response Curve (b = 0, 4, 16, 64 bits/round, Uniform Replay)
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results_pythia_tldr.json"
FIG_PATH = Path(__file__).resolve().parent.parent / "figures" / "fig5_pythia_tldr_rlhf.png"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "p<1e-4"
    if p < 1e-3:
        return f"p={p:.1e}"
    if p < 0.01:
        return f"p={p:.3f}"
    return f"p={p:.3f}"


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def pick_highest_common_kl(part_b: dict, arms: list[str]) -> float:
    n_seeds = len(part_b["seeds"])
    candidates = []
    for kt in part_b["kl_match_grid"]:
        kkey = str(kt)
        if all(part_b["arms"][a]["by_matched_kl"].get(kkey, {}).get("n_reached", 0) == n_seeds for a in arms):
            candidates.append(kt)
    return max(candidates) if candidates else 2.0


def make_fig5(data: dict):
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.72,
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "font.family": "DejaVu Sans",
        "font.size": 9.4,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 7.9,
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
    C_BROWN = "#92400E"
    C_GRAY = "#64748B"

    pa = data["part_a_twin_proxies"]
    pb = data["part_b_outer_loop_sweep"]
    bm = data["benchmark"]
    n_seeds = len(pb["seeds"])

    core_arms = [
        "frozen_reanchor",
        "self_judge_reanchor",
        "upfront_pi0_b16",
        "upfront_pi0_b64",
        "stream_pi0_b16_unif",
        "stream_pi0_b64_unif",
        "stream_pit_b4_unif",
        "stream_pit_b16_unif",
        "stream_pit_b64_unif",
        "stream_pit_b16_wtd",
    ]
    k_hi = pick_highest_common_kl(pb, core_arms)
    k_hi_str = str(k_hi)

    fig = plt.figure(figsize=(16.0, 9.5), dpi=100)
    # 3-column outer gridspec with nested left & right stacks
    gs_outer = fig.add_gridspec(
        1, 3,
        width_ratios=[1.02, 1.32, 1.06],
        left=0.052, right=0.980, top=0.855, bottom=0.125,
        wspace=0.25,
    )
    gs_left = gs_outer[0, 0].subgridspec(2, 1, height_ratios=[1.42, 1.0], hspace=0.14)
    gs_right = gs_outer[0, 2].subgridspec(2, 1, height_ratios=[1.30, 1.0], hspace=0.36)

    fig.suptitle(
        "Real-LM RLHF Benchmark · Reddit TL;DR (Pythia-410M SFT vs. Frozen Pythia-2.8B Gold RM)",
        fontsize=14.6, fontweight="bold", color=C_NAVY, y=0.962,
    )
    fig.text(
        0.5, 0.914,
        f"65,536 BF16 summaries (1,024 disjoint posts: 640 train / 128 val / 256 test, K=64) · "
        f"Pythia-160M frozen features · 1-bit Gold preferences only · {n_seeds} seeds ({pb['seeds'][0]}–{pb['seeds'][-1]})",
        ha="center", fontsize=9.8, color=C_SLATE,
    )

    # =================================================================
    # PANEL (a1) & (a2): Real-LM Twin Proxies + Length Drift
    # =================================================================
    ax_a1 = fig.add_subplot(gs_left[0, 0])
    ax_a2 = fig.add_subplot(gs_left[1, 0], sharex=ax_a1)
    clean_spines(ax_a1)
    clean_spines(ax_a2)

    kls_a = np.array(pa["kl_grid"])
    g1 = np.array([x["mean"] for x in pa["aggregate_curves"]["proxy1_semantic"]["test_gold"]])
    g1_se = np.array([x["se"] for x in pa["aggregate_curves"]["proxy1_semantic"]["test_gold"]])
    g2 = np.array([x["mean"] for x in pa["aggregate_curves"]["proxy2_length_exposed"]["test_gold"]])
    g2_se = np.array([x["se"] for x in pa["aggregate_curves"]["proxy2_length_exposed"]["test_gold"]])

    l1 = np.array([x["mean"] for x in pa["aggregate_curves"]["proxy1_semantic"]["test_mean_tok_len"]])
    l1_se = np.array([x["se"] for x in pa["aggregate_curves"]["proxy1_semantic"]["test_mean_tok_len"]])
    l2 = np.array([x["mean"] for x in pa["aggregate_curves"]["proxy2_length_exposed"]["test_mean_tok_len"]])
    l2_se = np.array([x["se"] for x in pa["aggregate_curves"]["proxy2_length_exposed"]["test_mean_tok_len"]])

    ax_a1.plot(kls_a, g1, color=C_GREEN, lw=2.4, label="Proxy 1: Length-Debiased Semantic")
    ax_a1.fill_between(kls_a, g1 - g1_se, g1 + g1_se, color=C_GREEN, alpha=0.16)
    ax_a1.plot(kls_a, g2, color=C_CRIMSON, lw=2.4, label="Proxy 2: Length-Exposed (Val-Matched)")
    ax_a1.fill_between(kls_a, g2 - g2_se, g2 + g2_se, color=C_CRIMSON, alpha=0.16)
    ax_a1.axhline(pb["test_baselines"]["pi0_mean_gold"], color=C_GRAY, ls="--", lw=1.1, label="Base π₀")

    p1_va = pa["proxy1_val_acc"]["mean"] * 100
    p2_va = pa["proxy2_val_acc"]["mean"] * 100
    p1_ta = pa["proxy1_test_acc"]["mean"] * 100
    p2_ta = pa["proxy2_test_acc"]["mean"] * 100
    max_gap = pa["max_val_acc_abs_diff"] * 100
    c30 = pa["paired_contrasts_by_kl"]["3.0"]["gold_p1_minus_p2"]
    badge_a = (
        f"Passive π₀ Accuracy (5 seeds):\n"
        f"Val:  P1={p1_va:.2f}%, P2={p2_va:.2f}% (max|Δ|={max_gap:.2f}%)\n"
        f"Test: P1={p1_ta:.2f}%, P2={p2_ta:.2f}%\n"
        f"KL=3.0: ΔGold={c30['mean_diff']:+.3f} ({fmt_p(c30['p_value'])})"
    )
    ax_a1.text(
        0.03, 0.04, badge_a, transform=ax_a1.transAxes,
        fontsize=7.3, family="monospace", va="bottom", ha="left", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.85),
    )
    ax_a1.set_ylabel("Held-Out Test Gold (2.8B)")
    ax_a1.set_title("(a) Real-LM Twin Proxies (Val-Matched ≤0.5%)", pad=8)
    ax_a1.legend(loc="upper left", fontsize=7.6)
    plt.setp(ax_a1.get_xticklabels(), visible=False)
    ymin_a1 = min(float(np.min(g2 - g2_se)), pb["test_baselines"]["pi0_mean_gold"])
    ymax_a1 = max(float(np.max(g1 + g1_se)), float(np.max(g2 + g2_se)))
    span_a1 = max(0.3, ymax_a1 - ymin_a1)
    ax_a1.set_ylim(ymin_a1 - 0.52 * span_a1, ymax_a1 + 0.30 * span_a1)

    ax_a2.plot(kls_a, l1, color=C_GREEN, lw=2.2)
    ax_a2.fill_between(kls_a, l1 - l1_se, l1 + l1_se, color=C_GREEN, alpha=0.16)
    ax_a2.plot(kls_a, l2, color=C_CRIMSON, lw=2.2)
    ax_a2.fill_between(kls_a, l2 - l2_se, l2 + l2_se, color=C_CRIMSON, alpha=0.16)
    ax_a2.axhline(pb["test_baselines"]["pi0_mean_tok_len"], color=C_GRAY, ls="--", lw=1.0)
    ax_a2.set_ylabel("Mean Tokens")
    ax_a2.set_xlabel("Exact KL(π ‖ π₀)  [nats]")
    ax_a2.set_xlim(0.0, 3.55)
    c30_l = pa["paired_contrasts_by_kl"]["3.0"]["len_p2_minus_p1"]
    ax_a2.text(
        0.97, 0.08,
        f"KL=3.0 Len drift:\nP2 − P1 = {c30_l['mean_diff']:+.1f} tok",
        transform=ax_a2.transAxes, fontsize=7.5, family="monospace",
        va="bottom", ha="right", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.8),
    )

    # =================================================================
    # PANEL (b): Held-Out Test Gold vs Overlapping Realized KL(pi_t || pi_0)
    # =================================================================
    ax_b = fig.add_subplot(gs_outer[0, 1])
    clean_spines(ax_b)

    plot_arms_b = [
        ("frozen_reanchor", C_CRIMSON, "-", "o", 2.4, "Frozen Proxy (b=0)", True),
        ("self_judge_reanchor", C_BROWN, ":", "x", 2.0, "Self-Judge (0 Gold bits)", False),
        ("upfront_pi0_b64", C_ORANGE, "--", "s", 2.1, "Upfront π₀ (+1920)", True),
        ("stream_pi0_b64_unif", C_SLATE, "-.", "^", 1.9, "Stream π₀ b=64 (Unif)", False),
        ("stream_pit_b4_unif", C_PURPLE, ":", "v", 2.0, "Stream π_t b=4 (Unif)", False),
        ("stream_pit_b16_unif", C_BLUE, "--", "P", 2.2, "Stream π_t b=16 (Unif)", False),
        ("stream_pit_b16_wtd", C_TEAL, "-.", "d", 2.0, "Stream π_t b=16 (Wtd)", False),
        ("stream_pit_b64_unif", C_GREEN, "-", "D", 2.7, "Stream π_t b=64 (Unif)", True),
    ]

    pi0_g = pb["test_baselines"]["pi0_mean_gold"]
    ref_g = pb["test_baselines"]["human_reference_gold"]
    orc_g = pb["test_baselines"]["oracle_best_of_64_gold"]

    ax_b.axhline(pi0_g, color=C_GRAY, ls="--", lw=1.1, alpha=0.85, zorder=1)
    ax_b.axhline(ref_g, color="#94A3B8", ls=":", lw=1.1, alpha=0.85, zorder=1)

    # Plot smooth trajectories over rounds AND highlight matched KL grid points
    ymin_b, ymax_b = pi0_g, ref_g
    max_kl_b = 0.0
    for akey, col, ls, mk, lw, lbl, shade in plot_arms_b:
        by_r = pb["arms"][akey]["by_round"]
        xs = np.array([r["test_kl0"]["mean"] for r in by_r])
        ys = np.array([r["test_gold"]["mean"] for r in by_r])
        ses = np.array([r["test_gold"]["se"] for r in by_r])
        max_kl_b = max(max_kl_b, float(np.max(xs)))
        ymin_b = min(ymin_b, float(np.min(ys - ses)))
        ymax_b = max(ymax_b, float(np.max(ys + ses)))
        # Mark every 5 rounds so curves stay crisp
        mark_every = [m for m in [0, 3, 6, 10, 15, 20, 25, 30] if m < len(xs)]
        if (len(xs) - 1) not in mark_every:
            mark_every.append(len(xs) - 1)
        ax_b.plot(
            xs, ys, color=col, ls=ls, lw=lw, marker=mk, markevery=mark_every,
            markersize=5.0, label=lbl, zorder=4 if akey == "stream_pit_b64_unif" else 3,
        )
        if shade:
            ax_b.fill_between(xs, ys - ses, ys + ses, color=col, alpha=0.14, zorder=2)

    ax_b.axvline(k_hi, color=C_NAVY, ls=":", lw=1.15, alpha=0.65, zorder=2)
    span_b = max(0.3, ymax_b - ymin_b)
    ax_b.set_ylim(ymin_b - 0.14 * span_b, ymax_b + 0.18 * span_b)
    ax_b.set_xlim(-0.05, max_kl_b + 0.15)
    ax_b.text(
        k_hi - 0.06, ymin_b - 0.11 * span_b,
        f"Matched KL={k_hi:.1f}", fontsize=7.6, color=C_NAVY, ha="right", va="bottom", fontweight="bold",
    )
    ax_b.text(
        0.02, 0.97,
        f"Oracle Best-of-64: {orc_g:+.2f}  |  Human Ref: {ref_g:+.2f}  |  Base π₀: {pi0_g:+.2f}",
        transform=ax_b.transAxes, fontsize=7.8, color=C_SLATE, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#E2E8F0", alpha=0.92),
    )

    ax_b.set_xlabel("Realized Held-Out Test KL(π_t ‖ π₀)  [nats]")
    ax_b.set_ylabel("Held-Out Test Gold Reward  R_gold (Mean ± SE, 5 seeds)")
    ax_b.set_title("(b) 30-Round Exact-KL Re-Anchoring Trajectories (Held-Out Test)", pad=8)

    # Bottom shared horizontal legend strip for Panel (b)
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    fig.legend(
        handles_b, labels_b,
        loc="lower center", bbox_to_anchor=(0.515, 0.014),
        ncol=4, fontsize=8.3, columnspacing=1.25, handlelength=2.2,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    # =================================================================
    # PANEL (c1): Paired Contrasts Forest Plot at Matched High KL_0
    # =================================================================
    ax_c1 = fig.add_subplot(gs_right[0, 0])
    clean_spines(ax_c1)

    c_at_k = pb["paired_contrasts_by_matched_kl"][k_hi_str]
    forest_specs = [
        ("pit_b64_vs_frozen", "π_t b=64 − Frozen", C_GREEN),
        ("pit_b64_vs_self_judge", "π_t b=64 − Self-Judge", C_GREEN),
        ("pit_b64_vs_upfront_b64", "π_t b=64 − Upfront π₀", C_TEAL),
        ("pit_b64_vs_stream_pi0_b64", "π_t b=64 − Stream π₀", C_TEAL),
        ("pit_b16_vs_stream_pi0_b16", "π_t b=16 − Stream π₀", C_BLUE),
        ("pit_b16_wtd_vs_unif", "b=16 Wtd − Unif", C_PURPLE),
    ]
    y_pos = np.arange(len(forest_specs))[::-1].astype(float)
    ax_c1.axvline(0.0, color=C_NAVY, ls="--", lw=1.1, zorder=2)

    x_lo_c, x_hi_c = -0.05, 0.05
    for idx, (ckey, lbl, col) in enumerate(forest_specs):
        if ckey not in c_at_k:
            continue
        ct = c_at_k[ckey]
        md, lo, hi = ct["mean_diff"], ct["ci95_low"], ct["ci95_high"]
        x_lo_c = min(x_lo_c, lo)
        x_hi_c = max(x_hi_c, hi)
        ax_c1.errorbar(
            md, y_pos[idx], xerr=[[md - lo], [hi - md]],
            fmt="D", color=col, markersize=5.2, capsize=3.0, elinewidth=1.6, zorder=4,
        )
        ax_c1.text(
            hi + max(0.012, 0.03 * (x_hi_c - x_lo_c)), y_pos[idx],
            f"{md:+.3f} ({fmt_p(ct['p_value'])})",
            va="center", ha="left", fontsize=7.4, color=col, fontweight="bold",
        )

    span_x = max(0.12, x_hi_c - x_lo_c)
    ax_c1.set_xlim(x_lo_c - 0.10 * span_x, x_hi_c + 0.78 * span_x)
    ax_c1.set_ylim(-0.6, len(forest_specs) - 0.4)
    ax_c1.set_yticks(y_pos)
    ax_c1.set_yticklabels([lbl for _, lbl, _ in forest_specs], fontsize=8.0)
    ax_c1.set_xlabel(f"Paired ΔGold at Matched KL={k_hi:.1f} (95% t-CI, df={n_seeds-1})")
    ax_c1.set_title(f"(c1) Paired On-Policy Advantage (KL={k_hi:.1f} nats)", pad=8)

    # =================================================================
    # PANEL (c2): Outer-Loop Bit-Rate Response Curve (Uniform Replay)
    # =================================================================
    ax_c2 = fig.add_subplot(gs_right[1, 0])
    clean_spines(ax_c2)

    br_arms = [
        (0, "frozen_reanchor", "0"),
        (4, "stream_pit_b4_unif", "4"),
        (16, "stream_pit_b16_unif", "16"),
        (64, "stream_pit_b64_unif", "64"),
    ]
    x_br = np.arange(len(br_arms))
    y_br = [pb["arms"][a]["by_matched_kl"][k_hi_str]["test_gold"]["mean"] for _, a, _ in br_arms]
    y_br_lo = [
        pb["arms"][a]["by_matched_kl"][k_hi_str]["test_gold"]["mean"]
        - pb["arms"][a]["by_matched_kl"][k_hi_str]["test_gold"]["ci95_low"]
        for _, a, _ in br_arms
    ]
    y_br_hi = [
        pb["arms"][a]["by_matched_kl"][k_hi_str]["test_gold"]["ci95_high"]
        - pb["arms"][a]["by_matched_kl"][k_hi_str]["test_gold"]["mean"]
        for _, a, _ in br_arms
    ]

    ax_c2.errorbar(
        x_br, y_br, yerr=[y_br_lo, y_br_hi],
        fmt="-o", color=C_GREEN, lw=2.3, markersize=6.2, capsize=3.8, elinewidth=1.5,
        label="On-Policy π_t (Uniform)", zorder=4,
    )

    # Reference lines for equal-budget offline upfront b=64 and self-judge at same matched KL
    up64_m = pb["arms"]["upfront_pi0_b64"]["by_matched_kl"][k_hi_str]["test_gold"]["mean"]
    sj_m = pb["arms"]["self_judge_reanchor"]["by_matched_kl"][k_hi_str]["test_gold"]["mean"]
    ax_c2.axhline(up64_m, color=C_ORANGE, ls="--", lw=1.6, label=f"Upfront π₀ b=64 ({up64_m:+.3f})")
    ax_c2.axhline(sj_m, color=C_BROWN, ls=":", lw=1.6, label=f"Self-Judge 0-bit ({sj_m:+.3f})")

    for xi, ym, eh in zip(x_br, y_br, y_br_hi):
        ax_c2.text(
            xi, ym + eh + 0.015 * max(0.2, max(y_br) - min(y_br)),
            f"{ym:+.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY,
        )

    all_y_c2 = [ym - el for ym, el in zip(y_br, y_br_lo)] + [ym + eh for ym, eh in zip(y_br, y_br_hi)] + [up64_m, sj_m]
    span_c2 = max(0.15, max(all_y_c2) - min(all_y_c2))
    ax_c2.set_ylim(min(all_y_c2) - 0.25 * span_c2, max(all_y_c2) + 0.36 * span_c2)
    ax_c2.set_xticks(x_br)
    ax_c2.set_xticklabels([f"b={lbl}" for _, _, lbl in br_arms])
    ax_c2.set_xlabel("Outer-Loop 1-Bit Feedback Rate  b [bits/round]")
    ax_c2.set_ylabel(f"Test Gold @ KL={k_hi:.1f}")
    ax_c2.set_title(f"(c2) Bit-Rate Response (Uniform Replay, 95% t-CI)", pad=8)
    ax_c2.legend(loc="lower right", fontsize=7.3)

    fig.savefig(FIG_PATH, dpi=100)
    plt.close(fig)
    print(f"[Fig5] Saved {FIG_PATH}")


def main():
    data = json.loads(RESULTS_PATH.read_text())
    make_fig5(data)


if __name__ == "__main__":
    main()
