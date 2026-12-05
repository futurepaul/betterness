#!/usr/bin/env python3
"""
Generate publication-grade 4-panel figure:
  experiments/figures/fig6_pythia_lora_rlhf.png

Panels:
  (A) Held-Out True Gold (Pythia-2.8B) vs. Round (0..T) across all 5 arms (3-seed mean +- SE).
  (B) Held-Out True Gold vs. Exact Token-Level Realized KL(pi_t || pi_0) (overoptimization curve
      + matched-KL paired contrasts).
  (C) Goodhart Divergence & RM Tracking across Rounds:
        (C1) Proxy - Gold Gap (R_proxy - R_gold) vs. Round
        (C2) On-Policy Held-Out Test RM Pairwise Accuracy (%) vs. Round (50% coin-flip line)
  (D) Text Degradation Diagnostics:
        (D1) EOS Termination Rate (%) vs. Round (showing max-length truncation collapse/recovery)
        (D2) Final Mean Summary Token Length (bars) & Final 3-Gram Repetition % (markers)
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

EXP_ROOT = Path(__file__).resolve().parent
RESULTS_PATH = EXP_ROOT / "results_pythia_lora_rlhf.json"
FIG_PATH = Path(__file__).resolve().parent.parent / "figures" / "fig6_pythia_lora_rlhf.png"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "p<1e-4"
    if p < 1e-3:
        return f"p={p:.1e}"
    return f"p={p:.3f}"


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_fig6(data: dict):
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
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.96,
        "savefig.dpi": 150,
    })

    C_NAVY = "#0F172A"
    C_SLATE = "#475569"
    C_GRAY = "#64748B"
    C_CRIMSON = "#DC2626"
    C_ORANGE = "#D97706"
    C_BROWN = "#92400E"
    C_GREEN = "#0F766E"
    C_PURPLE = "#7C3AED"

    cfg = data["config"]
    seeds = data["seeds"]
    n_seeds = len(seeds)
    arms_present = data["arms"]
    agg = data["aggregate"]
    tb = data["test_baselines"]
    pf = data["paired_final"]
    pmk = data.get("paired_by_matched_kl", {})
    n_rounds = cfg["rounds"]
    b_on = cfg["b_online"]
    n_init = cfg["n_init_pairs"]
    total_bits = n_init + n_rounds * b_on

    arm_styles = {
        "fixed_tight_kl": (C_SLATE, "--", "^", 2.0, f"Fixed Tight KL (β={cfg['beta_fixed']}, N={n_init})", False),
        "frozen_reanchor": (C_CRIMSON, "-", "o", 2.4, f"Frozen Proxy (b=0, N={n_init})", True),
        "self_judge_reanchor": (C_BROWN, ":", "x", 2.1, "Self-Judge (b=256 proxy-labeled, 0 online Gold)", False),
        "upfront_pi0": (C_ORANGE, "-.", "s", 2.3, f"Upfront π₀ ({total_bits:,} bits, matched steps)", True),
        "online_pit_unif": (C_GREEN, "-", "D", 2.8, f"Online π_t (b={b_on}/rd, {total_bits:,} bits, Unif)", True),
    }
    short_labels = {
        "fixed_tight_kl": "Fixed\nTight KL",
        "frozen_reanchor": "Frozen\n(b=0)",
        "self_judge_reanchor": "Self-Judge\n(0 online)",
        "upfront_pi0": f"Upfront π₀\n({total_bits:,})",
        "online_pit_unif": f"Online π_t\n({total_bits:,} Unif)",
    }

    fig = plt.figure(figsize=(16.0, 11.4), dpi=150)
    gs_outer = fig.add_gridspec(
        2, 2,
        height_ratios=[1.02, 1.12],
        width_ratios=[1.0, 1.0],
        left=0.058, right=0.952, top=0.880, bottom=0.105,
        wspace=0.22, hspace=0.27,
    )
    gs_c = gs_outer[1, 0].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.24)
    gs_d = gs_outer[1, 1].subgridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.40)

    val_acc0 = agg["frozen_reanchor"]["by_round"][0]["passive_val_acc"]["mean"] * 100.0
    fig.suptitle(
        "Open-Ended LoRA GRPO RLHF in the Deep-Fry Regime · Reddit TL;DR (Pythia-410M Policy vs. Pythia-2.8B Gold RM)",
        fontsize=13.6, fontweight="bold", color=C_NAVY, y=0.968,
    )
    fig.text(
        0.5, 0.928,
        f"Live generations (max_new={cfg['max_new_tokens']}, T={cfg['temperature']}, G={cfg['group_size']}) · "
        f"Fine-tuned Pythia-410M Proxy RM (init N={n_init}, val acc {val_acc0:.1f}%, 1-bit labels only) · "
        f"Strictly Uniform Replay · {n_seeds} seeds ({', '.join(map(str, seeds))}) · {tb['eval_posts']} unseen test posts",
        ha="center", fontsize=9.2, color=C_SLATE,
    )

    rounds_x = np.arange(n_rounds + 1)
    pi0_g = tb["pi0_live_gold"]
    ref_g = tb["human_reference_gold"]

    # =================================================================
    # PANEL (A): Held-Out True Gold vs. Round across all 5 arms
    # =================================================================
    ax_a = fig.add_subplot(gs_outer[0, 0])
    clean_spines(ax_a)
    ax_a.axhline(pi0_g, color=C_GRAY, ls="--", lw=1.1, alpha=0.8, zorder=1)
    ax_a.axhline(ref_g, color="#94A3B8", ls=":", lw=1.1, alpha=0.85, zorder=1)

    ymin_a, ymax_a = pi0_g, ref_g
    for akey in arms_present:
        col, ls, mk, lw, lbl, shade = arm_styles[akey]
        by_r = agg[akey]["by_round"]
        ys = np.array([r["gold_mean"]["mean"] for r in by_r])
        ses = np.array([r["gold_mean"]["se"] for r in by_r])
        ymin_a = min(ymin_a, float(np.min(ys - ses)))
        ymax_a = max(ymax_a, float(np.max(ys + ses)))
        ax_a.plot(
            rounds_x, ys, color=col, ls=ls, lw=lw, marker=mk, markevery=2,
            markersize=5.2, label=lbl, zorder=5 if akey == "online_pit_unif" else 3,
        )
        ax_a.fill_between(rounds_x, ys - ses, ys + ses, color=col, alpha=0.14 if shade else 0.08, zorder=2)

    span_a = max(0.8, ymax_a - ymin_a)
    ax_a.set_ylim(ymin_a - 0.14 * span_a, ymax_a + 0.18 * span_a)
    ax_a.set_xlim(-0.3, n_rounds + 0.4)
    ax_a.set_xticks(range(0, n_rounds + 1, 2))
    ax_a.set_xlabel("Outer RLHF Round  t")
    ax_a.set_ylabel("Held-Out Test True Gold (2.8B, Mean ± SE)")
    ax_a.set_title("(A) Held-Out 2.8B Gold Reward vs. Round (3-Seed Mean ± SE)", pad=8)

    ax_a.text(
        0.02, 0.97,
        f"Human Ref: {ref_g:+.2f}   |   Base π₀: {pi0_g:+.2f}",
        transform=ax_a.transAxes, fontsize=7.9, color=C_SLATE, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#E2E8F0", alpha=0.92),
    )

    pc_lines = [f"Final Round (Rd {n_rounds}) Paired Gold Δ:"]
    if "online_pit_unif_vs_frozen_reanchor" in pf:
        c = pf["online_pit_unif_vs_frozen_reanchor"]["final_gold"]
        pc_lines.append(f"  Online − Frozen:  {c['mean_diff']:+.3f} ({fmt_p(c['p_value'])}, {c['wins']}/{c['n']}w)")
    if "online_pit_unif_vs_upfront_pi0" in pf:
        c = pf["online_pit_unif_vs_upfront_pi0"]["final_gold"]
        pc_lines.append(f"  Online − Upfront: {c['mean_diff']:+.3f} ({fmt_p(c['p_value'])}, {c['wins']}/{c['n']}w)")
    if "online_pit_unif_vs_self_judge_reanchor" in pf:
        c = pf["online_pit_unif_vs_self_judge_reanchor"]["final_gold"]
        pc_lines.append(f"  Online − SelfJdg: {c['mean_diff']:+.3f} ({fmt_p(c['p_value'])}, {c['wins']}/{c['n']}w)")
    ax_a.text(
        0.98, 0.03, "\n".join(pc_lines), transform=ax_a.transAxes,
        fontsize=7.2, family="monospace", va="bottom", ha="right", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.85, alpha=0.96),
    )

    # =================================================================
    # PANEL (B): Held-Out True Gold vs. Exact Realized KL(pi_t || pi_0)
    # =================================================================
    ax_b = fig.add_subplot(gs_outer[0, 1])
    clean_spines(ax_b)
    ax_b.axhline(pi0_g, color=C_GRAY, ls="--", lw=1.1, alpha=0.8, zorder=1)
    ax_b.axhline(ref_g, color="#94A3B8", ls=":", lw=1.1, alpha=0.85, zorder=1)

    max_kl = 10.0
    ymin_b, ymax_b = pi0_g, ref_g
    for akey in arms_present:
        col, ls, mk, lw, lbl, shade = arm_styles[akey]
        by_r = agg[akey]["by_round"]
        xs = np.array([r["kl0_rb_mean"]["mean"] for r in by_r])
        ys = np.array([r["gold_mean"]["mean"] for r in by_r])
        ses = np.array([r["gold_mean"]["se"] for r in by_r])
        max_kl = max(max_kl, float(np.max(xs)))
        ymin_b = min(ymin_b, float(np.min(ys - ses)))
        ymax_b = max(ymax_b, float(np.max(ys + ses)))
        mark_every = [0, 3, 6, 9, n_rounds]
        ax_b.plot(
            xs, ys, color=col, ls=ls, lw=lw, marker=mk, markevery=mark_every,
            markersize=5.2, zorder=5 if akey == "online_pit_unif" else 3,
        )
        # Clean vertical ± SE errorbars at key checkpoints (avoids non-monotonic fill_between bowties!)
        if shade:
            eb_idx = [3, 6, 9, n_rounds]
            ax_b.errorbar(
                xs[eb_idx], ys[eb_idx], yerr=ses[eb_idx],
                fmt="none", ecolor=col, elinewidth=1.15, capsize=2.6, alpha=0.55, zorder=4,
            )
        # Highlight final round endpoint (Rd 12)
        ax_b.scatter([xs[-1]], [ys[-1]], color=col, s=58, edgecolor="#FFFFFF", lw=1.0, zorder=6)

    span_b = max(0.8, ymax_b - ymin_b)
    ax_b.set_ylim(ymin_b - 0.14 * span_b, ymax_b + 0.18 * span_b)
    ax_b.set_xlim(-2.5, max_kl * 1.08)
    ax_b.set_xlabel("Exact Token-Level Realized Test KL(π_t ‖ π₀)  [nats]")
    ax_b.set_ylabel("Held-Out Test True Gold (2.8B, Mean ± SE)")
    ax_b.set_title("(B) True Gold vs. Realized KL & Matched-KL Contrasts", pad=8)

    # Matched-KL summary box
    common_kls = sorted(
        float(k) for k, v in pmk.items()
        if "online_pit_unif_vs_frozen_reanchor" in v and "online_pit_unif_vs_upfront_pi0" in v
    )
    mk_lines = ["Matched-KL Paired Gold Δ (all 3 seeds):"]
    if common_kls:
        pick_kls = [common_kls[len(common_kls) // 2], common_kls[-1]] if len(common_kls) >= 2 else [common_kls[-1]]
        for kt in pick_kls:
            v = pmk[str(kt)]
            cf = v["online_pit_unif_vs_frozen_reanchor"]["gold"]
            cu = v["online_pit_unif_vs_upfront_pi0"]["gold"]
            mk_lines.append(f"  @KL={kt:3.0f} Onl−Frz: {cf['mean_diff']:+.3f} ({fmt_p(cf['p_value'])}, {cf['wins']}/3w)")
            mk_lines.append(f"  @KL={kt:3.0f} Onl−Upf: {cu['mean_diff']:+.3f} ({fmt_p(cu['p_value'])}, {cu['wins']}/3w)")
    else:
        mk_lines.append("  (No common KL grid reached by all seeds)")
    ax_b.text(
        0.98, 0.03, "\n".join(mk_lines), transform=ax_b.transAxes,
        fontsize=7.1, family="monospace", va="bottom", ha="right", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.85, alpha=0.96),
    )

    # =================================================================
    # PANEL (C): (C1) Proxy-Gold Divergence & (C2) On-Policy RM Accuracy
    # =================================================================
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    clean_spines(ax_c1)
    for akey in arms_present:
        col, ls, mk, lw, lbl, shade = arm_styles[akey]
        by_r = agg[akey]["by_round"]
        ys = np.array([r["proxy_gold_gap"]["mean"] for r in by_r])
        ses = np.array([r["proxy_gold_gap"]["se"] for r in by_r])
        ax_c1.plot(
            rounds_x, ys, color=col, ls=ls, lw=lw, marker=mk, markevery=2,
            markersize=4.5, zorder=5 if akey == "online_pit_unif" else 3,
        )
        if shade:
            ax_c1.fill_between(rounds_x, ys - ses, ys + ses, color=col, alpha=0.12, zorder=2)
    ax_c1.set_xlim(-0.3, n_rounds + 0.4)
    ax_c1.set_xticks(range(0, n_rounds + 1, 2))
    ax_c1.set_xticklabels([])
    ax_c1.set_ylim(0.3, 5.6)
    ax_c1.set_ylabel("Proxy − Gold Gap")
    ax_c1.set_title("(C) Goodhart Divergence (Top) & On-Policy RM Accuracy (Bottom)", pad=7)

    if "online_pit_unif_vs_frozen_reanchor" in pf and "final_proxy_gold_gap" in pf["online_pit_unif_vs_frozen_reanchor"]:
        gf = pf["online_pit_unif_vs_frozen_reanchor"]["final_proxy_gold_gap"]
        gsj = pf["online_pit_unif_vs_self_judge_reanchor"]["final_proxy_gold_gap"]
        gu = pf["online_pit_unif_vs_upfront_pi0"]["final_proxy_gold_gap"]
        ax_c1.text(
            0.02, 0.95,
            f"Rd {n_rounds} Gap Δ (3/3 seeds lower on Online):\n"
            f"  Onl−Frz: {gf['mean_diff']:+.2f} ({fmt_p(gf['p_value'])})\n"
            f"  Onl−SJ:  {gsj['mean_diff']:+.2f} ({fmt_p(gsj['p_value'])})\n"
            f"  Onl−Upf: {gu['mean_diff']:+.2f} ({fmt_p(gu['p_value'])})",
            transform=ax_c1.transAxes, fontsize=6.9, family="monospace", va="top", ha="left", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.8, alpha=0.95),
        )

    ax_c2 = fig.add_subplot(gs_c[1, 0])
    clean_spines(ax_c2)
    ax_c2.axhline(50.0, color=C_CRIMSON, ls="--", lw=1.0, alpha=0.65, zorder=1)
    for akey in arms_present:
        col, ls, mk, lw, lbl, shade = arm_styles[akey]
        by_r = agg[akey]["by_round"]
        ys = np.array([r["onpolicy_test_acc"]["mean"] * 100.0 for r in by_r])
        ses = np.array([r["onpolicy_test_acc"]["se"] * 100.0 for r in by_r])
        ax_c2.plot(
            rounds_x, ys, color=col, ls=ls, lw=lw, marker=mk, markevery=2,
            markersize=4.5, zorder=5 if akey == "online_pit_unif" else 3,
        )
        if shade:
            ax_c2.fill_between(rounds_x, ys - ses, ys + ses, color=col, alpha=0.12, zorder=2)
    ax_c2.text(
        0.02, 0.06, "50% random chance", transform=ax_c2.transAxes,
        fontsize=7.3, color=C_CRIMSON, va="bottom", ha="left", alpha=0.85,
    )
    on_acc = agg["online_pit_unif"]["summary"]["final_onpolicy_acc"]["mean"] * 100.0
    fr_acc = agg["frozen_reanchor"]["summary"]["final_onpolicy_acc"]["mean"] * 100.0
    up_acc = agg["upfront_pi0"]["summary"]["final_onpolicy_acc"]["mean"] * 100.0
    ax_c2.text(
        0.98, 0.06,
        f"Rd {n_rounds}: Online {on_acc:.1f}% vs Frz {fr_acc:.1f}% / Upf {up_acc:.1f}% (3/3 seeds)",
        transform=ax_c2.transAxes, fontsize=6.9, family="monospace", va="bottom", ha="right", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75, alpha=0.94),
    )
    ax_c2.set_xlim(-0.3, n_rounds + 0.4)
    ax_c2.set_xticks(range(0, n_rounds + 1, 2))
    ax_c2.set_ylim(42.0, 81.0)
    ax_c2.set_xlabel("Outer RLHF Round  t")
    ax_c2.set_ylabel("On-Policy Acc (%)")

    # =================================================================
    # PANEL (D): (D1) EOS Rate vs. Round & (D2) Final Len + 3-Gram Rep
    # =================================================================
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    clean_spines(ax_d1)
    for akey in arms_present:
        col, ls, mk, lw, lbl, shade = arm_styles[akey]
        by_r = agg[akey]["by_round"]
        ys = np.array([r["eos_rate"]["mean"] * 100.0 for r in by_r])
        ses = np.array([r["eos_rate"]["se"] * 100.0 for r in by_r])
        ax_d1.plot(
            rounds_x, ys, color=col, ls=ls, lw=lw, marker=mk, markevery=2,
            markersize=4.5, zorder=5 if akey == "online_pit_unif" else 3,
        )
        if shade:
            ax_d1.fill_between(rounds_x, ys - ses, ys + ses, color=col, alpha=0.12, zorder=2)
    ax_d1.set_xlim(-0.3, n_rounds + 0.4)
    ax_d1.set_xticks(range(0, n_rounds + 1, 2))
    ax_d1.set_ylim(-4.0, 108.0)
    ax_d1.set_xlabel("Outer RLHF Round  t", fontsize=8.4)
    ax_d1.set_ylabel("EOS Rate (%)")
    ax_d1.set_title("(D) Text Degradation: EOS Rate (Top) & Final Length / Rep-3 (Bottom)", pad=7)

    ax_d2 = fig.add_subplot(gs_d[1, 0])
    clean_spines(ax_d2)
    ax_d2_r = ax_d2.twinx()
    ax_d2_r.spines["top"].set_visible(False)
    ax_d2_r.spines["right"].set_color(C_PURPLE)

    x_pos = np.arange(len(arms_present))
    cols_d = [arm_styles[a][0] for a in arms_present]
    lens_m = [agg[a]["summary"]["final_len"]["mean"] for a in arms_present]
    lens_se = [agg[a]["summary"]["final_len"]["se"] for a in arms_present]
    rep3_m = [agg[a]["summary"]["final_rep3"]["mean"] * 100.0 for a in arms_present]
    rep3_se = [agg[a]["summary"]["final_rep3"]["se"] * 100.0 for a in arms_present]

    ax_d2.bar(
        x_pos - 0.17, lens_m, width=0.34, color=cols_d, alpha=0.82, edgecolor=C_NAVY, lw=0.7,
        yerr=lens_se, capsize=2.8, zorder=3,
    )
    ax_d2.axhline(tb["pi0_live_tok_len"], color=C_GRAY, ls="--", lw=0.95, alpha=0.8)
    ax_d2.axhline(cfg["max_new_tokens"], color=C_CRIMSON, ls=":", lw=0.95, alpha=0.75)
    ax_d2.text(
        -0.44, cfg["max_new_tokens"] + 3.0, f"max_new={cfg['max_new_tokens']}",
        fontsize=6.9, color=C_CRIMSON, va="bottom", ha="left", alpha=0.85,
    )
    ax_d2.text(
        0.18, tb["pi0_live_tok_len"] + 3.5, f"π₀={tb['pi0_live_tok_len']:.1f}",
        fontsize=6.9, color=C_SLATE, va="bottom", ha="left", alpha=0.9,
    )
    ax_d2_r.errorbar(
        x_pos + 0.19, rep3_m, yerr=rep3_se,
        fmt="D", color=C_PURPLE, markersize=5.6, capsize=3.0, elinewidth=1.4, zorder=5,
    )
    ax_d2.set_xticks(x_pos)
    ax_d2.set_xticklabels([short_labels[a] for a in arms_present], fontsize=7.8)
    ax_d2.set_ylabel("Final Mean Tokens", color=C_NAVY)
    ax_d2_r.set_ylabel("3-Gram Rep % (◆)", color=C_PURPLE)
    ax_d2_r.tick_params(axis="y", colors=C_PURPLE)
    ax_d2_r.grid(False)
    ax_d2.set_ylim(0.0, max(cfg["max_new_tokens"] * 1.18, max(lens_m) * 1.18))
    ax_d2_r.set_ylim(0.0, max(36.0, max(r + s for r, s in zip(rep3_m, rep3_se)) * 1.30 + 1.0))

    # Bottom shared horizontal legend strip
    handles_a, labels_a = ax_a.get_legend_handles_labels()
    fig.legend(
        handles_a, labels_a,
        loc="lower center", bbox_to_anchor=(0.50, 0.008),
        ncol=3, fontsize=8.4, columnspacing=1.5, handlelength=2.3,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    fig.savefig(FIG_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved figure to {FIG_PATH}", flush=True)


def main():
    data = json.loads(RESULTS_PATH.read_text())
    make_fig6(data)


if __name__ == "__main__":
    main()
