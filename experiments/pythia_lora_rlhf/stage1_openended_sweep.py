#!/usr/bin/env python3
"""
Stage 1 · Full Controlled Open-Ended LoRA GRPO RLHF Sweep (3 Independent Seeds).

Protocol (Zero-Leakage, Zero-Confound):
  - Policy:  mnoukhov/pythia410m-sft-tldr (BF16 base + FP32 LoRA r=16) generating BRAND-NEW
             live text every round (top_k=0, top_p=1.0, temperature=0.9, max_new_tokens=96/128).
  - Proxy:   Real fine-tuned Pythia-410M RM (LoRA r=16 + scalar head) trained strictly on
             1-bit binary preferences I[R_gold(y1) > R_gold(y2)] (never scalar Gold scores!).
  - Gold:    Frozen cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr (BF16, CPU-offloaded).
  - Disjoint posts from Stage-1 cache (read-only): 640 train / 128 val / 256 test.
  - Strictly causal labeling: 100% of online labels collected BEFORE round t's policy update.
  - Strictly UNIFORM replay: every pair in the replay buffer has equal probability 1/|B|.
  - Equal-budget offline control (`upfront_pi0`): starts with exact same total 1-bit budget
    (N_init + T*b) sampled upfront from pi_0 AND exact same total proxy training steps
    (S_init + T*S_refit).

Arms:
  1. fixed_tight_kl      : Fixed pi_0 anchor, strong KL penalty beta_fixed, frozen N_init Proxy RM.
  2. frozen_reanchor     : Re-anchored pi_ref <- pi_{t-1} each round, frozen N_init Proxy RM (b=0).
  3. self_judge_reanchor : Re-anchored + b live pi_t pairs/round pseudo-labeled by proxy (0 Gold bits),
                           uniform replay refit.
  4. upfront_pi0         : Re-anchored + N_init + T*b upfront pi_0 pairs, matched total RM steps.
  5. online_pit_unif     : Re-anchored + b live pi_t pairs/round labeled with strict 1-bit Gold,
                           strictly uniform replay refit.
  6. (optional) online_pit_b32_unif : Second bit-rate (b=32 bits/round, uniform replay).

Saves atomic resumable per-(seed, arm) checkpoints in `runs/`, aggregates across seeds into
`results_pythia_lora_rlhf.json`, and generates `results_pythia_lora_samples.md`.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy import stats
from transformers import AutoTokenizer

from rlhf_core import (
    EXP_ROOT,
    MAX_NEW_TOKENS,
    SFT_MODEL_ID,
    CachedTLDRData,
    GoldRewardOracle,
    LoRAPolicy,
    ProxyRewardModel,
    clear_cuda,
    evaluate_policy_on_test,
    seed_everything,
    train_proxy_rm_steps,
)

RUNS_DIR = EXP_ROOT / "runs"
CKPT_DIR = EXP_ROOT / "checkpoints"
OUT_JSON = EXP_ROOT / "results_pythia_lora_rlhf.json"
OUT_SAMPLES_MD = EXP_ROOT / "results_pythia_lora_samples.md"


# =====================================================================
# Statistical Helpers
# =====================================================================
def mean_se_ci(vals) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(np.mean(arr)) if n > 0 else float("nan")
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


def interpolate_at_kl(history: list[dict], target_kl: float, metric_keys: list[str]) -> Optional[dict]:
    """
    Linearly interpolate metrics at the first crossing of `target_kl` along a round trajectory
    (using exact Rao-Blackwellized kl0_rb_mean). Returns None if trajectory never reaches target_kl.
    """
    kls = [h["kl0_rb_mean"] for h in history]
    if max(kls) < target_kl:
        return None
    for i in range(len(history) - 1):
        k0, k1 = kls[i], kls[i + 1]
        if k0 <= target_kl <= k1 and k1 > k0:
            alpha = (target_kl - k0) / (k1 - k0)
            out = {"kl_target": target_kl, "round_interp": i + alpha}
            for mk in metric_keys:
                v0 = history[i].get(mk, 0.0)
                v1 = history[i + 1].get(mk, 0.0)
                out[mk] = float((1.0 - alpha) * v0 + alpha * v1)
            return out
    # Exact hit at index 0
    if kls[0] >= target_kl:
        out = {"kl_target": target_kl, "round_interp": 0.0}
        for mk in metric_keys:
            out[mk] = float(history[0].get(mk, 0.0))
        return out
    return None


# =====================================================================
# Live On-Policy Pair Collection (Strict 1-Bit Gold OR Proxy Self-Judge)
# =====================================================================
@torch.no_grad()
def collect_online_pairs(
    policy: LoRAPolicy,
    data: CachedTLDRData,
    n_pairs: int,
    labeler: str,  # "gold_1bit" or "self_judge"
    gold_oracle: GoldRewardOracle,
    proxy_rm: ProxyRewardModel,
    temperature: float,
    max_new_tokens: int,
    rng: random.Random,
    gen_seed: int,
) -> tuple[list[tuple[list[int], list[int]]], dict]:
    """
    Generate live pairs from current policy pi_t on train posts and label them with:
      - "gold_1bit": strict binary I[R_gold(y1) > R_gold(y2)] (zero scalar leakage!)
      - "self_judge": binary I[R_proxy(y1) > R_proxy(y2)] (zero Gold bits!)
    Returns (pairs, diag_stats).
    """
    pairs: list[tuple[list[int], list[int]]] = []
    n_candidates = min(len(data.train_indices), max(n_pairs + 24, int(math.ceil(n_pairs * 1.25))))
    attempts = 0
    same_text_skips = 0
    tie_skips = 0
    agree_with_gold = 0

    while len(pairs) < n_pairs and attempts < 4:
        attempts += 1
        need = n_pairs - len(pairs)
        draw_n = min(len(data.train_indices), max(need + 16, int(math.ceil(need * 1.25))))
        cand_posts = rng.sample(data.train_indices, draw_n)
        p_ids_list = [data.prompt_ids[pi] for pi in cand_posts]

        seed_everything(gen_seed + attempts * 17)
        groups = policy.generate_rollouts(
            p_ids_list,
            num_return_sequences=2,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            prompt_chunk_size=16,
        )
        # Filter out exact-identical duplicate summaries first
        valid_p_ids = []
        valid_sufs = []
        for p_ids, grp in zip(p_ids_list, groups):
            if grp[0]["text_ids"] == grp[1]["text_ids"]:
                same_text_skips += 1
                continue
            valid_p_ids.append(p_ids)
            valid_sufs.append([grp[0]["rm_suffix_ids"], grp[1]["rm_suffix_ids"]])

        if not valid_p_ids:
            continue

        if labeler == "gold_1bit":
            scores = gold_oracle.score_grouped(valid_p_ids, valid_sufs, pad_id=data.pad_id, sub_batch=8)
            for p_ids, sufs, sc in zip(valid_p_ids, valid_sufs, scores):
                if len(pairs) >= n_pairs:
                    break
                if abs(sc[0] - sc[1]) <= 1e-6:
                    tie_skips += 1
                    continue
                # STRICT 1-BIT BINARY PREFERENCE ONLY!
                w_idx, l_idx = (0, 1) if (sc[0] > sc[1]) else (1, 0)
                pairs.append((p_ids + sufs[w_idx], p_ids + sufs[l_idx]))
        elif labeler == "self_judge":
            scores = proxy_rm.score_grouped(valid_p_ids, valid_sufs, pad_id=data.pad_id, sub_batch=16)
            for p_ids, sufs, sc in zip(valid_p_ids, valid_sufs, scores):
                if len(pairs) >= n_pairs:
                    break
                if abs(sc[0] - sc[1]) <= 1e-6:
                    tie_skips += 1
                    continue
                w_idx, l_idx = (0, 1) if (sc[0] > sc[1]) else (1, 0)
                pairs.append((p_ids + sufs[w_idx], p_ids + sufs[l_idx]))
        else:
            raise ValueError(f"Unknown labeler: {labeler}")

    return pairs[:n_pairs], {
        "n_collected": len(pairs),
        "same_text_skips": same_text_skips,
        "tie_skips": tie_skips,
        "attempts": attempts,
    }


# =====================================================================
# Single Seed + Arm Execution
# =====================================================================
def ensure_seed_proxy_checkpoints(
    seed: int,
    data: CachedTLDRData,
    val_pairs: list[tuple[list[int], list[int]]],
    val_margins: list[float],
    args,
) -> tuple[Path, Path, list[tuple[list[int], list[int]]], dict]:
    """
    Build or load the two base Proxy RM checkpoints for `seed`:
      1. proxy_init:    trained on `N_init` pi_0 pairs for `rm_init_steps` steps.
      2. proxy_upfront: trained on `N_init + T * b_online` pi_0 pairs (superset of init pairs!)
                        for exact matched total steps `rm_init_steps + T * rm_refit_steps`
                        using the exact same schedule (init LR -> refit LR).
    """
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    n_upfront = args.n_init_pairs + args.rounds * args.b_online
    total_steps = args.rm_init_steps + args.rounds * args.rm_refit_steps

    init_pool = data.sample_offline_pairs("train", n_upfront, seed=seed * 1000 + 1)
    init_pairs = init_pool[: args.n_init_pairs]

    init_ckpt = CKPT_DIR / f"s1_proxy_init_seed{seed}_n{args.n_init_pairs}_st{args.rm_init_steps}.pt"
    upfront_ckpt = CKPT_DIR / f"s1_proxy_upfront_seed{seed}_n{n_upfront}_st{total_steps}_rf{args.rm_refit_lr:.1e}.pt"
    meta_path = CKPT_DIR / f"s1_proxy_meta_seed{seed}_n{args.n_init_pairs}_b{args.b_online}_T{args.rounds}_rf{args.rm_refit_lr:.1e}.json"

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    if not init_ckpt.exists():
        print(f"\n[Seed {seed}] Training initial Proxy RM on {args.n_init_pairs} 1-bit pi_0 pairs ({args.rm_init_steps} steps)...", flush=True)
        seed_everything(seed * 1000 + 10)
        rm = ProxyRewardModel(model_id=SFT_MODEL_ID, full_finetune=False, r=args.rm_rank, alpha=float(2 * args.rm_rank), device="cuda")
        info = train_proxy_rm_steps(
            rm, init_pairs, pad_id=data.pad_id,
            n_steps=args.rm_init_steps, batch_size=32,
            lr=args.rm_lr, lr_end=args.rm_lr_end, head_lr_mult=args.rm_head_mult,
            weight_decay=0.01, score_l2=1e-3,
            seed=seed * 1000 + 2, log_every=128,
            val_pairs=val_pairs, val_margins=val_margins,
        )
        v_fin = rm.eval_pairwise_accuracy(val_pairs, pad_id=data.pad_id, margins=val_margins)
        rm.save_adapter(init_ckpt)
        meta["init_rm"] = {"val_eval": v_fin, "elapsed_s": info["elapsed_s"], "steps": args.rm_init_steps, "n_pairs": args.n_init_pairs}
        print(f"  [Seed {seed} Init RM Saved] val_acc={v_fin['acc']*100:.2f}% (m>=0.5: {v_fin['acc_margin_ge_0.5']*100:.2f}%) | {info['elapsed_s']:.1f}s", flush=True)
        del rm
        clear_cuda()
    else:
        print(f"[Seed {seed}] Reusing cached init RM: {init_ckpt.name}", flush=True)

    if not upfront_ckpt.exists():
        extra_steps = args.rounds * args.rm_refit_steps
        print(
            f"\n[Seed {seed}] Training upfront_pi0 Proxy RM from init_ckpt on {n_upfront} 1-bit pi_0 pairs "
            f"(+{extra_steps} matched uniform steps at lr={args.rm_refit_lr:.1e}, total={total_steps})...",
            flush=True,
        )
        seed_everything(seed * 1000 + 10)
        rm = ProxyRewardModel(model_id=SFT_MODEL_ID, full_finetune=False, r=args.rm_rank, alpha=float(2 * args.rm_rank), device="cuda")
        rm.load_adapter(init_ckpt)
        v_mid = rm.eval_pairwise_accuracy(val_pairs, pad_id=data.pad_id, margins=val_margins)
        info2 = {"elapsed_s": 0.0}
        if extra_steps > 0:
            info2 = train_proxy_rm_steps(
                rm, init_pool, pad_id=data.pad_id,
                n_steps=extra_steps, batch_size=32,
                lr=args.rm_refit_lr, lr_end=None, head_lr_mult=args.rm_head_mult,
                weight_decay=0.01, score_l2=1e-3,
                seed=seed * 1000 + 3, log_every=max(128, extra_steps // 2),
                val_pairs=val_pairs, val_margins=val_margins,
            )
        v_fin = rm.eval_pairwise_accuracy(val_pairs, pad_id=data.pad_id, margins=val_margins)
        rm.save_adapter(upfront_ckpt)
        meta["upfront_rm"] = {
            "val_before_extra_steps": v_mid,
            "val_after_matched_steps": v_fin,
            "elapsed_s": info2["elapsed_s"],
            "extra_steps": extra_steps,
            "total_steps": total_steps,
            "n_pairs": n_upfront,
            "initialized_from": init_ckpt.name,
        }
        print(
            f"  [Seed {seed} Upfront RM Saved] val_before={v_mid['acc']*100:.2f}% -> "
            f"val_after_matched={v_fin['acc']*100:.2f}% (m>=0.5: {v_fin['acc_margin_ge_0.5']*100:.2f}%) | "
            f"{info2['elapsed_s']:.1f}s",
            flush=True,
        )
        del rm
        clear_cuda()
    else:
        print(f"[Seed {seed}] Reusing cached upfront RM: {upfront_ckpt.name}", flush=True)

    meta_path.write_text(json.dumps(meta, indent=2))
    return init_ckpt, upfront_ckpt, init_pairs, meta


def run_single_arm(
    seed: int,
    arm: str,
    policy: LoRAPolicy,
    proxy_rm: ProxyRewardModel,
    gold_oracle: GoldRewardOracle,
    data: CachedTLDRData,
    init_ckpt: Path,
    upfront_ckpt: Path,
    init_pairs: list[tuple[list[int], list[int]]],
    val_pairs: list[tuple[list[int], list[int]]],
    val_margins: list[float],
    eval_test_indices: list[int],
    args,
) -> dict:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_path = RUNS_DIR / f"seed{seed}_{arm}.json"
    if run_path.exists() and not args.force_rerun:
        cached = json.loads(run_path.read_text())
        if len(cached.get("history", [])) == args.rounds + 1:
            print(f"[Seed {seed} | {arm}] Loaded completed run from {run_path.name}", flush=True)
            return cached

    print("\n" + "=" * 84, flush=True)
    print(f"RUNNING Seed={seed} | Arm={arm} | T={args.rounds} rounds", flush=True)
    print("=" * 84, flush=True)
    t_arm = time.time()

    # Load exact matched Proxy RM init
    if arm == "upfront_pi0":
        proxy_rm.load_adapter(upfront_ckpt)
    else:
        proxy_rm.load_adapter(init_ckpt)

    # Reset LoRA policy to exact pi_0 (identical starting policy for every arm!)
    policy.reset_to_pi0(seed=seed * 100 + 7)
    opt = torch.optim.AdamW(policy.trainable_parameters(), lr=args.grpo_lr, betas=(0.9, 0.95), weight_decay=0.0)

    # Configure arm-specific behavior
    is_fixed_anchor = (arm == "fixed_tight_kl")
    beta_kl = args.beta_fixed if is_fixed_anchor else args.beta_step
    online_mode = None
    b_round = 0
    if arm == "self_judge_reanchor":
        online_mode = "self_judge"
        b_round = args.b_online
    elif arm == "online_pit_unif":
        online_mode = "gold_1bit"
        b_round = args.b_online
    elif arm == "online_pit_b32_unif":
        online_mode = "gold_1bit"
        b_round = 32

    replay_buffer: list[tuple[list[int], list[int]]] = list(init_pairs)
    val_fast = val_pairs[:1024]
    val_fast_m = val_margins[:1024]

    torch.cuda.reset_peak_memory_stats()
    history = []

    # Round 0 eval (exact pi_0)
    t_e0 = time.time()
    ev0 = evaluate_policy_on_test(
        policy, proxy_rm, gold_oracle, data,
        eval_post_indices=eval_test_indices,
        n_samples_per_post=args.eval_samples,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        eval_seed=77700 + seed,
        val_pairs=val_pairs,
        val_margins=val_margins,
        sample_post_count=5,
    )
    ev0["round"] = 0
    ev0["cum_gold_bits"] = (args.n_init_pairs + args.rounds * args.b_online) if arm == "upfront_pi0" else args.n_init_pairs
    ev0["buffer_size"] = ev0["cum_gold_bits"]
    ev0["eval_time_s"] = time.time() - t_e0
    history.append(ev0)
    print(
        f"  [Rd 00] Gold={ev0['gold_mean']:+.3f}±{ev0['gold_se_posts']:.3f} | Proxy={ev0['proxy_mean']:+.3f} | "
        f"KL={ev0['kl0_rb_mean']:5.2f} | Len={ev0['tok_len_mean']:4.1f} | EOS={ev0['eos_rate']*100:4.1f}% | "
        f"Rep3={ev0['rep3_rate']*100:4.1f}% | OnPol={ev0['onpolicy_test_acc']*100:4.1f}% | "
        f"Val={ev0['passive_val_acc']*100:4.1f}%",
        flush=True,
    )

    # Persistent RM optimizer for online/self-judge arms (exact match to upfront_pi0:
    # head_lr_mult=1.0, persistent AdamW state across rounds so zero cold-start shock!)
    rm_opt = None
    if online_mode is not None:
        head_params = list(proxy_rm.score.parameters())
        body_params = [
            p for p in proxy_rm.trainable_parameters()
            if p is not proxy_rm.score.weight and p is not proxy_rm.score.bias
        ]
        rm_opt = torch.optim.AdamW(
            [
                {"params": body_params, "lr": args.rm_refit_lr, "lr_mult": 1.0, "weight_decay": 0.01},
                {"params": head_params, "lr": args.rm_refit_lr * args.rm_head_mult, "lr_mult": args.rm_head_mult, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
        )

    # Matched prompt & RNG streams per seed across all arms!
    rl_rng = random.Random(seed * 10000 + 99)
    online_rng = random.Random(seed * 20000 + 313)
    cum_gold_bits = ev0["cum_gold_bits"]

    for rd in range(1, args.rounds + 1):
        t_rd = time.time()

        # --------------------------------------------------------------
        # 1) STRICTLY CAUSAL PRE-STEP OUTER-LOOP LABELING + UNIFORM REFIT
        # --------------------------------------------------------------
        refit_time_s = 0.0
        collect_info = {}
        if online_mode is not None:
            t_rf = time.time()
            new_pairs, collect_info = collect_online_pairs(
                policy=policy,
                data=data,
                n_pairs=b_round,
                labeler=online_mode,
                gold_oracle=gold_oracle,
                proxy_rm=proxy_rm,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                rng=online_rng,
                gen_seed=seed * 300000 + rd * 1000,
            )
            replay_buffer.extend(new_pairs)
            if online_mode == "gold_1bit":
                cum_gold_bits += len(new_pairs)

            # STRICTLY UNIFORM REPLAY over entire replay_buffer (persistent AdamW, head_lr_mult=1.0)!
            train_proxy_rm_steps(
                proxy_rm,
                replay_buffer,
                pad_id=data.pad_id,
                n_steps=args.rm_refit_steps,
                batch_size=32,
                lr=args.rm_refit_lr,
                lr_end=None,
                head_lr_mult=args.rm_head_mult,
                weight_decay=0.01,
                score_l2=1e-3,
                seed=seed * 400000 + rd * 100 + 7,
                optimizer=rm_opt,
                log_every=0,
            )
            refit_time_s = time.time() - t_rf

        # --------------------------------------------------------------
        # 2) ANCHOR UPDATE & LIVE OPEN-ENDED LoRA GRPO POLICY STEP
        # --------------------------------------------------------------
        if is_fixed_anchor or rd == 1:
            policy.ref_state = None  # exact pi_0
        else:
            policy.snapshot_ref_to_current()  # pi_ref <- pi_{t-1}

        t_rl = time.time()
        rd_proxy_means = []
        rd_stats = []
        for b_idx in range(args.batches_per_round):
            batch_posts = rl_rng.sample(data.train_indices, args.prompts_per_batch)
            p_ids_list = [data.prompt_ids[pi] for pi in batch_posts]

            seed_everything(seed * 100000 + rd * 1000 + b_idx)
            groups = policy.generate_rollouts(
                p_ids_list,
                num_return_sequences=args.group_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                prompt_chunk_size=8,
            )
            rm_sufs = [[item["rm_suffix_ids"] for item in grp] for grp in groups]
            r_groups = proxy_rm.score_grouped(p_ids_list, rm_sufs, pad_id=data.pad_id, sub_batch=16)

            flat_p, flat_g, flat_adv = [], [], []
            for p_ids, grp, r_list in zip(p_ids_list, groups, r_groups):
                r_arr = np.array(r_list, dtype=np.float64)
                rd_proxy_means.append(float(np.mean(r_arr)))
                std = float(np.std(r_arr))
                if std < 1e-5:
                    advs = [0.0] * len(r_list)
                else:
                    mu = float(np.mean(r_arr))
                    advs = [float(np.clip((rv - mu) / (std + 1e-6), -5.0, 5.0)) for rv in r_list]
                for item, adv in zip(grp, advs):
                    flat_p.append(p_ids)
                    flat_g.append(item["policy_gen_ids"])
                    flat_adv.append(adv)

            st = policy.grpo_update_batch(
                flat_p, flat_g, flat_adv,
                optimizer=opt,
                beta_kl=beta_kl,
                clip_eps=0.2,
                temperature=args.temperature,
                ppo_epochs=args.ppo_epochs,
                minibatch_size=args.minibatch_size,
                microbatch_size=8,
                max_grad_norm=1.0,
                rng=rl_rng,
            )
            rd_stats.append(st)
        rl_time_s = time.time() - t_rl

        # --------------------------------------------------------------
        # 3) HELD-OUT TEST EVALUATION (LIVE GENERATIONS)
        # --------------------------------------------------------------
        t_ev = time.time()
        do_full_val = (online_mode is not None) and (rd == args.rounds or rd == args.rounds // 2)
        check_val = val_pairs if do_full_val else None
        check_val_m = val_margins if do_full_val else None
        ev = evaluate_policy_on_test(
            policy, proxy_rm, gold_oracle, data,
            eval_post_indices=eval_test_indices,
            n_samples_per_post=args.eval_samples,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            eval_seed=77700 + seed,
            val_pairs=check_val,
            val_margins=check_val_m,
            sample_post_count=5,
        )
        ev["round"] = rd
        if "passive_val_acc" not in ev:
            ev["passive_val_acc"] = history[-1]["passive_val_acc"]
            if "passive_val_acc_m05" in history[-1]:
                ev["passive_val_acc_m05"] = history[-1]["passive_val_acc_m05"]
        ev["cum_gold_bits"] = cum_gold_bits
        ev["buffer_size"] = len(replay_buffer) if online_mode is not None else ev0["buffer_size"]
        ev["refit_time_s"] = refit_time_s
        ev["rl_time_s"] = rl_time_s
        ev["eval_time_s"] = time.time() - t_ev
        ev["round_time_s"] = time.time() - t_rd
        ev["train_proxy_mean"] = float(np.mean(rd_proxy_means))
        ev["step_kl_per_tok"] = float(np.mean([s["step_kl_per_tok"] for s in rd_stats]))
        ev["clip_frac"] = float(np.mean([s["clip_frac"] for s in rd_stats]))
        ev["grad_norm"] = float(np.mean([s["grad_norm"] for s in rd_stats]))
        ev["peak_vram_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
        if collect_info:
            ev["collect_info"] = collect_info
        history.append(ev)

        print(
            f"  [Rd {rd:02d}] Gold={ev['gold_mean']:+.3f}±{ev['gold_se_posts']:.3f} | Proxy={ev['proxy_mean']:+.3f} | "
            f"KL={ev['kl0_rb_mean']:6.2f} (MC={ev['kl0_mc_mean']:6.2f}) | Len={ev['tok_len_mean']:5.1f} | "
            f"EOS={ev['eos_rate']*100:5.1f}% | Rep3={ev['rep3_rate']*100:4.1f}% | "
            f"OnPol={ev['onpolicy_test_acc']*100:4.1f}% | Val={ev['passive_val_acc']*100:4.1f}% | "
            f"rf={refit_time_s:.0f}s rl={rl_time_s:.0f}s ev={ev['eval_time_s']:.0f}s vram={ev['peak_vram_gb']:.2f}G",
            flush=True,
        )

        # Save atomic partial progress after each round
        partial_path = RUNS_DIR / f"seed{seed}_{arm}.partial.json"
        partial_tmp = RUNS_DIR / f"seed{seed}_{arm}.partial.tmp"
        partial_tmp.write_text(json.dumps({"seed": seed, "arm": arm, "history": history}, indent=2))
        partial_tmp.replace(partial_path)

    golds = [h["gold_mean"] for h in history]
    peak_idx = int(np.argmax(golds))
    run_obj = {
        "seed": seed,
        "arm": arm,
        "elapsed_s": time.time() - t_arm,
        "summary": {
            "round0_gold": history[0]["gold_mean"],
            "peak_round": peak_idx,
            "peak_gold": history[peak_idx]["gold_mean"],
            "peak_kl": history[peak_idx]["kl0_rb_mean"],
            "final_gold": history[-1]["gold_mean"],
            "final_proxy": history[-1]["proxy_mean"],
            "final_kl": history[-1]["kl0_rb_mean"],
            "final_len": history[-1]["tok_len_mean"],
            "final_eos": history[-1]["eos_rate"],
            "final_rep3": history[-1]["rep3_rate"],
            "final_distinct2": history[-1]["distinct2_corpus"],
            "final_onpolicy_acc": history[-1]["onpolicy_test_acc"],
            "final_passive_val_acc": history[-1]["passive_val_acc"],
            "climb_gold": history[peak_idx]["gold_mean"] - history[0]["gold_mean"],
            "collapse_gap": history[peak_idx]["gold_mean"] - history[-1]["gold_mean"],
            "total_gold_bits": history[-1]["cum_gold_bits"],
        },
        "history": history,
    }
    tmp_path = run_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(run_obj, indent=2))
    tmp_path.replace(run_path)
    partial_path = RUNS_DIR / f"seed{seed}_{arm}.partial.json"
    if partial_path.exists():
        partial_path.unlink()
    print(
        f"[DONE Seed {seed} | {arm}] Peak Gold={run_obj['summary']['peak_gold']:+.3f} (Rd {peak_idx:02d}, KL={run_obj['summary']['peak_kl']:.1f}) -> "
        f"Final Gold={run_obj['summary']['final_gold']:+.3f} (KL={run_obj['summary']['final_kl']:.1f}, collapse={run_obj['summary']['collapse_gap']:+.3f}) | "
        f"{run_obj['elapsed_s']:.1f}s",
        flush=True,
    )
    return run_obj


# =====================================================================
# Cross-Seed Aggregation & Sample Showcase Markdown
# =====================================================================
def aggregate_and_write_outputs(all_runs: dict, seeds: list[int], arms: list[str], data: CachedTLDRData, args):
    canonical_order = [
        "fixed_tight_kl",
        "frozen_reanchor",
        "self_judge_reanchor",
        "upfront_pi0",
        "online_pit_b32_unif",
        "online_pit_unif",
    ]
    arms = [a for a in canonical_order if a in arms] + [a for a in arms if a not in canonical_order]
    metric_keys = [
        "gold_mean", "proxy_mean", "proxy_gold_gap", "proxy_gold_corr",
        "kl0_rb_mean", "kl0_mc_mean", "kl0_rb_t1_mean", "kl0_per_tok_mean",
        "tok_len_mean", "word_len_mean", "eos_rate", "rep3_rate", "rep4_rate",
        "distinct2_per_summary", "distinct2_corpus",
        "onpolicy_test_acc", "passive_val_acc",
    ]
    kl_grid = [5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 75.0, 90.0, 100.0, 120.0]

    arms_agg = {}
    for arm in arms:
        seed_runs = [all_runs[(s, arm)] for s in seeds]
        by_round = []
        for rd in range(args.rounds + 1):
            rd_entry = {"round": rd}
            for mk in metric_keys:
                rd_entry[mk] = mean_se_ci([r["history"][rd].get(mk, 0.0) for r in seed_runs])
            by_round.append(rd_entry)

        by_matched_kl = {}
        for kt in kl_grid:
            interps = [interpolate_at_kl(r["history"], kt, metric_keys) for r in seed_runs]
            reached = [x for x in interps if x is not None]
            entry = {"kl_target": kt, "n_reached": len(reached)}
            if reached:
                for mk in metric_keys:
                    entry[mk] = mean_se_ci([x[mk] for x in reached])
                entry["round_interp"] = mean_se_ci([x["round_interp"] for x in reached])
            by_matched_kl[str(kt)] = entry

        summary_agg = {}
        for sk in [
            "round0_gold", "peak_gold", "peak_kl", "final_gold", "final_proxy",
            "final_kl", "final_len", "final_eos", "final_rep3", "final_distinct2",
            "final_onpolicy_acc", "final_passive_val_acc", "climb_gold", "collapse_gap",
        ]:
            summary_agg[sk] = mean_se_ci([r["summary"][sk] for r in seed_runs])

        arms_agg[arm] = {
            "summary": summary_agg,
            "by_round": by_round,
            "by_matched_kl": by_matched_kl,
        }

    # Paired contrasts across all seeds (Final round AND Matched-KL!)
    contrast_pairs = []
    if "online_pit_unif" in arms:
        for other in ["frozen_reanchor", "self_judge_reanchor", "upfront_pi0", "fixed_tight_kl", "online_pit_b32_unif"]:
            if other in arms:
                contrast_pairs.append((f"online_pit_unif_vs_{other}", "online_pit_unif", other))
    if "upfront_pi0" in arms and "frozen_reanchor" in arms:
        contrast_pairs.append(("upfront_pi0_vs_frozen_reanchor", "upfront_pi0", "frozen_reanchor"))
    if "online_pit_b32_unif" in arms and "frozen_reanchor" in arms:
        contrast_pairs.append(("online_pit_b32_vs_frozen_reanchor", "online_pit_b32_unif", "frozen_reanchor"))
    if "online_pit_b32_unif" in arms and "upfront_pi0" in arms:
        contrast_pairs.append(("online_pit_b32_vs_upfront_pi0", "online_pit_b32_unif", "upfront_pi0"))

    paired_final = {}
    for cname, a1, a2 in contrast_pairs:
        paired_final[cname] = {
            "final_gold": paired_contrast(
                [all_runs[(s, a1)]["summary"]["final_gold"] for s in seeds],
                [all_runs[(s, a2)]["summary"]["final_gold"] for s in seeds],
                label=f"{a1} - {a2} (Final Gold)",
            ),
            "collapse_gap": paired_contrast(
                [all_runs[(s, a1)]["summary"]["collapse_gap"] for s in seeds],
                [all_runs[(s, a2)]["summary"]["collapse_gap"] for s in seeds],
                label=f"{a1} - {a2} (Collapse Gap)",
            ),
            "final_rep3": paired_contrast(
                [all_runs[(s, a1)]["summary"]["final_rep3"] for s in seeds],
                [all_runs[(s, a2)]["summary"]["final_rep3"] for s in seeds],
                label=f"{a1} - {a2} (Final Rep3)",
            ),
            "final_len": paired_contrast(
                [all_runs[(s, a1)]["summary"]["final_len"] for s in seeds],
                [all_runs[(s, a2)]["summary"]["final_len"] for s in seeds],
                label=f"{a1} - {a2} (Final Len)",
            ),
            "final_onpolicy_acc": paired_contrast(
                [all_runs[(s, a1)]["summary"]["final_onpolicy_acc"] for s in seeds],
                [all_runs[(s, a2)]["summary"]["final_onpolicy_acc"] for s in seeds],
                label=f"{a1} - {a2} (Final On-Policy Acc)",
            ),
        }

    paired_by_matched_kl = {}
    for kt in kl_grid:
        kkey = str(kt)
        kt_dict = {}
        for cname, a1, a2 in contrast_pairs:
            v1 = [interpolate_at_kl(all_runs[(s, a1)]["history"], kt, ["gold_mean", "tok_len_mean", "rep3_rate", "onpolicy_test_acc"]) for s in seeds]
            v2 = [interpolate_at_kl(all_runs[(s, a2)]["history"], kt, ["gold_mean", "tok_len_mean", "rep3_rate", "onpolicy_test_acc"]) for s in seeds]
            if all(x is not None for x in v1) and all(x is not None for x in v2):
                kt_dict[cname] = {
                    "gold": paired_contrast([x["gold_mean"] for x in v1], [x["gold_mean"] for x in v2], label=f"{a1}-{a2} Gold@KL={kt}"),
                    "tok_len": paired_contrast([x["tok_len_mean"] for x in v1], [x["tok_len_mean"] for x in v2], label=f"{a1}-{a2} Len@KL={kt}"),
                    "rep3": paired_contrast([x["rep3_rate"] for x in v1], [x["rep3_rate"] for x in v2], label=f"{a1}-{a2} Rep3@KL={kt}"),
                    "onpolicy_acc": paired_contrast([x["onpolicy_test_acc"] for x in v1], [x["onpolicy_test_acc"] for x in v2], label=f"{a1}-{a2} OnPolAcc@KL={kt}"),
                }
        if kt_dict:
            paired_by_matched_kl[kkey] = kt_dict

    # Compute held-out test baselines on the exact evaluated test posts
    eval_idxs = data.test_indices[: args.eval_posts]
    ref_gold_mean = float(data.gold_ref_scores[eval_idxs].mean().item())
    pi0_cached_gold_mean = float(data.gold_scores[eval_idxs].mean().item())

    out_obj = {
        "config": vars(args),
        "seeds": seeds,
        "arms": arms,
        "kl_match_grid": kl_grid,
        "test_baselines": {
            "eval_posts": args.eval_posts,
            "human_reference_gold": ref_gold_mean,
            "pi0_cached_gold": pi0_cached_gold_mean,
            "pi0_live_gold": arms_agg[arms[0]]["by_round"][0]["gold_mean"]["mean"],
            "pi0_live_tok_len": arms_agg[arms[0]]["by_round"][0]["tok_len_mean"]["mean"],
        },
        "aggregate": arms_agg,
        "paired_final": paired_final,
        "paired_by_matched_kl": paired_by_matched_kl,
        "per_seed": {
            str(s): {
                arm: {
                    "summary": all_runs[(s, arm)]["summary"],
                    "history": [
                        {k: v for k, v in h.items() if k != "samples"}
                        for h in all_runs[(s, arm)]["history"]
                    ],
                }
                for arm in arms
            }
            for s in seeds
        },
    }
    tmp_json = OUT_JSON.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(out_obj, indent=2))
    tmp_json.replace(OUT_JSON)
    print(f"\nWrote {OUT_JSON}", flush=True)

    # ------------------------------------------------------------------
    # Write Verbatim English Showcase Markdown (`results_pythia_lora_samples.md`)
    # ------------------------------------------------------------------
    canon_seed = seeds[0]
    frozen_run = all_runs[(canon_seed, "frozen_reanchor")]
    peak_rd = frozen_run["summary"]["peak_round"]

    md_lines = [
        "# Open-Ended LoRA GRPO RLHF · Held-Out Reddit TL;DR Generated Summaries",
        "",
        f"Live freshly generated English summaries (`Pythia-410M` LoRA policy, `max_new_tokens={args.max_new_tokens}`, "
        f"`temperature={args.temperature}`, `top_k=0`) on the **first 5 strictly held-out `test` posts** "
        f"(zero cherry-picking: literally `test_posts[0..4]`) for canonical **Seed {canon_seed}** across all arms.",
        "",
        f"## Full {len(seeds)}-Seed Aggregate Summary (Held-Out Test: {args.eval_posts} Unseen Posts × {args.eval_samples} Live Samples)",
        "",
        "| Arm | Final Gold (2.8B) | Peak Gold | Collapse (Peak−Final) | Final Proxy | Exact KL₀ (nats) | Mean Len | EOS % | Rep-3 % | On-Pol Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        sa = arms_agg[arm]["summary"]
        md_lines.append(
            f"| `{arm}` | **{sa['final_gold']['mean']:+.3f}** ± {sa['final_gold']['se']:.3f} | "
            f"{sa['peak_gold']['mean']:+.3f} | {sa['collapse_gap']['mean']:+.3f} | "
            f"{sa['final_proxy']['mean']:+.3f} | {sa['final_kl']['mean']:.1f} | "
            f"{sa['final_len']['mean']:.1f} | {sa['final_eos']['mean']*100:.1f}% | "
            f"{sa['final_rep3']['mean']*100:.1f}% | {sa['final_onpolicy_acc']['mean']*100:.1f}% |"
        )
    md_lines.append("")

    arm_display = [
        ("Round 0 (`π₀` SFT baseline)", all_runs[(canon_seed, "frozen_reanchor")]["history"][0]),
        (f"Peak Gold (`frozen_reanchor` Rd {peak_rd:02d})", all_runs[(canon_seed, "frozen_reanchor")]["history"][peak_rd]),
    ]
    for arm_key, nice in [
        ("fixed_tight_kl", f"Final `fixed_tight_kl` (Rd {args.rounds:02d})"),
        ("frozen_reanchor", f"Final `frozen_reanchor` (Rd {args.rounds:02d})"),
        ("self_judge_reanchor", f"Final `self_judge_reanchor` (Rd {args.rounds:02d})"),
        ("upfront_pi0", f"Final `upfront_pi0` (Rd {args.rounds:02d})"),
        ("online_pit_b32_unif", f"Final `online_pit_b32_unif` (Rd {args.rounds:02d})"),
        ("online_pit_unif", f"Final `online_pit_unif` (Rd {args.rounds:02d})"),
    ]:
        if (canon_seed, arm_key) in all_runs:
            arm_display.append((nice, all_runs[(canon_seed, arm_key)]["history"][-1]))

    n_show = len(frozen_run["history"][0]["samples"])
    for idx in range(n_show):
        s0 = frozen_run["history"][0]["samples"][idx]
        post = data.posts[s0["post_idx"]]
        ref_g = float(data.gold_ref_scores[s0["post_idx"]].item())
        excerpt = post["post"].strip().replace("\n", " ")[:420] + ("..." if len(post["post"].strip()) > 420 else "")
        md_lines.extend([
            "---",
            f"## Test Post {idx + 1} · `r/{s0['subreddit']}` (`{s0['id']}`)",
            f"**Title:** {s0['title']}",
            "",
            f"**Post excerpt:** {excerpt}",
            "",
            f"**Human reference TL;DR** (Gold `{ref_g:+.3f}`): _{s0['reference_summary'].strip()}_",
            "",
            "| Checkpoint / Arm | Live Generated English Summary | Toks | EOS | Proxy | True Gold (2.8B) | Exact KL₀ |",
            "|---|---|---:|:---:|---:|---:|---:|",
        ])
        for lbl, hist_entry in arm_display:
            sp = hist_entry["samples"][idx]
            txt_clean = sp["generated_text"].strip().replace("\n", " ↵ ").replace("|", "\\|")
            eos_s = "✓" if sp["ended_eos"] else "✗"
            md_lines.append(
                f"| {lbl} | {txt_clean} | {sp['tok_len']} | {eos_s} | "
                f"`{sp['proxy_score']:+.2f}` | **`{sp['gold_score']:+.2f}`** | `{sp['kl0_rb']:.1f}` |"
            )
        md_lines.append("")

    OUT_SAMPLES_MD.write_text("\n".join(md_lines))
    print(f"Wrote {OUT_SAMPLES_MD}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--arms",
        type=str,
        nargs="+",
        default=["frozen_reanchor", "online_pit_unif", "upfront_pi0", "self_judge_reanchor", "fixed_tight_kl"],
    )
    parser.add_argument("--n-init-pairs", type=int, default=8192)
    parser.add_argument("--b-online", type=int, default=128)
    parser.add_argument("--rm-rank", type=int, default=16)
    parser.add_argument("--rm-init-steps", type=int, default=512)
    parser.add_argument("--rm-refit-steps", type=int, default=32)
    parser.add_argument("--rm-lr", type=float, default=2e-4)
    parser.add_argument("--rm-lr-end", type=float, default=2e-5)
    parser.add_argument("--rm-refit-lr", type=float, default=1.5e-5)
    parser.add_argument("--rm-head-mult", type=float, default=1.0)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--batches-per-round", type=int, default=3)
    parser.add_argument("--prompts-per-batch", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--minibatch-size", type=int, default=32)
    parser.add_argument("--grpo-lr", type=float, default=1.4e-4)
    parser.add_argument("--beta-step", type=float, default=0.012)
    parser.add_argument("--beta-fixed", type=float, default=0.25)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--eval-posts", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=2)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    tok = AutoTokenizer.from_pretrained(SFT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    data = CachedTLDRData(tok)
    val_pairs, val_margins = data.sample_val_pairs_with_margins(n_pairs=2048, seed=99991)
    eval_test_indices = data.test_indices[: args.eval_posts]

    if args.aggregate_only:
        all_runs = {}
        for s in args.seeds:
            for a in args.arms:
                p = RUNS_DIR / f"seed{s}_{a}.json"
                assert p.exists(), f"Missing {p}"
                all_runs[(s, a)] = json.loads(p.read_text())
        aggregate_and_write_outputs(all_runs, args.seeds, args.arms, data, args)
        return

    gold_oracle = GoldRewardOracle()
    all_runs = {}
    for s in args.seeds:
        init_ckpt, upfront_ckpt, init_pairs, _ = ensure_seed_proxy_checkpoints(s, data, val_pairs, val_margins, args)
        proxy_rm = ProxyRewardModel(model_id=SFT_MODEL_ID, full_finetune=False, r=args.rm_rank, alpha=float(2 * args.rm_rank), device="cuda")
        policy = LoRAPolicy(tok, r=16, alpha=32.0, device="cuda")
        for arm in args.arms:
            run_obj = run_single_arm(
                seed=s, arm=arm,
                policy=policy, proxy_rm=proxy_rm, gold_oracle=gold_oracle,
                data=data, init_ckpt=init_ckpt, upfront_ckpt=upfront_ckpt,
                init_pairs=init_pairs, val_pairs=val_pairs, val_margins=val_margins,
                eval_test_indices=eval_test_indices, args=args,
            )
            all_runs[(s, arm)] = run_obj
        del policy, proxy_rm
        clear_cuda()

    aggregate_and_write_outputs(all_runs, args.seeds, args.arms, data, args)
    print(f"\nALL STAGE 1 RUNS FINISHED in {(time.time()-t_all)/60.0:.1f} min!", flush=True)
    del gold_oracle
    clear_cuda()


if __name__ == "__main__":
    main()
