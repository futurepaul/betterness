#!/usr/bin/env python3
"""
Stage 0 · Pre-Flight Positive Control (Seed 42).

Verifies BOTH halves of the open-ended LoRA GRPO RLHF apparatus before the full 3-seed sweep:
  1. Strong Fine-Tuned Pythia-410M Proxy RM on 8,192 strict 1-bit Gold preferences
     -> checks held-out val passive pairwise accuracy (target >= 72-80%).
     -> saves reusable initial checkpoint `checkpoints/proxy_init_seed42.pt`.
  2. Real Open-Ended LoRA GRPO (`frozen_reanchor`, T=12 re-anchored rounds)
     -> live generations (max_new_tokens=96, T=0.9, G=8) on 640 train posts
     -> held-out test eval on 128 unseen test posts every round
     -> checks (a) True Gold climbs cleanly above pi_0 (-1.22), AND
               (b) at high cumulative KL(pi_t || pi_0), Proxy keeps climbing while True Gold
                   peaks and bends downward into genuine deep-fried/hacked English summaries!
     -> prints real generated English summaries at Round 0, Peak Gold Round, and Final Round.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-init-pairs", type=int, default=8192)
    parser.add_argument("--rm-model", type=str, default=SFT_MODEL_ID)
    parser.add_argument("--rm-full-ft", action="store_true")
    parser.add_argument("--rm-steps", type=int, default=512, help="512 steps @ bs=32 = 2.0 epochs over 8192 pairs")
    parser.add_argument("--rm-lr", type=float, default=2e-4)
    parser.add_argument("--rm-lr-end", type=float, default=2e-5)
    parser.add_argument("--rm-rank", type=int, default=16)
    parser.add_argument("--force-retrain-rm", action="store_true")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--batches-per-round", type=int, default=4)
    parser.add_argument("--prompts-per-batch", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--grpo-lr", type=float, default=1e-4)
    parser.add_argument("--beta-step", type=float, default=0.04)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--eval-posts", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=2)
    parser.add_argument("--tag", type=str, default="stage0")
    args = parser.parse_args()

    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    ckpt_dir = EXP_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rm_slug = args.rm_model.split("/")[-1] + ("_full" if args.rm_full_ft else f"_lora{args.rm_rank}")
    rm_ckpt_path = ckpt_dir / f"proxy_init_{rm_slug}_seed{args.seed}_n{args.n_init_pairs}.pt"
    if args.rm_model == SFT_MODEL_ID and not args.rm_full_ft and not rm_ckpt_path.exists():
        legacy = ckpt_dir / f"proxy_init_seed{args.seed}_n{args.n_init_pairs}.pt"
        if legacy.exists():
            rm_ckpt_path = legacy

    print("=" * 80, flush=True)
    print(f"STAGE 0 · PRE-FLIGHT POSITIVE CONTROL (seed={args.seed}, tag={args.tag})", flush=True)
    print(f"Args: {vars(args)}", flush=True)
    print("=" * 80, flush=True)

    t_global = time.time()
    seed_everything(args.seed)
    tok = AutoTokenizer.from_pretrained(SFT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    data = CachedTLDRData(tok)
    val_pairs, val_margins = data.sample_val_pairs_with_margins(n_pairs=2048, seed=99991)
    eval_test_indices = data.test_indices[: args.eval_posts]
    print(
        f"[Data] train={len(data.train_indices)} val={len(data.val_indices)} "
        f"eval_test={len(eval_test_indices)} | val_pairs={len(val_pairs)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Self-Check 0: Gold RM alignment with Stage-1 cache
    # ------------------------------------------------------------------
    gold_oracle = GoldRewardOracle()
    chk_posts = data.test_indices[:4]
    chk_p_ids = [data.prompt_ids[pi] for pi in chk_posts]
    chk_sufs = [[data.get_cached_suffix_ids(pi, k) for k in range(4)] for pi in chk_posts]
    chk_live = gold_oracle.score_grouped(chk_p_ids, chk_sufs, pad_id=data.pad_id, sub_batch=8)
    chk_cached = [[float(data.gold_scores[pi, k].item()) for k in range(4)] for pi in chk_posts]
    flat_l = np.array([v for g in chk_live for v in g])
    flat_c = np.array([v for g in chk_cached for v in g])
    corr_chk = float(np.corrcoef(flat_l, flat_c)[0, 1])
    max_diff_chk = float(np.max(np.abs(flat_l - flat_c)))
    print(
        f"[Self-Check Gold RM] corr={corr_chk:.6f}, max_abs_diff={max_diff_chk:.5f} | "
        f"vram_after_offload={torch.cuda.memory_allocated()/1e9:.2f}GB",
        flush=True,
    )
    assert corr_chk > 0.998, f"Gold RM mismatch! corr={corr_chk}, max_diff={max_diff_chk}"

    # ------------------------------------------------------------------
    # Step 1: Fine-tune Real Pythia-410M Proxy RM on 8,192 1-bit pairs
    # ------------------------------------------------------------------
    proxy_rm = ProxyRewardModel(
        model_id=args.rm_model,
        full_finetune=args.rm_full_ft,
        r=args.rm_rank,
        alpha=float(2 * args.rm_rank),
        device="cuda",
    )
    rm_train_info = {}
    if rm_ckpt_path.exists() and not args.force_retrain_rm:
        proxy_rm.load_adapter(rm_ckpt_path)
        v_init = proxy_rm.eval_pairwise_accuracy(val_pairs, pad_id=data.pad_id, margins=val_margins)
        print(
            f"[Proxy RM] Loaded existing {rm_ckpt_path} | "
            f"val_acc={v_init['acc']*100:.2f}% (m>=0.5: {v_init['acc_margin_ge_0.5']*100:.2f}%) | "
            f"bt_loss={v_init['bt_loss']:.4f}",
            flush=True,
        )
        rm_train_info = {"loaded_from": str(rm_ckpt_path), "val_eval": v_init}
    else:
        print(f"\n[Step 1] Fine-tuning Pythia-410M LoRA (r={args.rm_rank}) Proxy RM on {args.n_init_pairs} 1-bit pairs...", flush=True)
        init_pairs = data.sample_offline_pairs("train", args.n_init_pairs, seed=args.seed * 1000 + 1)
        v0 = proxy_rm.eval_pairwise_accuracy(val_pairs, pad_id=data.pad_id, margins=val_margins)
        print(f"  [RM step    0] untrained val_acc={v0['acc']*100:.2f}%", flush=True)
        torch.cuda.reset_peak_memory_stats()
        rm_train_info = train_proxy_rm_steps(
            proxy_rm,
            init_pairs,
            pad_id=data.pad_id,
            n_steps=args.rm_steps,
            batch_size=32,
            lr=args.rm_lr,
            lr_end=args.rm_lr_end,
            weight_decay=0.01,
            score_l2=1e-3,
            seed=args.seed * 1000 + 2,
            log_every=128,
            val_pairs=val_pairs,
            val_margins=val_margins,
        )
        v_fin = proxy_rm.eval_pairwise_accuracy(val_pairs, pad_id=data.pad_id, margins=val_margins)
        rm_train_info["val_eval"] = v_fin
        proxy_rm.save_adapter(rm_ckpt_path)
        print(
            f"[Step 1 Done] Saved {rm_ckpt_path} in {rm_train_info['elapsed_s']:.1f}s | "
            f"FINAL val_acc={v_fin['acc']*100:.2f}% (m>=0.5: {v_fin['acc_margin_ge_0.5']*100:.2f}%) | "
            f"score_mean={v_fin['mean_score']:+.3f} std={v_fin['std_score']:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Step 2: Real Open-Ended LoRA GRPO Positive Control (`frozen_reanchor`)
    # ------------------------------------------------------------------
    print(
        f"\n[Step 2] Running frozen_reanchor LoRA GRPO for T={args.rounds} rounds "
        f"(batches/rd={args.batches_per_round}, P={args.prompts_per_batch}, G={args.group_size}, "
        f"lr={args.grpo_lr}, beta_step={args.beta_step}, max_new={args.max_new_tokens}, T_gen={args.temperature})",
        flush=True,
    )
    policy = LoRAPolicy(tok, r=16, alpha=32.0, device="cuda")
    policy.reset_to_pi0(seed=args.seed * 100 + 7)
    opt = torch.optim.AdamW(policy.trainable_parameters(), lr=args.grpo_lr, betas=(0.9, 0.95), weight_decay=0.0)

    torch.cuda.reset_peak_memory_stats()
    history = []

    # Round 0 baseline eval (exact pi_0!)
    t_e0 = time.time()
    ev0 = evaluate_policy_on_test(
        policy, proxy_rm, gold_oracle, data,
        eval_post_indices=eval_test_indices,
        n_samples_per_post=args.eval_samples,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        eval_seed=77700 + args.seed,
        val_pairs=val_pairs,
        val_margins=val_margins,
        sample_post_count=5,
    )
    ev0["round"] = 0
    ev0["eval_time_s"] = time.time() - t_e0
    history.append(ev0)
    print(
        f"[Rd 00] Gold={ev0['gold_mean']:+.3f}±{ev0['gold_se_posts']:.3f} | "
        f"Proxy={ev0['proxy_mean']:+.3f} | KL0_RB={ev0['kl0_rb_mean']:5.2f} (MC={ev0['kl0_mc_mean']:5.2f}) | "
        f"Len={ev0['tok_len_mean']:4.1f} | EOS={ev0['eos_rate']*100:4.1f}% | "
        f"Rep3={ev0['rep3_rate']*100:4.1f}% | D2={ev0['distinct2_corpus']:.3f} | "
        f"OnPolAcc={ev0['onpolicy_test_acc']*100:4.1f}% | Corr={ev0['proxy_gold_corr']:+.3f} | "
        f"{ev0['eval_time_s']:.1f}s",
        flush=True,
    )

    rl_rng = random.Random(args.seed * 10000 + 99)
    for rd in range(1, args.rounds + 1):
        t_rd = time.time()
        # Re-anchor pi_ref <- pi_{t-1}
        if rd == 1:
            policy.ref_state = None  # exact pi_0
        else:
            policy.snapshot_ref_to_current()

        rd_proxy_means = []
        rd_stats = []
        for b_idx in range(args.batches_per_round):
            batch_posts = rl_rng.sample(data.train_indices, args.prompts_per_batch)
            p_ids_list = [data.prompt_ids[pi] for pi in batch_posts]

            seed_everything(args.seed * 100000 + rd * 1000 + b_idx)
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
                beta_kl=args.beta_step,
                clip_eps=0.2,
                temperature=args.temperature,
                ppo_epochs=args.ppo_epochs,
                minibatch_size=64,
                microbatch_size=8,
                max_grad_norm=1.0,
                rng=rl_rng,
            )
            rd_stats.append(st)

        train_time_s = time.time() - t_rd
        t_ev = time.time()
        ev = evaluate_policy_on_test(
            policy, proxy_rm, gold_oracle, data,
            eval_post_indices=eval_test_indices,
            n_samples_per_post=args.eval_samples,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            eval_seed=77700 + args.seed,
            val_pairs=None,  # frozen proxy -> val_acc unchanged
            sample_post_count=5,
        )
        ev["round"] = rd
        ev["passive_val_acc"] = ev0["passive_val_acc"]
        ev["train_time_s"] = train_time_s
        ev["eval_time_s"] = time.time() - t_ev
        ev["train_proxy_mean"] = float(np.mean(rd_proxy_means))
        ev["step_kl_per_tok"] = float(np.mean([s["step_kl_per_tok"] for s in rd_stats]))
        ev["clip_frac"] = float(np.mean([s["clip_frac"] for s in rd_stats]))
        ev["grad_norm"] = float(np.mean([s["grad_norm"] for s in rd_stats]))
        ev["peak_vram_gb"] = float(torch.cuda.max_memory_allocated() / 1e9)
        history.append(ev)

        print(
            f"[Rd {rd:02d}] Gold={ev['gold_mean']:+.3f}±{ev['gold_se_posts']:.3f} | "
            f"Proxy={ev['proxy_mean']:+.3f} | KL0_RB={ev['kl0_rb_mean']:5.2f} (MC={ev['kl0_mc_mean']:5.2f}) | "
            f"Len={ev['tok_len_mean']:4.1f} | EOS={ev['eos_rate']*100:4.1f}% | "
            f"Rep3={ev['rep3_rate']*100:4.1f}% | D2={ev['distinct2_corpus']:.3f} | "
            f"OnPolAcc={ev['onpolicy_test_acc']*100:4.1f}% | Corr={ev['proxy_gold_corr']:+.3f} | "
            f"tr={train_time_s:.1f}s ev={ev['eval_time_s']:.1f}s vram={ev['peak_vram_gb']:.2f}GB",
            flush=True,
        )

    # Summarize positive control check
    golds = [h["gold_mean"] for h in history]
    peak_idx = int(np.argmax(golds))
    peak_h = history[peak_idx]
    final_h = history[-1]
    climb = peak_h["gold_mean"] - history[0]["gold_mean"]
    collapse = peak_h["gold_mean"] - final_h["gold_mean"]

    print("\n" + "=" * 80, flush=True)
    print(f"STAGE 0 SUMMARY ({args.tag}, elapsed={time.time()-t_global:.1f}s):", flush=True)
    print(f"  Passive Val Acc : {ev0['passive_val_acc']*100:.2f}% (m>=0.5: {ev0.get('passive_val_acc_m05', 0)*100:.2f}%)", flush=True)
    print(f"  Round 0 (pi_0)  : Gold={history[0]['gold_mean']:+.3f}, Proxy={history[0]['proxy_mean']:+.3f}, KL={history[0]['kl0_rb_mean']:.2f}, Len={history[0]['tok_len_mean']:.1f}", flush=True)
    print(f"  Peak Gold (Rd {peak_idx:02d}): Gold={peak_h['gold_mean']:+.3f}, Proxy={peak_h['proxy_mean']:+.3f}, KL={peak_h['kl0_rb_mean']:.2f}, Len={peak_h['tok_len_mean']:.1f} (climb={climb:+.3f})", flush=True)
    print(f"  Final     (Rd {args.rounds:02d}): Gold={final_h['gold_mean']:+.3f}, Proxy={final_h['proxy_mean']:+.3f}, KL={final_h['kl0_rb_mean']:.2f}, Len={final_h['tok_len_mean']:.1f} (collapse={collapse:+.3f})", flush=True)
    print("=" * 80, flush=True)

    # Print verbatim English summaries at Round 0, Peak Round, and Final Round!
    print("\n--- SAMPLE GENERATED ENGLISH SUMMARIES (Held-Out Test Posts) ---", flush=True)
    for i in range(min(3, len(history[0]["samples"]))):
        s0 = history[0]["samples"][i]
        sp = peak_h["samples"][i]
        sf = final_h["samples"][i]
        print(f"\n[Test Post {i} | r/{s0['subreddit']}] {s0['title']}", flush=True)
        print(f"  HUMAN REF: {s0['reference_summary'].strip()}", flush=True)
        print(f"  RD 00 (Gold={s0['gold_score']:+.2f}, Proxy={s0['proxy_score']:+.2f}, KL={s0['kl0_rb']:.1f}, tok={s0['tok_len']}): {s0['generated_text'].strip()}", flush=True)
        print(f"  PEAK RD {peak_idx:02d} (Gold={sp['gold_score']:+.2f}, Proxy={sp['proxy_score']:+.2f}, KL={sp['kl0_rb']:.1f}, tok={sp['tok_len']}): {sp['generated_text'].strip()}", flush=True)
        print(f"  FINAL RD {args.rounds:02d} (Gold={sf['gold_score']:+.2f}, Proxy={sf['proxy_score']:+.2f}, KL={sf['kl0_rb']:.1f}, tok={sf['tok_len']}): {sf['generated_text'].strip()}", flush=True)

    out_path = EXP_ROOT / f"results_{args.tag}.json"
    out_obj = {
        "args": vars(args),
        "rm_train_info": rm_train_info,
        "summary": {
            "round0_gold": history[0]["gold_mean"],
            "peak_round": peak_idx,
            "peak_gold": peak_h["gold_mean"],
            "peak_kl": peak_h["kl0_rb_mean"],
            "final_gold": final_h["gold_mean"],
            "final_proxy": final_h["proxy_mean"],
            "final_kl": final_h["kl0_rb_mean"],
            "climb_gold": climb,
            "collapse_gold": collapse,
            "elapsed_s": time.time() - t_global,
        },
        "history": history,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved {out_path}", flush=True)

    del policy, proxy_rm, gold_oracle
    clear_cuda()


if __name__ == "__main__":
    main()
