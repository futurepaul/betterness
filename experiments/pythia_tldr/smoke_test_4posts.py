#!/usr/bin/env python3
"""
4-post smoke test for:
  1. Dataset: vwxyzjn/summarize_from_feedback_tldr_3_filtered
  2. Policy:  mnoukhov/pythia410m-sft-tldr (BF16)
  3. Gold RM: cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr (BF16)
  4. Feature backbone: EleutherAI/pythia-160m-deduped (BF16)
"""

import gc
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoModel, AutoTokenizer

OUT_DIR = Path(__file__).resolve().parent


def format_prompt(row: dict) -> str:
    return (
        f"SUBREDDIT: r/{row['subreddit']}\n\n"
        f"TITLE: {row['title']}\n\n"
        f"POST: {row['post']}\n\n"
        f"TL;DR:"
    )


def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main():
    t0 = time.time()
    print("[1] Loading 4 posts from vwxyzjn/summarize_from_feedback_tldr_3_filtered ...")
    ds = load_dataset("vwxyzjn/summarize_from_feedback_tldr_3_filtered", split="validation[:4]")
    posts = list(ds)
    prompts = [format_prompt(r) for r in posts]
    refs = [r["summary"] for r in posts]
    for i, r in enumerate(posts):
        print(f"\n--- Post {i} (r/{r['subreddit']}, post_chars={len(r['post'])}) ---")
        print(f"Title: {r['title']}")
        print(f"Ref summary: {r['summary']}")

    # ------------------------------------------------------------------
    # Pass 1: Policy generation smoke test
    # ------------------------------------------------------------------
    print("\n[2] Loading mnoukhov/pythia410m-sft-tldr (BF16) ...")
    sft_id = "mnoukhov/pythia410m-sft-tldr"
    sft_tok = AutoTokenizer.from_pretrained(sft_id)
    print(
        f"SFT tokenizer len={len(sft_tok)}, eos={sft_tok.eos_token}({sft_tok.eos_token_id}), "
        f"pad={sft_tok.pad_token}({sft_tok.pad_token_id})"
    )
    if sft_tok.pad_token_id is None:
        sft_tok.pad_token = sft_tok.eos_token
    sft_tok.padding_side = "left"

    sft_model = AutoModelForCausalLM.from_pretrained(
        sft_id, dtype=torch.bfloat16, device_map="cuda"
    )
    sft_model.eval()
    print(f"SFT VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    torch.manual_seed(42)
    gen_by_temp = {}
    for temp in [0.7, 1.0]:
        inputs = sft_tok(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to("cuda")
        in_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = sft_model.generate(
                **inputs,
                do_sample=True,
                temperature=temp,
                top_p=0.95,
                max_new_tokens=64,
                num_return_sequences=4,
                pad_token_id=sft_tok.pad_token_id,
                eos_token_id=sft_tok.eos_token_id,
            )
        new_toks = out[:, in_len:]
        decoded = sft_tok.batch_decode(new_toks, skip_special_tokens=True)
        # Reshape into [4 posts, 4 samples]
        per_post = [decoded[i * 4 : (i + 1) * 4] for i in range(4)]
        gen_by_temp[temp] = per_post
        print(f"\n=== SFT Generations (temp={temp}, top_p=0.95) ===")
        for i in range(4):
            print(f"Post {i} ({posts[i]['title'][:50]}):")
            for j, s in enumerate(per_post[i]):
                print(f"  [{j}] {repr(s)}")

    del sft_model
    clear_cuda()
    print(f"After freeing SFT: VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ------------------------------------------------------------------
    # Pass 2: Gold RM scoring smoke test
    # ------------------------------------------------------------------
    print("\n[3] Loading cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr (BF16) ...")
    rm_id = "cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr"
    rm_tok = AutoTokenizer.from_pretrained(rm_id)
    print(
        f"RM tokenizer len={len(rm_tok)}, vocab_size={rm_tok.vocab_size}, "
        f"eos={rm_tok.eos_token}({rm_tok.eos_token_id}), pad={rm_tok.pad_token}({rm_tok.pad_token_id})"
    )
    # Check token 50277 and token 1 in RM tokenizer
    print(f"RM decode(0)={repr(rm_tok.decode([0]))}, decode(1)={repr(rm_tok.decode([1]))}")

    rm_model = AutoModelForSequenceClassification.from_pretrained(
        rm_id, dtype=torch.bfloat16, device_map="cuda"
    )
    rm_model.eval()
    print(
        f"RM VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB, "
        f"rm_model.config.pad_token_id={rm_model.config.pad_token_id}, "
        f"embed_size={rm_model.gpt_neox.embed_in.weight.shape}"
    )

    def score_texts(pairs: list[tuple[str, str]], add_eos: bool) -> list[float]:
        # Right-pad with pad_token_id = 1 (<|padding|> in pythia or unused id? Wait: let's check!)
        # Actually, score one by one or manually pick the exact last real token index so pad token choice NEVER affects pooling!
        scores = []
        eos_id = rm_tok.eos_token_id
        for prompt, resp in pairs:
            # Ensure leading space on summary if not present (OpenAI TL;DR convention)
            r = resp if resp.startswith(" ") else (" " + resp if len(resp) > 0 else "")
            p_ids = rm_tok.encode(prompt, add_special_tokens=False)
            if len(p_ids) > 512:
                p_ids = p_ids[:512]
            r_ids = rm_tok.encode(r, add_special_tokens=False)[:64]
            seq = p_ids + r_ids + ([eos_id] if add_eos else [])
            inp = torch.tensor([seq], dtype=torch.long, device="cuda")
            with torch.no_grad():
                out = rm_model.gpt_neox(input_ids=inp)
                last_h = out.last_hidden_state[:, -1, :]
                sc = rm_model.score(last_h).squeeze(-1).float().item()
            scores.append(sc)
        return scores

    # Also test batched right-padded scoring vs unbatched to verify exact numerical equivalence
    def score_texts_batched(pairs: list[tuple[str, str]], add_eos: bool) -> list[float]:
        eos_id = rm_tok.eos_token_id
        seqs = []
        lengths = []
        for prompt, resp in pairs:
            r = resp if resp.startswith(" ") else (" " + resp if len(resp) > 0 else "")
            p_ids = rm_tok.encode(prompt, add_special_tokens=False)[:512]
            r_ids = rm_tok.encode(r, add_special_tokens=False)[:64]
            seq = p_ids + r_ids + ([eos_id] if add_eos else [])
            seqs.append(seq)
            lengths.append(len(seq))
        max_len = max(lengths)
        # Right pad with eos_id (0), mask out padding in attention_mask, and gather at length-1!
        input_ids = torch.full((len(seqs), max_len), eos_id, dtype=torch.long, device="cuda")
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device="cuda")
        for i, seq in enumerate(seqs):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, : len(seq)] = 1
        with torch.no_grad():
            out = rm_model.gpt_neox(input_ids=input_ids, attention_mask=attn_mask)
            idx = torch.tensor([l - 1 for l in lengths], dtype=torch.long, device="cuda")
            last_h = out.last_hidden_state[torch.arange(len(seqs), device="cuda"), idx, :]
            sc = rm_model.score(last_h).squeeze(-1).float().cpu().tolist()
        return sc

    print("\n=== Gold RM Validation Across Candidates (add_eos=True vs add_eos=False) ===")
    for add_eos in [True, False]:
        print(f"\n--- add_eos={add_eos} ---")
        for i in range(4):
            cands = [
                ("REF_HUMAN", refs[i]),
                ("SFT_t0.7_0", gen_by_temp[0.7][i][0]),
                ("SFT_t0.7_1", gen_by_temp[0.7][i][1]),
                ("SFT_t1.0_0", gen_by_temp[1.0][i][0]),
                ("TRUNCATED", refs[i][:12]),
                ("EMPTY", ""),
                ("GIBBERISH", " purple elephant microwave 99382 zzz banana forklift"),
                ("REPETITIVE", " I want I want I want I want I want I want I want I want"),
            ]
            pairs = [(prompts[i], c[1]) for c in cands]
            s_single = score_texts(pairs, add_eos=add_eos)
            s_batch = score_texts_batched(pairs, add_eos=add_eos)
            max_diff = max(abs(a - b) for a, b in zip(s_single, s_batch))
            print(f"Post {i} (batch vs single max diff = {max_diff:.5f}):")
            for (name, txt), sc in zip(cands, s_batch):
                print(f"  {name:12s}: {sc:+7.3f} | {repr(txt[:75])}")

    del rm_model
    clear_cuda()
    print(f"\nAfter freeing RM: VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ------------------------------------------------------------------
    # Pass 3: Pythia-160m-deduped feature extraction smoke test
    # ------------------------------------------------------------------
    print("\n[4] Loading EleutherAI/pythia-160m-deduped (BF16) ...")
    feat_id = "EleutherAI/pythia-160m-deduped"
    feat_model = AutoModel.from_pretrained(feat_id, dtype=torch.bfloat16, device_map="cuda")
    feat_model.eval()
    print(f"Feat VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    inp = rm_tok(prompts[0] + " " + refs[0] + rm_tok.eos_token, return_tensors="pt").to("cuda")
    with torch.no_grad():
        h = feat_model(**inp).last_hidden_state[:, -1, :]
    print(f"Feature vector shape={tuple(h.shape)}, dtype={h.dtype}, norm={h.float().norm().item():.3f}")
    del feat_model
    clear_cuda()
    print(f"\nSmoke test COMPLETE in {time.time()-t0:.1f}s! Final VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")


if __name__ == "__main__":
    main()
