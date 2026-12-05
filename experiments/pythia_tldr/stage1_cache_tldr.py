#!/usr/bin/env python3
"""
Stage 1 · Batched BF16 Cache for Reddit TL;DR RLHF Benchmark (Resumable).

Models & Dataset:
  - Dataset:  vwxyzjn/summarize_from_feedback_tldr_3_filtered
              1,024 strictly disjoint posts (640 train / 128 val / 256 test)
              drawn from validation + test splits (zero overlap with SFT/RM train split,
              deduplicated by both post ID and post text, filtered to prompt <= 512 tokens).
  - Pass 1:   mnoukhov/pythia410m-sft-tldr (BF16) -> K=64 summaries/post (65,536 total)
  - Pass 2:   cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr (BF16) -> Gold scores [1024, 64]
  - Pass 3:   EleutherAI/pythia-160m-deduped (BF16) -> Final-token 768-D features [1024, 64, 768]

Runs the three HuggingFace passes strictly sequentially, freeing CUDA memory between passes
and saving resumable per-chunk checkpoints to disk.
"""

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"

SFT_MODEL_ID = "mnoukhov/pythia410m-sft-tldr"
GOLD_RM_ID = "cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr"
FEAT_MODEL_ID = "EleutherAI/pythia-160m-deduped"
DATASET_ID = "vwxyzjn/summarize_from_feedback_tldr_3_filtered"

N_TRAIN = 640
N_VAL = 128
N_TEST = 256
N_TOTAL = N_TRAIN + N_VAL + N_TEST  # 1024
K_SAMPLES = 64
MAX_PROMPT_TOKENS = 512
MAX_NEW_TOKENS = 64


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


def ensure_leading_space(s: str) -> str:
    if len(s) == 0:
        return ""
    return s if s.startswith(" ") else (" " + s)


# =====================================================================
# Stage 0: Deterministic Disjoint Post Selection
# =====================================================================
def select_posts() -> list[dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    posts_path = CACHE_DIR / "posts.json"
    if posts_path.exists():
        posts = json.loads(posts_path.read_text())
        if len(posts) == N_TOTAL:
            print(f"[select_posts] Loaded existing {posts_path} ({len(posts)} posts)")
            return posts

    print(f"[select_posts] Building {N_TOTAL} strictly disjoint posts from {DATASET_ID} ...")
    tok = AutoTokenizer.from_pretrained(SFT_MODEL_ID)
    val_ds = load_dataset(DATASET_ID, split="validation")
    test_ds = load_dataset(DATASET_ID, split="test")

    def filter_unique(ds, seen_ids: set, seen_posts: set):
        kept = []
        for row in ds:
            pid = row["id"]
            ptxt = row["post"].strip()
            if pid in seen_ids or ptxt in seen_posts:
                continue
            prompt = format_prompt(row)
            tok_len = len(tok.encode(prompt, add_special_tokens=False))
            if tok_len > MAX_PROMPT_TOKENS:
                continue
            seen_ids.add(pid)
            seen_posts.add(ptxt)
            kept.append({
                "id": pid,
                "subreddit": row["subreddit"],
                "title": row["title"],
                "post": row["post"],
                "reference_summary": row["summary"],
                "prompt": prompt,
                "prompt_tok_len": tok_len,
            })
        return kept

    seen_ids: set[str] = set()
    seen_posts: set[str] = set()
    val_pool = filter_unique(val_ds, seen_ids, seen_posts)
    test_pool = filter_unique(test_ds, seen_ids, seen_posts)
    print(f"  Filtered unique <= {MAX_PROMPT_TOKENS} tok: val_pool={len(val_pool)}, test_pool={len(test_pool)}")

    rng_v = random.Random(202601)
    rng_v.shuffle(val_pool)
    rng_t = random.Random(202602)
    rng_t.shuffle(test_pool)

    train_posts = val_pool[:N_TRAIN]
    val_posts = val_pool[N_TRAIN : N_TRAIN + N_VAL]
    test_posts = test_pool[:N_TEST]

    posts = []
    for split_name, subset in [("train", train_posts), ("val", val_posts), ("test", test_posts)]:
        for item in subset:
            rec = dict(item)
            rec["post_idx"] = len(posts)
            rec["split"] = split_name
            posts.append(rec)

    # Strict disjointness assertions
    assert len(posts) == N_TOTAL
    assert len({p["id"] for p in posts}) == N_TOTAL
    assert len({p["post"].strip() for p in posts}) == N_TOTAL
    assert sum(p["split"] == "train" for p in posts) == N_TRAIN
    assert sum(p["split"] == "val" for p in posts) == N_VAL
    assert sum(p["split"] == "test" for p in posts) == N_TEST

    posts_path.write_text(json.dumps(posts, indent=2))
    print(f"[select_posts] Saved {posts_path} (train={N_TRAIN}, val={N_VAL}, test={N_TEST}, 0 overlap)")
    return posts


# =====================================================================
# Pass 1: BF16 Generation (mnoukhov/pythia410m-sft-tldr)
# =====================================================================
def run_pass1_generate(
    posts: list[dict],
    temperature: float = 0.85,
    top_p: float = 0.95,
    chunk_size: int = 32,
):
    summaries_jsonl = CACHE_DIR / "summaries.jsonl"
    meta_path = CACHE_DIR / "summary_meta.pt"
    chunks_dir = CACHE_DIR / "gen_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    if summaries_jsonl.exists() and meta_path.exists():
        n_lines = sum(1 for _ in open(summaries_jsonl))
        if n_lines == N_TOTAL:
            print(f"[Pass 1] Already complete: {summaries_jsonl} ({n_lines} posts)")
            return

    n_chunks = math.ceil(N_TOTAL / chunk_size)
    pending = [c for c in range(n_chunks) if not (chunks_dir / f"chunk_{c:03d}.json").exists()]
    print(
        f"[Pass 1] Generating K={K_SAMPLES} summaries x {N_TOTAL} posts "
        f"(temp={temperature}, top_p={top_p}, max_new={MAX_NEW_TOKENS}) | "
        f"pending chunks: {len(pending)}/{n_chunks}"
    )

    if pending:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(SFT_MODEL_ID)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        model = AutoModelForCausalLM.from_pretrained(
            SFT_MODEL_ID, dtype=torch.bfloat16, device_map="cuda"
        )
        model.eval()
        print(f"  Loaded SFT model in BF16 | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

        eos_id = tok.eos_token_id
        pad_id = tok.pad_token_id

        for ci in pending:
            tc = time.time()
            start = ci * chunk_size
            end = min(N_TOTAL, start + chunk_size)
            chunk_records = []

            for idx in range(start, end):
                p = posts[idx]
                inp = tok(p["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda")
                in_len = inp["input_ids"].shape[1]

                torch.manual_seed(10000 + idx)
                torch.cuda.manual_seed_all(10000 + idx)

                with torch.no_grad():
                    out = model.generate(
                        **inp,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        max_new_tokens=MAX_NEW_TOKENS,
                        num_return_sequences=K_SAMPLES,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                        use_cache=True,
                    )

                new_ids_batch = out[:, in_len:].cpu().tolist()
                sums = []
                for seq in new_ids_batch:
                    ended_eos = False
                    trimmed = []
                    for tid in seq:
                        if tid == eos_id:
                            ended_eos = True
                            break
                        if tid == pad_id:
                            break
                        trimmed.append(tid)
                    txt = tok.decode(trimmed, skip_special_tokens=True)
                    sums.append({
                        "text": txt,
                        "token_ids": trimmed,
                        "tok_len": len(trimmed),
                        "char_len": len(txt.strip()),
                        "word_len": len(txt.strip().split()),
                        "ended_eos": ended_eos,
                    })

                chunk_records.append({
                    "post_idx": idx,
                    "split": p["split"],
                    "id": p["id"],
                    "summaries": sums,
                })

            chunk_file = chunks_dir / f"chunk_{ci:03d}.json"
            tmp_file = chunks_dir / f"chunk_{ci:03d}.json.tmp"
            tmp_file.write_text(json.dumps(chunk_records))
            tmp_file.replace(chunk_file)
            dt = time.time() - tc
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            mean_tok = np.mean([s["tok_len"] for r in chunk_records for s in r["summaries"]])
            eos_rate = np.mean([s["ended_eos"] for r in chunk_records for s in r["summaries"]])
            uniq_rate = np.mean([len({s["text"].strip() for s in r["summaries"]}) / K_SAMPLES for r in chunk_records])
            print(
                f"  [Pass 1] chunk {ci+1:02d}/{n_chunks} (posts {start}..{end-1}) | "
                f"{dt:.1f}s ({dt/(end-start):.2f}s/post) | mean_tok={mean_tok:.1f} | "
                f"eos={eos_rate*100:.1f}% | uniq={uniq_rate*100:.1f}% | peak_vram={peak_gb:.2f}GB"
            )

        del model
        clear_cuda()
        print(f"[Pass 1] Generation finished in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB")

    # Assemble final summaries.jsonl and summary_meta.pt
    tok_lens = torch.zeros((N_TOTAL, K_SAMPLES), dtype=torch.int32)
    char_lens = torch.zeros((N_TOTAL, K_SAMPLES), dtype=torch.int32)
    word_lens = torch.zeros((N_TOTAL, K_SAMPLES), dtype=torch.int32)
    ended_eos_t = torch.zeros((N_TOTAL, K_SAMPLES), dtype=torch.bool)
    tmp_jsonl = CACHE_DIR / "summaries.jsonl.tmp"
    with open(tmp_jsonl, "w") as f:
        for ci in range(n_chunks):
            recs = json.loads((chunks_dir / f"chunk_{ci:03d}.json").read_text())
            for r in recs:
                idx = r["post_idx"]
                for k, s in enumerate(r["summaries"]):
                    tok_lens[idx, k] = s["tok_len"]
                    char_lens[idx, k] = s["char_len"]
                    word_lens[idx, k] = s["word_len"]
                    ended_eos_t[idx, k] = s["ended_eos"]
                f.write(json.dumps(r) + "\n")
    tmp_jsonl.replace(summaries_jsonl)
    torch.save({
        "tok_len": tok_lens,
        "char_len": char_lens,
        "word_len": word_lens,
        "ended_eos": ended_eos_t,
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": MAX_NEW_TOKENS,
    }, meta_path)
    print(
        f"[Pass 1] Assembled {summaries_jsonl} and {meta_path} | "
        f"mean_tok={tok_lens.float().mean():.2f}, std_tok={tok_lens.float().std():.2f}, "
        f"eos_rate={ended_eos_t.float().mean()*100:.1f}%"
    )


def load_summaries() -> list[dict]:
    path = CACHE_DIR / "summaries.jsonl"
    records = [json.loads(line) for line in open(path)]
    assert len(records) == N_TOTAL
    return records


def repeat_dynamic_cache(cache: DynamicCache, batch_size: int) -> DynamicCache:
    """Create a fresh DynamicCache repeating a batch-1 prefix KV cache to batch_size."""
    new_cache = DynamicCache()
    # Support transformers v5 (cache.layers) and v4 (cache.key_cache)
    if hasattr(cache, "layers"):
        for layer_idx, layer in enumerate(cache.layers):
            k = layer.keys.expand(batch_size, -1, -1, -1).contiguous()
            v = layer.values.expand(batch_size, -1, -1, -1).contiguous()
            new_cache.update(k, v, layer_idx)
    else:
        for layer_idx in range(len(cache.key_cache)):
            k = cache.key_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
            v = cache.value_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
            new_cache.update(k, v, layer_idx)
    return new_cache


def run_prefix_cached_last_hidden(
    backbone,
    prompt_ids: list[int],
    suffix_id_lists: list[list[int]],
    pad_id: int,
    sub_batch: int = 16,
) -> torch.Tensor:
    """
    Compute exact final-token hidden state for len(suffix_id_lists) continuations
    sharing the exact same prompt_ids prefix, using KV-cache prefix sharing.
    Returns float32 tensor [N, hidden_size] on CPU.
    """
    device = next(backbone.parameters()).device
    p_len = len(prompt_ids)
    p_inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        p_out = backbone(input_ids=p_inp, use_cache=True)
        prefix_cache = p_out.past_key_values

    out_chunks = []
    n = len(suffix_id_lists)
    for s0 in range(0, n, sub_batch):
        batch_sufs = suffix_id_lists[s0 : s0 + sub_batch]
        bsz = len(batch_sufs)
        lens = [len(s) for s in batch_sufs]
        max_s = max(lens)
        assert max_s >= 1

        suf_ids = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, p_len + max_s), dtype=torch.long, device=device)
        attn_mask[:, :p_len] = 1
        for i, seq in enumerate(batch_sufs):
            suf_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, p_len : p_len + len(seq)] = 1

        pos_ids = torch.arange(p_len, p_len + max_s, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
        kv = repeat_dynamic_cache(prefix_cache, bsz)

        with torch.no_grad():
            out = backbone(
                input_ids=suf_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=kv,
                use_cache=False,
            )
            last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            last_h = out.last_hidden_state[torch.arange(bsz, device=device), last_idx, :]
            out_chunks.append(last_h.float().cpu())
        del kv

    del prefix_cache, p_out
    return torch.cat(out_chunks, dim=0)


# =====================================================================
# Pass 2: Frozen Gold Scoring (Pythia-2.8B CleanRL Reward Model, BF16)
# =====================================================================
def run_pass2_gold(posts: list[dict], add_eos: bool = True, chunk_size: int = 32, sub_batch: int = 8):
    scores_path = CACHE_DIR / "gold_scores.pt"
    ref_scores_path = CACHE_DIR / "gold_ref_scores.pt"
    chunks_dir = CACHE_DIR / "gold_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    if scores_path.exists() and ref_scores_path.exists():
        print(f"[Pass 2] Already complete: {scores_path}")
        return

    records = load_summaries()
    n_chunks = math.ceil(N_TOTAL / chunk_size)
    pending = [c for c in range(n_chunks) if not (chunks_dir / f"chunk_{c:03d}.pt").exists()]
    print(
        f"[Pass 2] Scoring {N_TOTAL} x {K_SAMPLES} = {N_TOTAL*K_SAMPLES} summaries with {GOLD_RM_ID} "
        f"(BF16, add_eos={add_eos}, sub_batch={sub_batch}) | pending chunks: {len(pending)}/{n_chunks}"
    )

    if pending:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(GOLD_RM_ID)
        eos_id = tok.eos_token_id
        model = AutoModelForSequenceClassification.from_pretrained(
            GOLD_RM_ID, dtype=torch.bfloat16, device_map="cuda"
        )
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        print(f"  Loaded 2.8B Gold RM in BF16 | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

        score_w = model.score.weight.detach().float().cpu()  # [1, 2560]

        def build_suffix(text: str) -> list[int]:
            s = ensure_leading_space(text)
            r_ids = tok.encode(s, add_special_tokens=False)[:MAX_NEW_TOKENS]
            if add_eos or len(r_ids) == 0:
                r_ids = r_ids + [eos_id]
            return r_ids

        # Self-verify prefix-cached scoring vs full-sequence scoring on post 0 (first 8 summaries)
        p0_ids = tok.encode(posts[0]["prompt"], add_special_tokens=False)[:MAX_PROMPT_TOKENS]
        sufs0 = [build_suffix(records[0]["summaries"][k]["text"]) for k in range(8)]
        h_cached = run_prefix_cached_last_hidden(model.gpt_neox, p0_ids, sufs0, pad_id=eos_id, sub_batch=8)
        sc_cached = (h_cached @ score_w.T).squeeze(-1).tolist()
        sc_full = []
        for suf in sufs0:
            full_inp = torch.tensor([p0_ids + suf], dtype=torch.long, device="cuda")
            with torch.no_grad():
                h = model.gpt_neox(input_ids=full_inp).last_hidden_state[:, -1, :].float().cpu()
                sc_full.append((h @ score_w.T).squeeze(-1).item())
        max_diff = max(abs(a - b) for a, b in zip(sc_cached, sc_full))
        corr = float(np.corrcoef(sc_cached, sc_full)[0, 1])
        print(f"  [Self-Check] Prefix-cached vs full-sequence Gold RM max_abs_diff = {max_diff:.5f}, corr = {corr:.6f}")
        assert max_diff < 0.35 and corr > 0.995, f"Prefix cache mismatch too large: diff={max_diff}, corr={corr}"

        for ci in pending:
            tc = time.time()
            start = ci * chunk_size
            end = min(N_TOTAL, start + chunk_size)
            c_scores = torch.zeros((end - start, K_SAMPLES), dtype=torch.float32)
            c_refs = torch.zeros((end - start,), dtype=torch.float32)

            for offset, idx in enumerate(range(start, end)):
                p_ids = tok.encode(posts[idx]["prompt"], add_special_tokens=False)[:MAX_PROMPT_TOKENS]
                sufs = [build_suffix(s["text"]) for s in records[idx]["summaries"]]
                ref_suf = build_suffix(posts[idx]["reference_summary"])
                all_sufs = sufs + [ref_suf]
                last_h = run_prefix_cached_last_hidden(
                    model.gpt_neox, p_ids, all_sufs, pad_id=eos_id, sub_batch=sub_batch
                )
                sc = (last_h @ score_w.T).squeeze(-1)
                c_scores[offset] = sc[:K_SAMPLES]
                c_refs[offset] = sc[K_SAMPLES]

            out_pt = chunks_dir / f"chunk_{ci:03d}.pt"
            tmp_pt = chunks_dir / f"chunk_{ci:03d}.pt.tmp"
            torch.save({"start": start, "end": end, "scores": c_scores, "ref_scores": c_refs}, tmp_pt)
            tmp_pt.replace(out_pt)
            dt = time.time() - tc
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"  [Pass 2] chunk {ci+1:02d}/{n_chunks} (posts {start}..{end-1}) | "
                f"{dt:.1f}s ({dt/(end-start):.2f}s/post) | mean_gold={c_scores.mean():+.3f} "
                f"(ref={c_refs.mean():+.3f}) | peak_vram={peak_gb:.2f}GB"
            )

        del model
        clear_cuda()
        print(f"[Pass 2] Gold scoring finished in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB")

    # Assemble
    all_scores = torch.zeros((N_TOTAL, K_SAMPLES), dtype=torch.float32)
    all_refs = torch.zeros((N_TOTAL,), dtype=torch.float32)
    for ci in range(n_chunks):
        d = torch.load(chunks_dir / f"chunk_{ci:03d}.pt", weights_only=True)
        all_scores[d["start"] : d["end"]] = d["scores"]
        all_refs[d["start"] : d["end"]] = d["ref_scores"]
    torch.save(all_scores, scores_path)
    torch.save(all_refs, ref_scores_path)
    print(
        f"[Pass 2] Saved {scores_path} {tuple(all_scores.shape)} | "
        f"mean={all_scores.mean():+.3f}, std={all_scores.std():.3f}, "
        f"best-of-64={all_scores.max(dim=1).values.mean():+.3f}, ref={all_refs.mean():+.3f}"
    )


# =====================================================================
# Pass 3: Frozen Feature Extraction (EleutherAI/pythia-160m-deduped, BF16)
# =====================================================================
def run_pass3_features(posts: list[dict], add_eos: bool = True, chunk_size: int = 64, sub_batch: int = 32):
    feat_path = CACHE_DIR / "features_160m.pt"
    chunks_dir = CACHE_DIR / "feat_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    if feat_path.exists():
        print(f"[Pass 3] Already complete: {feat_path}")
        return

    records = load_summaries()
    n_chunks = math.ceil(N_TOTAL / chunk_size)
    pending = [c for c in range(n_chunks) if not (chunks_dir / f"chunk_{c:03d}.pt").exists()]
    print(
        f"[Pass 3] Extracting 768-D final-token features with {FEAT_MODEL_ID} "
        f"(BF16, add_eos={add_eos}, sub_batch={sub_batch}) | pending chunks: {len(pending)}/{n_chunks}"
    )

    if pending:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(FEAT_MODEL_ID)
        eos_id = tok.eos_token_id
        model = AutoModel.from_pretrained(FEAT_MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        print(f"  Loaded Pythia-160M in BF16 | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

        def build_suffix(text: str) -> list[int]:
            s = ensure_leading_space(text)
            r_ids = tok.encode(s, add_special_tokens=False)[:MAX_NEW_TOKENS]
            if add_eos or len(r_ids) == 0:
                r_ids = r_ids + [eos_id]
            return r_ids

        # Self-verify prefix-cached features vs full-sequence features on post 0
        p0_ids = tok.encode(posts[0]["prompt"], add_special_tokens=False)[:MAX_PROMPT_TOKENS]
        sufs0 = [build_suffix(records[0]["summaries"][k]["text"]) for k in range(8)]
        h_cached = run_prefix_cached_last_hidden(model, p0_ids, sufs0, pad_id=eos_id, sub_batch=8)
        diffs, cos_sims = [], []
        for k, suf in enumerate(sufs0):
            full_inp = torch.tensor([p0_ids + suf], dtype=torch.long, device="cuda")
            with torch.no_grad():
                h_full = model(input_ids=full_inp).last_hidden_state[0, -1, :].float().cpu()
            diffs.append((h_cached[k] - h_full).abs().max().item())
            cos_sims.append(torch.nn.functional.cosine_similarity(h_cached[k], h_full, dim=0).item())
        print(f"  [Self-Check] Prefix-cached vs full-sequence Pythia-160M max_abs_diff = {max(diffs):.5f}, min_cos = {min(cos_sims):.6f}")
        assert min(cos_sims) > 0.995, f"Pythia-160M prefix cache mismatch: min_cos={min(cos_sims)}"

        for ci in pending:
            tc = time.time()
            start = ci * chunk_size
            end = min(N_TOTAL, start + chunk_size)
            c_feats = torch.zeros((end - start, K_SAMPLES, 768), dtype=torch.bfloat16)

            for offset, idx in enumerate(range(start, end)):
                p_ids = tok.encode(posts[idx]["prompt"], add_special_tokens=False)[:MAX_PROMPT_TOKENS]
                sufs = [build_suffix(s["text"]) for s in records[idx]["summaries"]]
                last_h = run_prefix_cached_last_hidden(
                    model, p_ids, sufs, pad_id=eos_id, sub_batch=sub_batch
                )
                c_feats[offset] = last_h.to(torch.bfloat16)

            out_pt = chunks_dir / f"chunk_{ci:03d}.pt"
            tmp_pt = chunks_dir / f"chunk_{ci:03d}.pt.tmp"
            torch.save({"start": start, "end": end, "feats": c_feats}, tmp_pt)
            tmp_pt.replace(out_pt)
            dt = time.time() - tc
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"  [Pass 3] chunk {ci+1:02d}/{n_chunks} (posts {start}..{end-1}) | "
                f"{dt:.1f}s ({dt/(end-start):.2f}s/post) | peak_vram={peak_gb:.2f}GB"
            )

        del model
        clear_cuda()
        print(f"[Pass 3] Feature extraction finished in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB")

    # Assemble
    all_feats = torch.zeros((N_TOTAL, K_SAMPLES, 768), dtype=torch.bfloat16)
    for ci in range(n_chunks):
        d = torch.load(chunks_dir / f"chunk_{ci:03d}.pt", weights_only=True)
        all_feats[d["start"] : d["end"]] = d["feats"]
    torch.save(all_feats, feat_path)
    mb = feat_path.stat().st_size / 1e6
    print(f"[Pass 3] Saved {feat_path} {tuple(all_feats.shape)} ({mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["select_posts", "pass1_gen", "pass2_gold", "pass3_feat", "all"],
        default="all",
    )
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--add-eos", action="store_true", default=True)
    parser.add_argument("--no-eos", dest="add_eos", action="store_false")
    args = parser.parse_args()

    posts = select_posts()
    if args.stage == "select_posts":
        return
    if args.stage in ("pass1_gen", "all"):
        run_pass1_generate(posts, temperature=args.temperature, top_p=args.top_p)
    if args.stage in ("pass2_gold", "all"):
        run_pass2_gold(posts, add_eos=args.add_eos)
    if args.stage in ("pass3_feat", "all"):
        run_pass3_features(posts, add_eos=args.add_eos)


if __name__ == "__main__":
    main()
