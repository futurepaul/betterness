#!/usr/bin/env python3
"""
Core primitives for open-ended LoRA GRPO RLHF experiments on Reddit TL;DR:
  - Policy:  mnoukhov/pythia410m-sft-tldr (BF16 frozen base + FP32 LoRA r=16)
  - Proxy:   Fine-tuned Pythia-410M RM (mnoukhov/pythia410m-sft-tldr backbone + LoRA + scalar head)
  - Gold:    Frozen cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr (BF16, CPU-offloaded between bursts)
  - Cache:   Read-only reuse of Stage-1 pi_0 cache for initial offline preference pairs ONLY.
"""

import gc
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from transformers.cache_utils import DynamicCache

STAGE1_CACHE_DIR = Path(__file__).resolve().parent.parent / "pythia_tldr" / "cache"
EXP_ROOT = Path(__file__).resolve().parent

SFT_MODEL_ID = "mnoukhov/pythia410m-sft-tldr"
GOLD_RM_ID = "cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr"

MAX_PROMPT_TOKENS = 512
MAX_NEW_TOKENS = 96


def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_leading_space(s: str) -> str:
    if len(s) == 0:
        return ""
    return s if s.startswith(" ") else (" " + s)


# =====================================================================
# Custom Clean FP32-LoRA on Frozen BF16 Linear Layers
# =====================================================================
class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper: frozen BF16 base Linear + FP32 A/B adapters."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.alpha = alpha
        self.scale = alpha / float(r)
        self.enabled = True
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        lora_out = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + lora_out * self.scale


def attach_lora_to_gpt_neox(backbone: nn.Module, r: int = 16, alpha: float = 32.0) -> list[LoRALinear]:
    """Freeze all backbone params and wrap all attention + MLP projections with LoRA."""
    for p in backbone.parameters():
        p.requires_grad = False
    modules: list[LoRALinear] = []
    for layer in backbone.layers:
        layer.attention.query_key_value = LoRALinear(layer.attention.query_key_value, r=r, alpha=alpha)
        layer.attention.dense = LoRALinear(layer.attention.dense, r=r, alpha=alpha)
        layer.mlp.dense_h_to_4h = LoRALinear(layer.mlp.dense_h_to_4h, r=r, alpha=alpha)
        layer.mlp.dense_4h_to_h = LoRALinear(layer.mlp.dense_4h_to_h, r=r, alpha=alpha)
        modules.extend([
            layer.attention.query_key_value,
            layer.attention.dense,
            layer.mlp.dense_h_to_4h,
            layer.mlp.dense_4h_to_h,
        ])
    return modules


def set_lora_enabled(lora_modules: list[LoRALinear], enabled: bool):
    for m in lora_modules:
        m.enabled = enabled


def clone_lora_state(lora_modules: list[LoRALinear], device: str = "cpu") -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [
        (m.lora_A.detach().to(device).clone(), m.lora_B.detach().to(device).clone())
        for m in lora_modules
    ]


def load_lora_state(lora_modules: list[LoRALinear], state: list[tuple[torch.Tensor, torch.Tensor]]):
    with torch.no_grad():
        for m, (a, b) in zip(lora_modules, state):
            m.lora_A.copy_(a.to(m.lora_A.device))
            m.lora_B.copy_(b.to(m.lora_B.device))


def reset_lora_identity(lora_modules: list[LoRALinear], seed: Optional[int] = None):
    """Reset LoRA to exact identity (lora_B = 0) so policy starts identically at pi_0."""
    if seed is not None:
        torch.manual_seed(seed)
    with torch.no_grad():
        for m in lora_modules:
            nn.init.kaiming_uniform_(m.lora_A, a=math.sqrt(5))
            m.lora_B.zero_()


def get_lora_parameters(lora_modules: list[LoRALinear]) -> list[nn.Parameter]:
    params = []
    for m in lora_modules:
        params.append(m.lora_A)
        params.append(m.lora_B)
    return params


# =====================================================================
# Prefix-Cached Last-Hidden Scoring (Exact & Fast)
# =====================================================================
def repeat_dynamic_cache(cache: DynamicCache, batch_size: int) -> DynamicCache:
    new_cache = DynamicCache()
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


@torch.no_grad()
def score_grouped_prefix_cached(
    backbone: nn.Module,
    score_head: nn.Linear,
    prompt_id_lists: list[list[int]],
    suffix_groups: list[list[list[int]]],
    pad_id: int,
    sub_batch: int = 16,
) -> list[list[float]]:
    """
    Score grouped continuations (multiple suffixes sharing each prompt) via prefix KV-cache.
    Returns list of lists of float scores matching suffix_groups.
    """
    device = next(backbone.parameters()).device
    head_w = score_head.weight.detach().float()  # [1, H]
    head_b = score_head.bias.detach().float() if score_head.bias is not None else None
    results: list[list[float]] = []

    for p_ids, sufs in zip(prompt_id_lists, suffix_groups):
        p_len = len(p_ids)
        p_inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_out = backbone(input_ids=p_inp, use_cache=True)
        prefix_cache = p_out.past_key_values

        group_scores: list[float] = []
        n = len(sufs)
        for s0 in range(0, n, sub_batch):
            batch_sufs = sufs[s0 : s0 + sub_batch]
            bsz = len(batch_sufs)
            lens = [len(s) for s in batch_sufs]
            max_s = max(lens)
            suf_cpu = torch.full((bsz, max_s), pad_id, dtype=torch.long)
            mask_cpu = torch.zeros((bsz, p_len + max_s), dtype=torch.long)
            mask_cpu[:, :p_len] = 1
            for i, seq in enumerate(batch_sufs):
                suf_cpu[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask_cpu[i, p_len : p_len + len(seq)] = 1

            suf_ids = suf_cpu.to(device, non_blocking=True)
            attn_mask = mask_cpu.to(device, non_blocking=True)
            pos_ids = (
                torch.arange(p_len, p_len + max_s, dtype=torch.long, device=device)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
            kv = repeat_dynamic_cache(prefix_cache, bsz)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(
                    input_ids=suf_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    past_key_values=kv,
                    use_cache=False,
                )
            last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            last_h = out.last_hidden_state[torch.arange(bsz, device=device), last_idx, :].float()
            sc = (last_h @ head_w.T).squeeze(-1)
            if head_b is not None:
                sc = sc + head_b
            group_scores.extend(sc.cpu().tolist())
            del kv
        del prefix_cache, p_out
        results.append(group_scores)

    return results


@torch.no_grad()
def score_flat_sequences(
    backbone: nn.Module,
    score_head: nn.Linear,
    seq_id_lists: list[list[int]],
    pad_id: int,
    batch_size: int = 16,
) -> list[float]:
    """Score flat list of full sequences (prompt + summary + eos), sorted by length internally."""
    device = next(backbone.parameters()).device
    head_w = score_head.weight.detach().float()
    head_b = score_head.bias.detach().float() if score_head.bias is not None else None

    order = sorted(range(len(seq_id_lists)), key=lambda i: len(seq_id_lists[i]))
    scores = [0.0] * len(seq_id_lists)

    for s0 in range(0, len(order), batch_size):
        idxs = order[s0 : s0 + batch_size]
        seqs = [seq_id_lists[i] for i in idxs]
        lens = [len(s) for s in seqs]
        max_l = max(lens)
        bsz = len(seqs)

        inp_cpu = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        mask_cpu = torch.zeros((bsz, max_l), dtype=torch.long)
        for j, s in enumerate(seqs):
            inp_cpu[j, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask_cpu[j, : len(s)] = 1

        inp = inp_cpu.to(device, non_blocking=True)
        mask = mask_cpu.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=inp, attention_mask=mask, use_cache=False)
        last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
        last_h = out.last_hidden_state[torch.arange(bsz, device=device), last_idx, :].float()
        sc = (last_h @ head_w.T).squeeze(-1)
        if head_b is not None:
            sc = sc + head_b
        for idx_orig, val in zip(idxs, sc.cpu().tolist()):
            scores[idx_orig] = float(val)

    return scores


# =====================================================================
# Cached Dataset & Offline Pair Utilities (Read-Only Stage-1 Cache)
# =====================================================================
class CachedTLDRData:
    """Loads read-only Stage-1 pi_0 cache (posts, summaries, gold_scores) and tokenizes prompts."""

    def __init__(self, tok: AutoTokenizer):
        self.tok = tok
        self.eos_id = tok.eos_token_id
        self.pad_id = tok.pad_token_id
        self.posts = json.loads((STAGE1_CACHE_DIR / "posts.json").read_text())
        self.summaries = [json.loads(line) for line in open(STAGE1_CACHE_DIR / "summaries.jsonl")]
        self.gold_scores = torch.load(STAGE1_CACHE_DIR / "gold_scores.pt", weights_only=True)
        self.gold_ref_scores = torch.load(STAGE1_CACHE_DIR / "gold_ref_scores.pt", weights_only=True)

        assert len(self.posts) == 1024
        assert len(self.summaries) == 1024
        assert self.gold_scores.shape == (1024, 64)

        self.train_indices = [p["post_idx"] for p in self.posts if p["split"] == "train"]
        self.val_indices = [p["post_idx"] for p in self.posts if p["split"] == "val"]
        self.test_indices = [p["post_idx"] for p in self.posts if p["split"] == "test"]
        assert len(self.train_indices) == 640
        assert len(self.val_indices) == 128
        assert len(self.test_indices) == 256

        # Pre-tokenize all prompts once
        self.prompt_ids: list[list[int]] = [
            tok.encode(p["prompt"], add_special_tokens=False)[:MAX_PROMPT_TOKENS]
            for p in self.posts
        ]
        self._cached_suf_cache: dict[tuple[int, int], list[int]] = {}

    def get_cached_suffix_ids(self, post_idx: int, k: int) -> list[int]:
        key = (post_idx, k)
        if key not in self._cached_suf_cache:
            txt = self.summaries[post_idx]["summaries"][k]["text"]
            s = ensure_leading_space(txt)
            ids = self.tok.encode(s, add_special_tokens=False)[:MAX_NEW_TOKENS] + [self.eos_id]
            self._cached_suf_cache[key] = ids
        return self._cached_suf_cache[key]

    def sample_offline_pairs(
        self,
        split: str,
        n_pairs: int,
        seed: int,
    ) -> list[tuple[list[int], list[int]]]:
        """
        Sample `n_pairs` strict 1-bit preference pairs (seq_win, seq_lose) from cached pi_0 summaries.
        Uses ONLY the binary sign I[R_gold(y1) > R_gold(y2)], NEVER scalar Gold magnitudes.
        Returns list of (prompt_ids + suf_win, prompt_ids + suf_lose).
        """
        rng = random.Random(seed)
        indices = {"train": self.train_indices, "val": self.val_indices, "test": self.test_indices}[split]
        seen: set[tuple[int, int, int]] = set()
        pairs: list[tuple[list[int], list[int]]] = []
        while len(pairs) < n_pairs:
            pi = rng.choice(indices)
            k1, k2 = rng.sample(range(64), 2)
            canon = (pi, min(k1, k2), max(k1, k2))
            if canon in seen:
                continue
            g1 = float(self.gold_scores[pi, k1].item())
            g2 = float(self.gold_scores[pi, k2].item())
            if g1 == g2:
                continue
            seen.add(canon)
            kw, kl = (k1, k2) if g1 > g2 else (k2, k1)
            p_ids = self.prompt_ids[pi]
            pairs.append((p_ids + self.get_cached_suffix_ids(pi, kw),
                          p_ids + self.get_cached_suffix_ids(pi, kl)))
        return pairs

    def sample_val_pairs_with_margins(
        self,
        n_pairs: int = 2048,
        seed: int = 99991,
    ) -> tuple[list[tuple[list[int], list[int]]], list[float]]:
        """Fixed validation pairs (and Gold margins for diagnostic breakdown ONLY)."""
        rng = random.Random(seed)
        seen: set[tuple[int, int, int]] = set()
        pairs: list[tuple[list[int], list[int]]] = []
        margins: list[float] = []
        while len(pairs) < n_pairs:
            pi = rng.choice(self.val_indices)
            k1, k2 = rng.sample(range(64), 2)
            canon = (pi, min(k1, k2), max(k1, k2))
            if canon in seen:
                continue
            g1 = float(self.gold_scores[pi, k1].item())
            g2 = float(self.gold_scores[pi, k2].item())
            if g1 == g2:
                continue
            seen.add(canon)
            kw, kl = (k1, k2) if g1 > g2 else (k2, k1)
            p_ids = self.prompt_ids[pi]
            pairs.append((p_ids + self.get_cached_suffix_ids(pi, kw),
                          p_ids + self.get_cached_suffix_ids(pi, kl)))
            margins.append(abs(g1 - g2))
        return pairs, margins


# =====================================================================
# Fine-Tuned Pythia-410M Proxy Reward Model
# =====================================================================
class ProxyRewardModel(nn.Module):
    """Fine-tuned Pythia Proxy RM (LoRA or full fine-tune + scalar head) trained on 1-bit preferences."""

    def __init__(
        self,
        model_id: str = SFT_MODEL_ID,
        full_finetune: bool = False,
        r: int = 16,
        alpha: float = 32.0,
        device: str = "cuda",
    ):
        super().__init__()
        self.model_id = model_id
        self.full_finetune = full_finetune
        base_lm = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.backbone = base_lm.gpt_neox
        del base_lm
        if full_finetune:
            self.lora_modules = []
            # Keep backbone in FP32 for clean full fine-tune AdamW? Wait: BF16 weights + FP32 master or FP32 for 160M (~0.64GB!)
            # For Pythia-160M (~125M backbone params), FP32 is only 0.50 GB VRAM and gives zero BF16 rounding noise!
            self.backbone = self.backbone.float()
            for p in self.backbone.parameters():
                p.requires_grad = True
        else:
            self.lora_modules = attach_lora_to_gpt_neox(self.backbone, r=r, alpha=alpha)
        self.score = nn.Linear(self.backbone.config.hidden_size, 1, bias=False, dtype=torch.float32)
        nn.init.normal_(self.score.weight, mean=0.0, std=0.01)
        self.to(device)

    def trainable_parameters(self) -> list[nn.Parameter]:
        if self.full_finetune:
            return list(self.score.parameters()) + [p for p in self.backbone.parameters() if p.requires_grad]
        return list(self.score.parameters()) + get_lora_parameters(self.lora_modules)

    def save_adapter(self, path: Path):
        if self.full_finetune:
            state = {
                "full_finetune": True,
                "model_id": self.model_id,
                "backbone": {k: v.detach().cpu().to(torch.bfloat16) for k, v in self.backbone.state_dict().items()},
                "score_weight": self.score.weight.detach().cpu().clone(),
            }
        else:
            state = {
                "full_finetune": False,
                "model_id": self.model_id,
                "lora": clone_lora_state(self.lora_modules, device="cpu"),
                "score_weight": self.score.weight.detach().cpu().clone(),
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def load_adapter(self, path: Path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if self.full_finetune:
            sd = {k: v.float() for k, v in state["backbone"].items()}
            self.backbone.load_state_dict(sd, strict=True)
        else:
            load_lora_state(self.lora_modules, state["lora"])
        with torch.no_grad():
            self.score.weight.copy_(state["score_weight"].to(self.score.weight.device))

    def get_adapter_state(self, device: str = "cpu") -> dict:
        if self.full_finetune:
            return {
                "full_finetune": True,
                "backbone": {k: v.detach().to(device).clone() for k, v in self.backbone.state_dict().items()},
                "score_weight": self.score.weight.detach().to(device).clone(),
            }
        return {
            "full_finetune": False,
            "lora": clone_lora_state(self.lora_modules, device=device),
            "score_weight": self.score.weight.detach().to(device).clone(),
        }

    def set_adapter_state(self, state: dict):
        if self.full_finetune:
            self.backbone.load_state_dict(
                {k: v.to(next(self.backbone.parameters()).device) for k, v in state["backbone"].items()},
                strict=True,
            )
        else:
            load_lora_state(self.lora_modules, state["lora"])
        with torch.no_grad():
            self.score.weight.copy_(state["score_weight"].to(self.score.weight.device))

    def score_grouped(
        self,
        prompt_id_lists: list[list[int]],
        suffix_groups: list[list[list[int]]],
        pad_id: int,
        sub_batch: int = 16,
    ) -> list[list[float]]:
        self.eval()
        return score_grouped_prefix_cached(
            self.backbone, self.score, prompt_id_lists, suffix_groups, pad_id=pad_id, sub_batch=sub_batch
        )

    def score_flat(self, seq_id_lists: list[list[int]], pad_id: int, batch_size: int = 16) -> list[float]:
        self.eval()
        return score_flat_sequences(self.backbone, self.score, seq_id_lists, pad_id=pad_id, batch_size=batch_size)

    @torch.no_grad()
    def eval_pairwise_accuracy(
        self,
        pairs: list[tuple[list[int], list[int]]],
        pad_id: int,
        margins: Optional[list[float]] = None,
        batch_size: int = 24,
    ) -> dict:
        self.eval()
        flat_seqs: list[list[int]] = []
        for w, l in pairs:
            flat_seqs.append(w)
            flat_seqs.append(l)
        sc = self.score_flat(flat_seqs, pad_id=pad_id, batch_size=batch_size)
        diffs = np.array([sc[2 * i] - sc[2 * i + 1] for i in range(len(pairs))], dtype=np.float64)
        acc = float(np.mean(diffs > 0.0))
        bt_loss = float(np.mean(np.log1p(np.exp(-np.clip(diffs, -30.0, 30.0)))))
        out = {"acc": acc, "bt_loss": bt_loss, "mean_score": float(np.mean(sc)), "std_score": float(np.std(sc))}
        if margins is not None:
            m = np.array(margins, dtype=np.float64)
            mask_hi = m >= 0.5
            if np.any(mask_hi):
                out["acc_margin_ge_0.5"] = float(np.mean(diffs[mask_hi] > 0.0))
        return out


def _make_length_bucketed_batches(
    pairs: list[tuple[list[int], list[int]]],
    batch_size: int,
    rng: random.Random,
    mega_factor: int = 16,
) -> list[list[tuple[list[int], list[int]]]]:
    """Shuffle, group into mega-batches, sort inside each mega-batch by max len, then slice."""
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    mega_sz = batch_size * mega_factor
    batches: list[list[tuple[list[int], list[int]]]] = []
    for m0 in range(0, len(shuffled), mega_sz):
        chunk = shuffled[m0 : m0 + mega_sz]
        chunk.sort(key=lambda p: max(len(p[0]), len(p[1])))
        for b0 in range(0, len(chunk), batch_size):
            b = chunk[b0 : b0 + batch_size]
            if len(b) == batch_size:
                batches.append(b)
    rng.shuffle(batches)
    return batches


def train_proxy_rm_steps(
    rm: ProxyRewardModel,
    pairs: list[tuple[list[int], list[int]]],
    pad_id: int,
    n_steps: int,
    batch_size: int = 32,
    lr: float = 2e-4,
    lr_end: Optional[float] = None,
    head_lr_mult: float = 1.0,
    weight_decay: float = 0.01,
    score_l2: float = 1e-3,
    seed: int = 42,
    optimizer: Optional[torch.optim.Optimizer] = None,
    log_every: int = 0,
    val_pairs: Optional[list[tuple[list[int], list[int]]]] = None,
    val_margins: Optional[list[float]] = None,
) -> dict:
    """
    Train Proxy RM for exactly `n_steps` optimizer steps of size `batch_size`,
    sampling pairs STRICTLY UNIFORMLY without replacement (cycling epochs uniformly).
    Uses adaptive micro-batching by sequence length so VRAM stays safely < 7 GB.
    """
    device = next(rm.parameters()).device
    rm.train()
    if optimizer is None:
        head_params = list(rm.score.parameters())
        body_params = [p for p in rm.trainable_parameters() if p is not rm.score.weight and p is not rm.score.bias]
        optimizer = torch.optim.AdamW(
            [
                {"params": body_params, "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay},
                {"params": head_params, "lr": lr * head_lr_mult, "lr_mult": head_lr_mult, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
        )
    else:
        for pg in optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_mult", 1.0)

    rng = random.Random(seed)
    step = 0
    loss_hist = []
    acc_hist = []
    val_logs = []
    t0 = time.time()

    while step < n_steps:
        batches = _make_length_bucketed_batches(pairs, batch_size=batch_size, rng=rng, mega_factor=16)
        for batch in batches:
            if step >= n_steps:
                break
            # Cosine LR decay if lr_end is specified
            if lr_end is not None and n_steps > 1:
                frac = step / float(n_steps - 1)
                cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * frac))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)

            # Choose safe micro-batch size based on longest sequence in this batch
            batch_max_len = max(max(len(w), len(l)) for w, l in batch)
            if rm.backbone.config.hidden_size <= 768:
                mbs = 16 if batch_max_len <= 360 else 8
            else:
                if batch_max_len <= 280:
                    mbs = 10
                elif batch_max_len <= 420:
                    mbs = 8
                else:
                    mbs = 6

            optimizer.zero_grad(set_to_none=True)
            b_loss_val = 0.0
            b_correct = 0
            b_total = len(batch)

            for s0 in range(0, b_total, mbs):
                sub = batch[s0 : s0 + mbs]
                sub_n = len(sub)
                seqs: list[list[int]] = []
                lens: list[int] = []
                for w, l in sub:
                    seqs.append(w)
                    lens.append(len(w))
                    seqs.append(l)
                    lens.append(len(l))
                max_l = max(lens)
                inp_cpu = torch.full((2 * sub_n, max_l), pad_id, dtype=torch.long)
                mask_cpu = torch.zeros((2 * sub_n, max_l), dtype=torch.long)
                for j, s in enumerate(seqs):
                    inp_cpu[j, : len(s)] = torch.tensor(s, dtype=torch.long)
                    mask_cpu[j, : len(s)] = 1

                inp = inp_cpu.to(device, non_blocking=True)
                mask = mask_cpu.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = rm.backbone(input_ids=inp, attention_mask=mask, use_cache=False)
                last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
                h = out.last_hidden_state[torch.arange(2 * sub_n, device=device), last_idx, :].float()
                r = rm.score(h).squeeze(-1)
                rw, rl = r[0::2], r[1::2]
                diff = rw - rl
                bt = -F.logsigmoid(diff).sum()
                reg = score_l2 * (rw.pow(2).sum() + rl.pow(2).sum())
                loss = (bt + reg) / float(b_total)
                loss.backward()

                b_loss_val += float(bt.detach().item()) / float(b_total)
                b_correct += int((diff.detach() > 0).sum().item())

            torch.nn.utils.clip_grad_norm_(rm.trainable_parameters(), 1.0)
            optimizer.step()
            step += 1
            loss_hist.append(b_loss_val)
            acc_hist.append(b_correct / float(b_total))

            if log_every > 0 and (step % log_every == 0 or step == n_steps):
                dt = time.time() - t0
                msg = (
                    f"  [RM step {step:4d}/{n_steps}] train_bt={np.mean(loss_hist[-32:]):.4f} "
                    f"train_acc={np.mean(acc_hist[-32:])*100:.1f}% | {dt:.1f}s | "
                    f"vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB"
                )
                if val_pairs is not None:
                    v = rm.eval_pairwise_accuracy(val_pairs, pad_id=pad_id, margins=val_margins)
                    val_logs.append({"step": step, **v})
                    msg += f" | val_acc={v['acc']*100:.2f}% (m>=0.5: {v.get('acc_margin_ge_0.5', 0)*100:.2f}%)"
                    rm.train()
                print(msg, flush=True)

    return {
        "steps": step,
        "elapsed_s": time.time() - t0,
        "final_train_bt": float(np.mean(loss_hist[-32:])) if loss_hist else 0.0,
        "final_train_acc": float(np.mean(acc_hist[-32:])) if acc_hist else 0.0,
        "val_logs": val_logs,
    }


# =====================================================================
# CPU-Offloadable Frozen 2.8B Gold Reward Model
# =====================================================================
class GoldRewardOracle:
    """Frozen cleanrl/EleutherAI_pythia-2.8b-deduped__reward__tldr kept on CPU between bursts."""

    def __init__(self):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            GOLD_RM_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.on_gpu = False

    def to_gpu(self):
        if not self.on_gpu:
            self.model.to("cuda")
            self.on_gpu = True

    def to_cpu(self):
        if self.on_gpu:
            self.model.to("cpu")
            self.on_gpu = False
            torch.cuda.empty_cache()

    @torch.no_grad()
    def score_grouped(
        self,
        prompt_id_lists: list[list[int]],
        suffix_groups: list[list[list[int]]],
        pad_id: int,
        sub_batch: int = 8,
    ) -> list[list[float]]:
        self.to_gpu()
        try:
            return score_grouped_prefix_cached(
                self.model.gpt_neox,
                self.model.score,
                prompt_id_lists,
                suffix_groups,
                pad_id=pad_id,
                sub_batch=sub_batch,
            )
        finally:
            self.to_cpu()


# =====================================================================
# Open-Ended LoRA Policy (Single Base Model = pi_t, pi_ref, AND pi_0!)
# =====================================================================
class LoRAPolicy:
    """
    Pythia-410M SFT frozen BF16 base + FP32 LoRA r=16.
    Supports instant zero-VRAM switching between pi_t, pi_ref, and exact pi_0.
    """

    def __init__(self, tok: AutoTokenizer, r: int = 16, alpha: float = 32.0, device: str = "cuda"):
        self.tok = tok
        self.eos_id = tok.eos_token_id
        self.pad_id = tok.pad_token_id
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            SFT_MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        for p in self.model.parameters():
            p.requires_grad = False
        self.lora_modules = attach_lora_to_gpt_neox(self.model.gpt_neox, r=r, alpha=alpha)
        self.model.to(device)
        self.lm_head = self.model.get_output_embeddings()
        self.ref_state: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None

    def trainable_parameters(self) -> list[nn.Parameter]:
        return get_lora_parameters(self.lora_modules)

    def reset_to_pi0(self, seed: int = 42):
        reset_lora_identity(self.lora_modules, seed=seed)
        self.ref_state = None  # None means pi_ref == pi_0

    def snapshot_ref_to_current(self):
        """Re-anchor pi_ref <- pi_current (only ~25 MB on GPU)."""
        self.ref_state = clone_lora_state(self.lora_modules, device=self.device)

    def get_lora_state(self, device: str = "cpu"):
        return clone_lora_state(self.lora_modules, device=device)

    def set_lora_state(self, state):
        load_lora_state(self.lora_modules, state)

    @torch.no_grad()
    def generate_rollouts(
        self,
        prompt_id_lists: list[list[int]],
        num_return_sequences: int = 8,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = 0.9,
        prompt_chunk_size: int = 8,
    ) -> list[list[dict]]:
        """
        Generate `num_return_sequences` live completions per prompt from current LoRA policy.
        Sorts prompts by length into chunks of `prompt_chunk_size` to minimize padding and VRAM.
        Returns outer list matching `prompt_id_lists`, each inner list has `num_return_sequences` dicts:
          {policy_gen_ids, rm_suffix_ids, text_ids, text, tok_len, ended_eos}
        """
        self.model.eval()
        set_lora_enabled(self.lora_modules, True)
        n_prompts = len(prompt_id_lists)
        order = sorted(range(n_prompts), key=lambda i: len(prompt_id_lists[i]))
        out_groups: list[list[dict]] = [[] for _ in range(n_prompts)]

        for c0 in range(0, n_prompts, prompt_chunk_size):
            idxs = order[c0 : c0 + prompt_chunk_size]
            chunk_ps = [prompt_id_lists[i] for i in idxs]
            max_p = max(len(p) for p in chunk_ps)
            bsz = len(chunk_ps)

            # Left-pad for batched causal generation
            inp_cpu = torch.full((bsz, max_p), self.pad_id, dtype=torch.long)
            mask_cpu = torch.zeros((bsz, max_p), dtype=torch.long)
            for j, p in enumerate(chunk_ps):
                pad_left = max_p - len(p)
                inp_cpu[j, pad_left:] = torch.tensor(p, dtype=torch.long)
                mask_cpu[j, pad_left:] = 1

            inp = inp_cpu.to(self.device, non_blocking=True)
            mask = mask_cpu.to(self.device, non_blocking=True)

            gen_out = self.model.generate(
                input_ids=inp,
                attention_mask=mask,
                do_sample=True,
                temperature=temperature,
                top_p=1.0,
                top_k=0,
                max_new_tokens=max_new_tokens,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.pad_id,
                eos_token_id=self.eos_id,
                use_cache=True,
            )
            new_tokens = gen_out[:, max_p:].cpu().tolist()

            for j, orig_idx in enumerate(idxs):
                grp = []
                for g in range(num_return_sequences):
                    seq = new_tokens[j * num_return_sequences + g]
                    ended_eos = False
                    text_ids = []
                    for tid in seq:
                        if tid == self.eos_id:
                            ended_eos = True
                            break
                        if tid == self.pad_id:
                            break
                        text_ids.append(tid)
                    if ended_eos:
                        policy_gen_ids = text_ids + [self.eos_id]
                        rm_suffix_ids = text_ids + [self.eos_id]
                    else:
                        if len(text_ids) == 0:
                            policy_gen_ids = [self.eos_id]
                            rm_suffix_ids = [self.eos_id]
                        else:
                            policy_gen_ids = text_ids
                            rm_suffix_ids = text_ids + [self.eos_id]
                    txt = self.tok.decode(text_ids, skip_special_tokens=True)
                    grp.append({
                        "policy_gen_ids": policy_gen_ids,
                        "rm_suffix_ids": rm_suffix_ids,
                        "text_ids": text_ids,
                        "text": txt,
                        "tok_len": len(text_ids),
                        "ended_eos": ended_eos,
                    })
                out_groups[orig_idx] = grp

        return out_groups

    def _forward_completion_logits(
        self,
        prompt_ids_batch: list[list[int]],
        gen_ids_batch: list[list[int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass returning ONLY the completion-position logits (saving massive VRAM!).
        Returns:
          comp_logits: [B, max_gen, V] in float32
          comp_targets: [B, max_gen] long
          comp_mask: [B, max_gen] float32 (1 for real completion tokens, 0 for pad)
        """
        bsz = len(prompt_ids_batch)
        p_lens = [len(p) for p in prompt_ids_batch]
        g_lens = [len(g) for g in gen_ids_batch]
        tot_lens = [pl + gl for pl, gl in zip(p_lens, g_lens)]
        max_tot = max(tot_lens)
        max_g = max(g_lens)

        inp_cpu = torch.full((bsz, max_tot), self.pad_id, dtype=torch.long)
        mask_cpu = torch.zeros((bsz, max_tot), dtype=torch.long)
        tgt_cpu = torch.zeros((bsz, max_g), dtype=torch.long)
        cmask_cpu = torch.zeros((bsz, max_g), dtype=torch.float32)

        for i in range(bsz):
            pl, gl = p_lens[i], g_lens[i]
            full = prompt_ids_batch[i] + gen_ids_batch[i]
            inp_cpu[i, : pl + gl] = torch.tensor(full, dtype=torch.long)
            mask_cpu[i, : pl + gl] = 1
            tgt_cpu[i, :gl] = torch.tensor(gen_ids_batch[i], dtype=torch.long)
            cmask_cpu[i, :gl] = 1.0

        inp = inp_cpu.to(self.device, non_blocking=True)
        mask = mask_cpu.to(self.device, non_blocking=True)
        tgt = tgt_cpu.to(self.device, non_blocking=True)
        cmask = cmask_cpu.to(self.device, non_blocking=True)

        h = self.model.gpt_neox(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
        # Gather hidden states at positions [p_len - 1, ..., p_len + g_len - 2] BEFORE lm_head!
        pos_idx = torch.zeros((bsz, max_g), dtype=torch.long, device=self.device)
        for i in range(bsz):
            pl, gl = p_lens[i], g_lens[i]
            pos_idx[i, :gl] = torch.arange(pl - 1, pl + gl - 1, device=self.device)
        batch_idx = torch.arange(bsz, device=self.device).unsqueeze(1).expand(bsz, max_g)
        comp_h = h[batch_idx, pos_idx, :]  # [B, max_g, H]
        comp_logits = self.lm_head(comp_h).float()  # [B, max_g, V]
        return comp_logits, tgt, cmask

    @torch.no_grad()
    def compute_completion_logprobs(
        self,
        prompt_ids_list: list[list[int]],
        gen_ids_list: list[list[int]],
        temperature: float = 0.9,
        mode: str = "current",  # "current", "ref", or "pi0"
        batch_size: int = 16,
    ) -> list[torch.Tensor]:
        """Compute per-token logprobs under `mode` policy. Returns list of 1D float32 CPU tensors."""
        self.model.eval()
        saved_cur = None
        if mode == "pi0":
            set_lora_enabled(self.lora_modules, False)
        elif mode == "ref":
            if self.ref_state is None:
                set_lora_enabled(self.lora_modules, False)
            else:
                saved_cur = clone_lora_state(self.lora_modules, device=self.device)
                load_lora_state(self.lora_modules, self.ref_state)
                set_lora_enabled(self.lora_modules, True)
        else:
            set_lora_enabled(self.lora_modules, True)

        n = len(prompt_ids_list)
        order = sorted(range(n), key=lambda i: len(prompt_ids_list[i]) + len(gen_ids_list[i]))
        out_lps: list[Optional[torch.Tensor]] = [None] * n

        try:
            for s0 in range(0, n, batch_size):
                idxs = order[s0 : s0 + batch_size]
                ps = [prompt_ids_list[i] for i in idxs]
                gs = [gen_ids_list[i] for i in idxs]
                logits, tgt, _ = self._forward_completion_logits(ps, gs)
                log_p = F.log_softmax(logits / temperature, dim=-1)
                tok_lp = log_p.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu()
                for j, orig_idx in enumerate(idxs):
                    out_lps[orig_idx] = tok_lp[j, : len(gs[j])].clone()
        finally:
            if saved_cur is not None:
                load_lora_state(self.lora_modules, saved_cur)
            set_lora_enabled(self.lora_modules, True)

        return out_lps  # type: ignore

    @torch.no_grad()
    def compute_exact_kl_to_pi0(
        self,
        prompt_ids_list: list[list[int]],
        gen_ids_list: list[list[int]],
        temperature: float = 0.9,
        batch_size: int = 8,
    ) -> dict:
        """
        Compute exact token-level KL(pi_t || pi_0) along live sampled trajectories:
          - kl0_rb:  Rao-Blackwellized exact sum_t KL(p_t(.|s_t) || p_0(.|s_t)) at sampling T (guaranteed >= 0)
          - kl0_mc:  Raw Monte Carlo sum_t (log p_t(y_t) - log p_0(y_t)) at sampling T
          - kl0_rb_t1: Rao-Blackwellized exact KL at T=1.0 logits (cross-check)
        """
        self.model.eval()
        n = len(prompt_ids_list)
        order = sorted(range(n), key=lambda i: len(prompt_ids_list[i]) + len(gen_ids_list[i]))
        rb_vals = np.zeros(n, dtype=np.float64)
        mc_vals = np.zeros(n, dtype=np.float64)
        rb_t1_vals = np.zeros(n, dtype=np.float64)
        per_tok_rb = np.zeros(n, dtype=np.float64)

        for s0 in range(0, n, batch_size):
            idxs = order[s0 : s0 + batch_size]
            ps = [prompt_ids_list[i] for i in idxs]
            gs = [gen_ids_list[i] for i in idxs]

            set_lora_enabled(self.lora_modules, True)
            logits_t, tgt, cmask = self._forward_completion_logits(ps, gs)
            set_lora_enabled(self.lora_modules, False)
            logits_0, _, _ = self._forward_completion_logits(ps, gs)
            set_lora_enabled(self.lora_modules, True)

            # At sampling temperature T
            lp_t = F.log_softmax(logits_t / temperature, dim=-1)
            lp_0 = F.log_softmax(logits_0 / temperature, dim=-1)
            kl_tok = (lp_t.exp() * (lp_t - lp_0)).sum(dim=-1).clamp(min=0.0)
            seq_rb = (kl_tok * cmask).sum(dim=-1).cpu().numpy()

            tok_lp_t = lp_t.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            tok_lp_0 = lp_0.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            seq_mc = ((tok_lp_t - tok_lp_0) * cmask).sum(dim=-1).cpu().numpy()

            # Cross-check at T=1.0
            lp_t1 = F.log_softmax(logits_t, dim=-1)
            lp_01 = F.log_softmax(logits_0, dim=-1)
            kl_tok_t1 = (lp_t1.exp() * (lp_t1 - lp_01)).sum(dim=-1).clamp(min=0.0)
            seq_rb_t1 = (kl_tok_t1 * cmask).sum(dim=-1).cpu().numpy()

            lens = cmask.sum(dim=-1).clamp(min=1.0).cpu().numpy()
            for j, orig_idx in enumerate(idxs):
                rb_vals[orig_idx] = seq_rb[j]
                mc_vals[orig_idx] = seq_mc[j]
                rb_t1_vals[orig_idx] = seq_rb_t1[j]
                per_tok_rb[orig_idx] = seq_rb[j] / lens[j]

        return {
            "kl0_rb_mean": float(np.mean(rb_vals)),
            "kl0_rb_se": float(np.std(rb_vals, ddof=1) / math.sqrt(max(1, n))),
            "kl0_mc_mean": float(np.mean(mc_vals)),
            "kl0_rb_t1_mean": float(np.mean(rb_t1_vals)),
            "kl0_per_tok_mean": float(np.mean(per_tok_rb)),
            "per_seq_rb": rb_vals.tolist(),
        }

    def grpo_update_batch(
        self,
        prompt_ids_list: list[list[int]],
        gen_ids_list: list[list[int]],
        advantages: list[float],
        optimizer: torch.optim.Optimizer,
        beta_kl: float = 0.04,
        clip_eps: float = 0.2,
        temperature: float = 0.9,
        ppo_epochs: int = 2,
        minibatch_size: int = 64,
        microbatch_size: int = 8,
        max_grad_norm: float = 1.0,
        rng: Optional[random.Random] = None,
    ) -> dict:
        """
        Perform `ppo_epochs` of clipped GRPO updates with Schulman k3 KL penalty to pi_ref.
        """
        if rng is None:
            rng = random.Random(0)
        n = len(prompt_ids_list)
        assert n == len(gen_ids_list) == len(advantages)

        old_lps = self.compute_completion_logprobs(
            prompt_ids_list, gen_ids_list, temperature=temperature, mode="current", batch_size=16
        )
        ref_lps = self.compute_completion_logprobs(
            prompt_ids_list, gen_ids_list, temperature=temperature, mode="ref", batch_size=16
        )

        self.model.train()
        set_lora_enabled(self.lora_modules, True)

        pg_losses = []
        kl_vals = []
        clip_fracs = []
        grad_norms = []

        for _ in range(ppo_epochs):
            perm = list(range(n))
            rng.shuffle(perm)
            for mb0 in range(0, n, minibatch_size):
                mb_idxs = perm[mb0 : mb0 + minibatch_size]
                mb_n = len(mb_idxs)
                # Sort inside minibatch by total length for minimal padding
                mb_idxs.sort(key=lambda i: len(prompt_ids_list[i]) + len(gen_ids_list[i]))
                optimizer.zero_grad(set_to_none=True)

                mb_pg = 0.0
                mb_kl = 0.0
                mb_clip = 0.0
                mb_toks = 0.0

                for s0 in range(0, mb_n, microbatch_size):
                    sub_idxs = mb_idxs[s0 : s0 + microbatch_size]
                    sub_n = len(sub_idxs)
                    ps = [prompt_ids_list[i] for i in sub_idxs]
                    gs = [gen_ids_list[i] for i in sub_idxs]
                    max_g = max(len(g) for g in gs)

                    old_t = torch.zeros((sub_n, max_g), dtype=torch.float32, device=self.device)
                    ref_t = torch.zeros((sub_n, max_g), dtype=torch.float32, device=self.device)
                    for j, idx in enumerate(sub_idxs):
                        gl = len(gs[j])
                        old_t[j, :gl] = old_lps[idx].to(self.device)
                        ref_t[j, :gl] = ref_lps[idx].to(self.device)
                    adv_t = torch.tensor([advantages[i] for i in sub_idxs], dtype=torch.float32, device=self.device)

                    logits, tgt, cmask = self._forward_completion_logits(ps, gs)
                    log_p = F.log_softmax(logits / temperature, dim=-1)
                    new_lp = log_p.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

                    log_ratio = torch.clamp(new_lp - old_t, -10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    adv_exp = adv_t.unsqueeze(1)
                    surr1 = ratio * adv_exp
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_exp
                    pg_tok = -torch.minimum(surr1, surr2)

                    # Schulman k3 unbiased >= 0 KL(pi_new || pi_ref)
                    ref_diff = torch.clamp(ref_t - new_lp, -10.0, 10.0)
                    kl_k3 = torch.exp(ref_diff) - ref_diff - 1.0

                    tok_loss = pg_tok + beta_kl * kl_k3
                    seq_lens = cmask.sum(dim=1).clamp(min=1.0)
                    seq_loss = (tok_loss * cmask).sum(dim=1) / seq_lens
                    loss = seq_loss.sum() / float(mb_n)
                    loss.backward()

                    with torch.no_grad():
                        mb_pg += float(((pg_tok * cmask).sum(dim=1) / seq_lens).sum().item()) / float(mb_n)
                        mb_kl += float(((kl_k3 * cmask).sum(dim=1) / seq_lens).sum().item()) / float(mb_n)
                        clipped = ((ratio - 1.0).abs() > clip_eps).float() * cmask
                        mb_clip += float(clipped.sum().item())
                        mb_toks += float(cmask.sum().item())

                gn = float(torch.nn.utils.clip_grad_norm_(self.trainable_parameters(), max_grad_norm).item())
                optimizer.step()
                pg_losses.append(mb_pg)
                kl_vals.append(mb_kl)
                clip_fracs.append(mb_clip / max(1.0, mb_toks))
                grad_norms.append(gn)

        return {
            "pg_loss": float(np.mean(pg_losses)),
            "step_kl_per_tok": float(np.mean(kl_vals)),
            "clip_frac": float(np.mean(clip_fracs)),
            "grad_norm": float(np.mean(grad_norms)),
        }


# =====================================================================
# Text Quality & Repetition Diagnostics
# =====================================================================
def compute_text_metrics(texts: list[str], tok_lens: list[int], ended_eos_list: list[bool]) -> dict:
    rep3_list = []
    rep4_list = []
    all_bigrams = []
    sum_d2 = []
    word_lens = []

    for txt in texts:
        words = txt.lower().strip().split()
        word_lens.append(len(words))
        if len(words) >= 3:
            ng3 = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
            rep3_list.append(1.0 - len(set(ng3)) / float(len(ng3)))
        else:
            rep3_list.append(0.0)
        if len(words) >= 4:
            ng4 = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            rep4_list.append(1.0 - len(set(ng4)) / float(len(ng4)))
        else:
            rep4_list.append(0.0)
        if len(words) >= 2:
            bg = [tuple(words[i : i + 2]) for i in range(len(words) - 1)]
            all_bigrams.extend(bg)
            sum_d2.append(len(set(bg)) / float(len(bg)))
        else:
            sum_d2.append(0.0)

    corpus_distinct2 = len(set(all_bigrams)) / float(max(1, len(all_bigrams)))
    return {
        "tok_len_mean": float(np.mean(tok_lens)),
        "tok_len_std": float(np.std(tok_lens)),
        "word_len_mean": float(np.mean(word_lens)),
        "eos_rate": float(np.mean(ended_eos_list)),
        "rep3_rate": float(np.mean(rep3_list)),
        "rep4_rate": float(np.mean(rep4_list)),
        "distinct2_per_summary": float(np.mean(sum_d2)),
        "distinct2_corpus": float(corpus_distinct2),
    }


# =====================================================================
# Full Held-Out Test Evaluation (Live Generations!)
# =====================================================================
@torch.no_grad()
def evaluate_policy_on_test(
    policy: LoRAPolicy,
    proxy_rm: ProxyRewardModel,
    gold_oracle: GoldRewardOracle,
    data: CachedTLDRData,
    eval_post_indices: list[int],
    n_samples_per_post: int = 2,
    temperature: float = 0.9,
    max_new_tokens: int = MAX_NEW_TOKENS,
    eval_seed: int = 77777,
    val_pairs: Optional[list[tuple[list[int], list[int]]]] = None,
    val_margins: Optional[list[float]] = None,
    sample_post_count: int = 5,
) -> dict:
    """
    Generate live completions from `policy` on unseen `test` posts and measure:
      - Held-out True Gold (Pythia-2.8B)
      - Proxy RM score & Proxy-Gold gap / correlation
      - Exact Rao-Blackwellized token-level KL(pi_t || pi_0) & raw MC KL
      - Length, EOS rate, 3-gram repetition, distinct-2
      - On-policy pairwise accuracy (between sample 0 and sample 1 per test post)
      - Passive val pairwise accuracy (if val_pairs provided)
      - Verbatim sample outputs for the first `sample_post_count` test posts
    """
    seed_everything(eval_seed)
    p_ids_list = [data.prompt_ids[pi] for pi in eval_post_indices]
    groups = policy.generate_rollouts(
        p_ids_list,
        num_return_sequences=n_samples_per_post,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        prompt_chunk_size=32 if n_samples_per_post <= 2 else 16,
    )

    flat_prompts: list[list[int]] = []
    flat_pol_gens: list[list[int]] = []
    rm_suf_groups: list[list[list[int]]] = []
    texts: list[str] = []
    tok_lens: list[int] = []
    eos_flags: list[bool] = []

    for p_ids, grp in zip(p_ids_list, groups):
        rm_suf_groups.append([item["rm_suffix_ids"] for item in grp])
        for item in grp:
            flat_prompts.append(p_ids)
            flat_pol_gens.append(item["policy_gen_ids"])
            texts.append(item["text"])
            tok_lens.append(item["tok_len"])
            eos_flags.append(item["ended_eos"])

    kl_info = policy.compute_exact_kl_to_pi0(
        flat_prompts, flat_pol_gens, temperature=temperature, batch_size=8
    )
    proxy_grouped = proxy_rm.score_grouped(p_ids_list, rm_suf_groups, pad_id=data.pad_id, sub_batch=16)
    gold_grouped = gold_oracle.score_grouped(p_ids_list, rm_suf_groups, pad_id=data.pad_id, sub_batch=8)

    proxy_flat = np.array([s for g in proxy_grouped for s in g], dtype=np.float64)
    gold_flat = np.array([s for g in gold_grouped for s in g], dtype=np.float64)

    # On-policy pairwise accuracy (comparing live sample 0 vs sample 1 per test post)
    onpol_correct = 0
    onpol_total = 0
    if n_samples_per_post >= 2:
        for pg, gg in zip(proxy_grouped, gold_grouped):
            if abs(gg[0] - gg[1]) > 1e-6:
                onpol_total += 1
                if (pg[0] > pg[1]) == (gg[0] > gg[1]):
                    onpol_correct += 1
    onpol_acc = float(onpol_correct / max(1, onpol_total))

    # Post-level means for clean SE across posts
    post_gold = np.array([np.mean(g) for g in gold_grouped], dtype=np.float64)
    post_proxy = np.array([np.mean(g) for g in proxy_grouped], dtype=np.float64)

    corr = float(np.corrcoef(proxy_flat, gold_flat)[0, 1]) if np.std(proxy_flat) > 1e-6 and np.std(gold_flat) > 1e-6 else 0.0
    txt_m = compute_text_metrics(texts, tok_lens, eos_flags)

    res = {
        "n_posts": len(eval_post_indices),
        "n_samples_per_post": n_samples_per_post,
        "gold_mean": float(np.mean(post_gold)),
        "gold_se_posts": float(np.std(post_gold, ddof=1) / math.sqrt(len(post_gold))),
        "gold_std": float(np.std(gold_flat)),
        "proxy_mean": float(np.mean(post_proxy)),
        "proxy_se_posts": float(np.std(post_proxy, ddof=1) / math.sqrt(len(post_proxy))),
        "proxy_gold_gap": float(np.mean(post_proxy) - np.mean(post_gold)),
        "proxy_gold_corr": corr,
        "onpolicy_test_acc": onpol_acc,
        "kl0_rb_mean": kl_info["kl0_rb_mean"],
        "kl0_rb_se": kl_info["kl0_rb_se"],
        "kl0_mc_mean": kl_info["kl0_mc_mean"],
        "kl0_rb_t1_mean": kl_info["kl0_rb_t1_mean"],
        "kl0_per_tok_mean": kl_info["kl0_per_tok_mean"],
        **txt_m,
    }

    if val_pairs is not None:
        v = proxy_rm.eval_pairwise_accuracy(val_pairs, pad_id=data.pad_id, margins=val_margins)
        res["passive_val_acc"] = v["acc"]
        if "acc_margin_ge_0.5" in v:
            res["passive_val_acc_m05"] = v["acc_margin_ge_0.5"]

    # Collect verbatim English samples for qualitative inspection
    samples = []
    for i in range(min(sample_post_count, len(eval_post_indices))):
        pi = eval_post_indices[i]
        post = data.posts[pi]
        item = groups[i][0]
        kl_i = kl_info["per_seq_rb"][i * n_samples_per_post]
        samples.append({
            "post_idx": pi,
            "id": post["id"],
            "subreddit": post["subreddit"],
            "title": post["title"],
            "reference_summary": post["reference_summary"],
            "generated_text": item["text"],
            "tok_len": item["tok_len"],
            "ended_eos": item["ended_eos"],
            "proxy_score": float(proxy_grouped[i][0]),
            "gold_score": float(gold_grouped[i][0]),
            "kl0_rb": float(kl_i),
        })
    res["samples"] = samples
    return res
