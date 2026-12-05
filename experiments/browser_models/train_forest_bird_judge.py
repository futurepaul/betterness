#!/usr/bin/env python3
"""
Train S1EncoderRewardModel-exact real-3D forest bird judges on GPU (RTX 5070 Ti)
at multiple pretraining scales (N=100, 350, 1228 real bird photos) from the captured
real-3D forest camera dataset (/tmp/forest_*), initialized from S1's BirdMicroVAE
encoder (sim/public/weights/bird_vae_weights.json).
"""
import base64
import json
import math
import struct
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIM_DIR = Path(__file__).resolve().parent.parent
VAE_PATH = SIM_DIR / "public" / "weights" / "bird_vae_weights.json"


def unpack_f32(raw, length):
    if isinstance(raw, str):
        b = base64.b64decode(raw)
        arr = np.frombuffer(b, dtype="<f4").copy()
    else:
        arr = np.asarray(raw, dtype=np.float32)
    assert arr.size == length, f"Expected {length}, got {arr.size}"
    return arr


def pack_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.asarray(arr, dtype="<f4").tobytes()).decode("ascii")


def load_u8_imgs(path: str) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    n = raw.size // 3072
    # HWC [N, 32, 32, 3] -> NCHW [N, 3, 32, 32] in [0, 1]
    hwc = raw.reshape(n, 32, 32, 3).astype(np.float32) / 255.0
    return np.transpose(hwc, (0, 3, 1, 2))


class S1EncoderJudgeTorch(nn.Module):
    """Exact PyTorch mirror of JS S1EncoderRewardModel in sim/src/ml/rewardModel.js."""

    def __init__(self, vae_json):
        super().__init__()
        self.enc1 = nn.Conv2d(3, 12, 3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(12, 20, 3, stride=2, padding=1)
        self.enc3 = nn.Conv2d(20, 24, 3, stride=2, padding=1)
        self.mu = nn.Linear(384, 12)
        self.head = nn.Linear(60, 1)

        p = vae_json["params"]
        with torch.no_grad():
            # JS OHWI [out, 3, 3, in] -> PyTorch OIHW [out, in, 3, 3]
            for name, layer, cin, cout in [
                ("enc1", self.enc1, 3, 12),
                ("enc2", self.enc2, 12, 20),
                ("enc3", self.enc3, 20, 24),
            ]:
                w = unpack_f32(p[name + "W"], cout * 9 * cin).reshape(cout, 3, 3, cin)
                b = unpack_f32(p[name + "B"], cout)
                layer.weight.copy_(torch.from_numpy(np.transpose(w, (0, 3, 1, 2))))
                layer.bias.copy_(torch.from_numpy(b))

            mu_w = unpack_f32(p["muW"], 12 * 384).reshape(12, 384)
            mu_b = unpack_f32(p["muB"], 12)
            self.mu.weight.copy_(torch.from_numpy(mu_w))
            self.mu.bias.copy_(torch.from_numpy(mu_b))
            nn.init.xavier_uniform_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        a = F.relu(self.enc1(x))
        b = F.relu(self.enc2(a))
        c = F.relu(self.enc3(b))  # [N, 24, 4, 4]
        c_hwc = c.permute(0, 2, 3, 1).reshape(x.shape[0], 384)
        mu = self.mu(c_hwc)
        avg_p = c.mean(dim=(2, 3))
        max_p = c.amax(dim=(2, 3))
        feat = torch.cat([mu, avg_p, max_p], dim=1)  # [N, 60]
        return self.head(feat).squeeze(1)

    def export_js_dict(self, cal_center: float, cal_temp: float, meta: dict) -> dict:
        params = {}
        for name, layer in [("enc1", self.enc1), ("enc2", self.enc2), ("enc3", self.enc3)]:
            w_ohwi = layer.weight.detach().cpu().numpy().transpose(0, 2, 3, 1).reshape(-1)
            b = layer.bias.detach().cpu().numpy().reshape(-1)
            params[name + "W"] = pack_f32(w_ohwi)
            params[name + "B"] = pack_f32(b)
        params["muW"] = pack_f32(self.mu.weight.detach().cpu().numpy().reshape(-1))
        params["muB"] = pack_f32(self.mu.bias.detach().cpu().numpy().reshape(-1))
        params["headW"] = pack_f32(self.head.weight.detach().cpu().numpy().reshape(-1))
        params["headB"] = pack_f32(self.head.bias.detach().cpu().numpy().reshape(-1))
        return {
            "format": "s1_encoder_reward_model_v1",
            "calibrationCenter": float(cal_center),
            "calibrationTemperature": float(cal_temp),
            "meta": meta,
            "params": params,
        }


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos = pos.sum()
    n_neg = (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def train_variant(name, vae_json, tr_pos, tr_neg, va_pos, va_neg, max_pos, max_neg, epochs, lr, wd, device):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    pi = rng.permutation(len(tr_pos))[:max_pos]
    ni = rng.permutation(len(tr_neg))[:max_neg]
    xp = tr_pos[pi]
    xn = tr_neg[ni]

    X_tr = torch.from_numpy(np.concatenate([xp, xn], axis=0)).to(device)
    y_tr = torch.from_numpy(np.concatenate([np.ones(len(xp)), np.zeros(len(xn))]).astype(np.float32)).to(device)
    X_va = torch.from_numpy(np.concatenate([va_pos, va_neg], axis=0)).to(device)
    y_va = np.concatenate([np.ones(len(va_pos)), np.zeros(len(va_neg))]).astype(np.float32)

    model = S1EncoderJudgeTorch(vae_json).to(device)
    # Give backbone slightly lower lr than head to preserve S1 bird features cleanly
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("head")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("head")]
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.35, "weight_decay": wd},
            {"params": head_params, "lr": lr, "weight_decay": wd},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    pos_weight = torch.tensor([len(xn) / max(1, len(xp))], device=device)
    bs = 64
    best_auc = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), device=device)
        for i in range(0, len(X_tr), bs):
            idx = perm[i : i + bs]
            xb = X_tr[idx]
            yb = y_tr[idx]
            # Mild horizontal flip augmentation (birds fly left & right equally!)
            if torch.rand(1).item() > 0.5:
                xb = torch.flip(xb, dims=[3])
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                va_logits = model(X_va).cpu().numpy()
            auc = compute_auc(va_logits, y_va)
            if auc >= best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_logits = model(X_va).cpu().numpy()
        pos_va = va_logits[: len(va_pos)]
        neg_va = va_logits[len(va_pos) :]

    # Calibrate so real birds average score100 ~= 75 with healthy gradient headroom up to 99!
    cal_center = float(np.median(pos_va))
    iqr = float(np.percentile(pos_va, 75) - np.percentile(pos_va, 25))
    cal_temp = max(1.0, min(3.5, iqr * 1.4))

    def to_score100(logits):
        cal = (logits - cal_center) / cal_temp + 1.0 / math.sqrt(3.0)
        return 50.0 * (1.0 + cal / np.hypot(1.0, cal))

    pos_s100 = to_score100(pos_va)
    neg_s100 = to_score100(neg_va)
    preds = (va_logits > 0.0).astype(np.float32)
    acc = float((preds == y_va).mean())
    tpr = float((pos_va > 0.0).mean())
    fpr = float((neg_va > 0.0).mean())

    meta = {
        "variant": name,
        "trainPos": int(len(xp)),
        "trainNeg": int(len(xn)),
        "valAcc": round(acc, 4),
        "valAuc": round(best_auc, 4),
        "valTPR": round(tpr, 4),
        "valFPR": round(fpr, 4),
        "meanPosLogit": round(float(pos_va.mean()), 3),
        "meanNegLogit": round(float(neg_va.mean()), 3),
        "meanPosScore100": round(float(pos_s100.mean()), 1),
        "meanNegScore100": round(float(neg_s100.mean()), 1),
    }
    print(f"[{name}] {json.dumps(meta)}")
    out_path = Path(f"/tmp/forest_bird_judge_{name}.json")
    out_path.write_text(json.dumps(model.export_js_dict(cal_center, cal_temp, meta)))
    return out_path, meta


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    vae_json = json.loads(VAE_PATH.read_text())

    tr_pos = load_u8_imgs("/tmp/forest_train_pos.u8")
    tr_neg = load_u8_imgs("/tmp/forest_train_neg.u8")
    va_pos = load_u8_imgs("/tmp/forest_val_pos.u8")
    va_neg = load_u8_imgs("/tmp/forest_val_neg.u8")
    print(f"Loaded dataset: train={len(tr_pos)}+/{len(tr_neg)}-, val={len(va_pos)}+/{len(va_neg)}-")

    variants = [
        ("n80",   80,   140, 35, 3e-3, 1e-3),
        ("n200",  200,  350, 38, 3e-3, 1e-3),
        ("n300",  300,  500, 40, 3e-3, 1e-3),
        ("n450",  450,  900, 42, 2.8e-3, 1e-3),
        ("n1200", len(tr_pos), len(tr_neg), 45, 2.5e-3, 1e-3),
    ]
    for name, mp, mn, ep, lr, wd in variants:
        train_variant(name, vae_json, tr_pos, tr_neg, va_pos, va_neg, mp, mn, ep, lr, wd, device)


if __name__ == "__main__":
    main()
