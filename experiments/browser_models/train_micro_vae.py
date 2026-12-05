"""Train the browser's 32×32 VAE and export its deployment weights."""

import argparse
import base64
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

SIM_ROOT = Path(__file__).resolve().parents[1]
LATENT_DIM = 12
BETA = 1e-4


class BirdMicroVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Conv2d(3, 12, 3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(12, 20, 3, stride=2, padding=1)
        self.enc3 = nn.Conv2d(20, 24, 3, stride=2, padding=1)
        self.mu = nn.Linear(384, LATENT_DIM)
        self.logvar = nn.Linear(384, LATENT_DIM)
        self.decLinear = nn.Linear(LATENT_DIM, 384)
        self.dec1 = nn.Conv2d(24, 16, 3, padding=1)
        self.dec2 = nn.Conv2d(16, 12, 3, padding=1)
        self.dec3 = nn.Conv2d(12, 3, 3, padding=1)

    def encode(self, image):
        hidden = F.relu(self.enc1(image))
        hidden = F.relu(self.enc2(hidden))
        hidden = F.relu(self.enc3(hidden))
        # The browser flattens the convolution output in HWC order.
        hidden = hidden.permute(0, 2, 3, 1).reshape(len(hidden), 384)
        return self.mu(hidden), self.logvar(hidden)

    def decode(self, z):
        hidden = F.relu(self.decLinear(z)).reshape(-1, 4, 4, 24).permute(0, 3, 1, 2)
        hidden = F.relu(self.dec1(F.interpolate(hidden, scale_factor=2, mode="nearest")))
        hidden = F.relu(self.dec2(F.interpolate(hidden, scale_factor=2, mode="nearest")))
        return torch.sigmoid(self.dec3(F.interpolate(hidden, scale_factor=2, mode="nearest")))

    def forward(self, image):
        mu, logvar = self.encode(image)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z), mu, logvar


def read_dataset(path):
    with path.open() as file:
        data = json.load(file)
    if isinstance(data, dict):
        for key in ("images", "dataset", "birds", "samples"):
            if key in data:
                data = data[key]
                break
        else:
            raise ValueError("Expected an images, dataset, birds, or samples array")
    images = np.asarray(data, dtype=np.float32)
    if images.ndim == 2 and images.shape[1:] == (3072,):
        images = images.reshape(-1, 32, 32, 3)
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3) or not len(images):
        raise ValueError("Expected a nonempty dataset of 32×32 HWC RGB images")
    if not np.isfinite(images).all() or (images < 0).any() or (images > 1).any():
        raise ValueError("Expected RGB values in [0, 1]")
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()


def export_weights(model, path):
    # This shape map mirrors birdModel.js, including the OHWI kernel order.
    shapes = {
        "enc1": (12, 3, 3, 3),
        "enc2": (20, 3, 3, 12),
        "enc3": (24, 3, 3, 20),
        "mu": (12, 384),
        "logvar": (12, 384),
        "decLinear": (384, 12),
        "dec1": (16, 3, 3, 24),
        "dec2": (12, 3, 3, 16),
        "dec3": (3, 3, 3, 12),
    }
    params = {}
    for name, weight_shape in shapes.items():
        layer = getattr(model, name)
        weight = layer.weight.detach().cpu()
        if weight.ndim == 4:
            weight = weight.permute(0, 2, 3, 1)
        for suffix, tensor, shape in (
            ("W", weight, weight_shape),
            ("B", layer.bias.detach().cpu(), (weight_shape[0],)),
        ):
            if tensor.shape != shape:
                raise ValueError(f"{name}{suffix} has shape {tensor.shape}, expected {shape}")
            values = tensor.numpy().astype("<f4", copy=False)
            if not np.isfinite(values).all():
                raise ValueError(f"{name}{suffix} contains nonfinite weights")
            params[name + suffix] = base64.b64encode(values.tobytes(order="C")).decode("ascii")

    payload = json.dumps({
        "version": 1,
        "latentDim": LATENT_DIM,
        "layout": "HWC/OHWI",
        "encoding": "float32-le/base64",
        "params": params,
    }, separators=(",", ":"))
    if len(payload) >= 200_000:
        raise ValueError("Weight payload must be smaller than 200 KB")
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Exported {len(payload):,} bytes to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=SIM_ROOT / "training/bird_dataset.json")
    parser.add_argument("--output", type=Path, default=SIM_ROOT / "public/weights/bird_vae_weights.json")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.lr < float("inf"):
        parser.error("epochs, batch-size, and lr must be positive")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = read_dataset(args.dataset)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    batches = DataLoader(TensorDataset(images), batch_size=args.batch_size, shuffle=True,
                         pin_memory=device.type == "cuda")
    model = BirdMicroVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"Training on {len(images):,} images using {device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        totals = torch.zeros(2, device=device)
        for (batch,) in batches:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, mu, logvar = model(batch)
            mse = F.mse_loss(reconstruction, batch)
            kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
            (mse + BETA * kl).backward()
            optimizer.step()
            totals += torch.stack((mse.detach(), kl.detach())) * len(batch)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            mean_mse, mean_kl = (totals / len(images)).tolist()
            print(f"Epoch {epoch:3d}/{args.epochs}  MSE {mean_mse:.6f}  KL {mean_kl:.6f}", flush=True)

    export_weights(model, args.output)


if __name__ == "__main__":
    main()
