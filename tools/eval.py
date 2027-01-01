import argparse
import json
import sys
import time
from pathlib import Path

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import build_model_from_cfg, CAB
from data import PairedLLIEDataset, UnpairedLLIEDataset
from engine import load_checkpoint, evaluate_paired, evaluate_unpaired


def estimate_gmacs(model: nn.Module, x: torch.Tensor) -> float:
    macs = [0]
    hooks = []

    def conv_hook(mod, inp, out):
        _, c_in, _, _ = inp[0].shape
        b, c_out, h_out, w_out = out.shape
        kh, kw = mod.kernel_size
        macs[0] += b * h_out * w_out * c_out * (c_in // mod.groups) * kh * kw

    def cab_hook(mod, inp, out):
        b, c, h, w = inp[0].shape
        hc = c // mod.num_heads
        macs[0] += 2 * b * mod.num_heads * hc * hc * (h * w)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, CAB):
            hooks.append(m.register_forward_hook(cab_hook))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return macs[0] / 1e9


@torch.no_grad()
def benchmark_latency_ms(model: nn.Module, device: torch.device, size: int = 256, iters: int = 50) -> float:
    model.eval()
    x = torch.rand(1, 3, size, size, device=device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate NA-CIDNet on paired/unpaired datasets and benchmark efficiency.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--mode", choices=["paired", "unpaired"], default="paired")
    p.add_argument("--low_dir", type=str, required=True)
    p.add_argument("--high_dir", type=str, default=None)
    p.add_argument("--save_imgs", type=str, default=None, help="Optional dir to save enhanced PNG outputs.")
    p.add_argument("--lpips", action="store_true", help="Compute LPIPS on paired datasets.")
    p.add_argument("--alpha_s", type=float, default=1.0, help="PHVIT saturation factor (1.3 for LOLv1 official alignment).")
    p.add_argument("--bench_size", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_cfg(cfg["model"]).to(device)
    load_checkpoint(args.ckpt, model=model, map_location=device, restore_rng=False)
    model.trans.alpha_s = float(args.alpha_s)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    gmacs = estimate_gmacs(model, torch.rand(1, 3, args.bench_size, args.bench_size, device=device))
    latency = benchmark_latency_ms(model, device, size=args.bench_size)

    if args.mode == "paired":
        if not args.high_dir:
            raise ValueError("--high_dir is required in paired mode.")
        ds = PairedLLIEDataset(args.low_dir, args.high_dir, crop_size=None, is_train=False)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=1)
        metrics = evaluate_paired(model, loader, device, use_lpips=args.lpips, save_dir=args.save_imgs)
    else:
        ds = UnpairedLLIEDataset(args.low_dir)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=1)
        metrics = evaluate_unpaired(model, loader, device, save_dir=args.save_imgs)

    result = {
        "exp_name": cfg.get("exp_name", Path(args.config).stem),
        "mode": args.mode,
        "alpha_s": float(args.alpha_s),
        "low_dir": args.low_dir,
        "params_M": round(n_params / 1e6, 4),
        "gmacs_256": round(gmacs, 3),
        "latency_ms": round(latency, 2),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        **metrics,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
