"""
Publication-grade interpretability figure exporter for NA-CIDNet.
Generates a multi-panel figure showing:
  (a) Low-Light Input | (b) Spatial Collapse p(x) | (c) Noise Map sigma(x) |
  (d) SNR Gate M_snr(x) | (e) Enhanced Output | (f) Ground Truth / Error Heatmap (optional)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import yaml
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import build_model_from_cfg
from engine import load_checkpoint


def _to_np_rgb(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().float().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).numpy()


def _to_np_gray(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().float().squeeze().numpy()
    if arr.ndim == 0:
        arr = np.full((64, 64), float(arr), dtype=np.float32)
    return arr


def _save_fallback_pil(panels, save_path: Path):
    """Fallback horizontal strip saver using only PIL + NumPy (when matplotlib is unavailable)."""
    imgs = []
    target_h = panels[0][1].shape[0]
    for title, arr, is_rgb in panels:
        if is_rgb:
            u8 = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        else:
            mn, mx = float(arr.min()), float(arr.max())
            norm = (arr - mn) / (mx - mn + 1e-8)
            # Simple perceptually clear turbo-like RGB ramp
            r = np.clip(1.5 * norm, 0, 1)
            g = np.clip(1.5 * (1.0 - np.abs(norm - 0.5) * 2.0), 0, 1)
            b = np.clip(1.5 * (1.0 - norm), 0, 1)
            u8 = (np.stack([r, g, b], axis=-1) * 255.0).round().astype(np.uint8)
        im = Image.fromarray(u8)
        if im.height != target_h:
            im = im.resize((int(im.width * target_h / im.height), target_h), Image.BILINEAR)
        imgs.append(im)
    total_w = sum(im.width for im in imgs) + 4 * (len(imgs) - 1)
    canvas = Image.new("RGB", (total_w, target_h), (255, 255, 255))
    x_off = 0
    for im in imgs:
        canvas.paste(im, (x_off, 0))
        x_off += im.width + 4
    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(save_path))


@torch.no_grad()
def visualize_single(model, img_path: str, out_path: str, gt_path: str = None, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    with Image.open(img_path) as im:
        low_np = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    low_t = torch.from_numpy(low_np).permute(2, 0, 1).unsqueeze(0).to(device)

    aux = model(low_t, return_aux=True)
    out_np = _to_np_rgb(aux["rgb"])
    H, W = low_np.shape[:2]

    p_map = aux["p_map"]
    if p_map.numel() == 1:
        p_np = np.full((H, W), float(p_map.item()), dtype=np.float32)
    else:
        p_np = _to_np_gray(p_map)

    s_np = _to_np_gray(aux["sigma_map"]) if aux["sigma_map"] is not None else np.zeros((H, W), dtype=np.float32)
    g_np = _to_np_gray(aux["snr_gate"]) if aux["snr_gate"] is not None else np.ones((H, W), dtype=np.float32)

    panels = [
        ("(a) Low-Light Input", low_np, True),
        (f"(b) Collapse p(x)\n[{p_np.min():.2f}, {p_np.max():.2f}]", p_np, False),
        (f"(c) Noise Map sigma(x)\n[{s_np.min():.2f}, {s_np.max():.2f}]", s_np, False),
        (f"(d) SNR Gate M_snr(x)\n[{g_np.min():.2f}, {g_np.max():.2f}]", g_np, False),
        ("(e) NA-CIDNet Output", out_np, True),
    ]

    if gt_path:
        with Image.open(gt_path) as gim:
            gt_np = np.asarray(gim.convert("RGB"), dtype=np.float32) / 255.0
        err_np = np.abs(out_np - gt_np).mean(axis=-1)
        panels.append(("(f) Ground Truth", gt_np, True))
        panels.append(("(g) Abs Error Map", err_np, False))

    save_p = Path(out_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.3), dpi=300)
        if n == 1:
            axes = [axes]
        cmaps = [None, "viridis", "inferno", "plasma", None, None, "magma"]
        for idx, (ax, (title, arr, is_rgb)) in enumerate(zip(axes, panels)):
            if is_rgb:
                ax.imshow(arr)
            else:
                im_h = ax.imshow(arr, cmap=cmaps[idx % len(cmaps)])
                fig.colorbar(im_h, ax=ax, fraction=0.046, pad=0.02)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        plt.tight_layout(pad=0.4)
        fig.savefig(str(save_p), dpi=300, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        _save_fallback_pil(panels, save_p)

    return str(save_p)


def main():
    p = argparse.ArgumentParser(description="Visualize NA-CIDNet physical maps for paper figures.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--img", type=str, required=True)
    p.add_argument("--gt", type=str, default=None)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_cfg(cfg["model"]).to(device)
    load_checkpoint(args.ckpt, model=model, map_location=device, restore_rng=False)
    out = visualize_single(model, args.img, args.out, gt_path=args.gt, device=device)
    print(f"[Saved] {out}")


if __name__ == "__main__":
    main()
