import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Computes PSNR in dB for tensors in [0, 1] of shape (1, 3, H, W) or (3, H, W)."""
    p = pred.detach().float().clamp(0.0, 1.0)
    t = target.detach().float().clamp(0.0, 1.0)
    mse = F.mse_loss(p, t).item()
    if mse < 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def _gauss_kernel_2d(win_size: int = 11, sigma: float = 1.5, device="cpu") -> torch.Tensor:
    coords = torch.arange(win_size, dtype=torch.float32, device=device) - win_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    return (g.unsqueeze(1) @ g.unsqueeze(0)).unsqueeze(0).unsqueeze(0)


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, win_size: int = 11) -> float:
    """Computes multi-channel SSIM for tensors in [0, 1] of shape (1, 3, H, W)."""
    p = pred.detach().float().clamp(0.0, 1.0)
    t = target.detach().float().clamp(0.0, 1.0)
    if p.dim() == 3:
        p = p.unsqueeze(0)
        t = t.unsqueeze(0)
    c = p.shape[1]
    win = _gauss_kernel_2d(win_size, 1.5, device=p.device).repeat(c, 1, 1, 1)
    pad = win_size // 2
    mu1 = F.conv2d(p, win, padding=pad, groups=c)
    mu2 = F.conv2d(t, win, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1_sq = F.conv2d(p * p, win, padding=pad, groups=c) - mu1_sq
    s2_sq = F.conv2d(t * t, win, padding=pad, groups=c) - mu2_sq
    s12 = F.conv2d(p * t, win, padding=pad, groups=c) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2) + 1e-8
    )
    return float(ssim_map.mean().item())


def apply_gt_mean(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Matches HVI-CIDNet / CIDNet+ GT-Mean evaluation calibration."""
    p = pred.detach().float().clamp(0.0, 1.0)
    g = gt.detach().float().clamp(0.0, 1.0)
    # Grayscale luminance mean matching
    w = torch.tensor([0.299, 0.587, 0.114], device=p.device, dtype=p.dtype).view(1, 3, 1, 1)
    mean_p = (p * w).sum(dim=1, keepdim=True).mean()
    mean_g = (g * w).sum(dim=1, keepdim=True).mean()
    scale = mean_g / (mean_p + 1e-8)
    return torch.clamp(p * scale, 0.0, 1.0)


def _save_tensor_png(tensor: torch.Tensor, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    arr = (tensor.detach().cpu().float().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(str(save_path))


@torch.no_grad()
def tiled_forward(
    model: torch.nn.Module,
    x: torch.Tensor,
    tile_size: int = 1024,
    overlap: int = 64,
) -> torch.Tensor:
    """
    OOM-safe inference for arbitrary resolutions (e.g., ExDark / SICE / SID 4K DSLR images).
    Images with H*W <= tile_size*tile_size run in a single full-frame pass (bit-exact).
    Larger images use feathered overlapping tiles so peak VRAM stays < 1.5 GB on T4.
    """
    b, c, h, w = x.shape
    if h * w <= tile_size * tile_size:
        return model(x).clamp(0.0, 1.0)

    stride = max(tile_size - overlap, 64)
    out_sum = torch.zeros((b, 3, h, w), dtype=torch.float32, device="cpu")
    w_sum = torch.zeros((1, 1, h, w), dtype=torch.float32, device="cpu")

    def _starts(length: int):
        if length <= tile_size:
            return [0]
        pts = list(range(0, length - tile_size, stride))
        if not pts or pts[-1] != length - tile_size:
            pts.append(length - tile_size)
        return pts

    ys = _starts(h)
    xs = _starts(w)

    for y0 in ys:
        y1 = min(y0 + tile_size, h)
        th = y1 - y0
        wy = torch.ones(th, dtype=torch.float32)
        if y0 > 0 and overlap > 0:
            ramp = min(overlap, th // 2)
            wy[:ramp] = torch.linspace(0.0, 1.0, ramp + 2)[1:-1]
        if y1 < h and overlap > 0:
            ramp = min(overlap, th // 2)
            wy[-ramp:] = torch.linspace(1.0, 0.0, ramp + 2)[1:-1]

        for x0 in xs:
            x1 = min(x0 + tile_size, w)
            tw = x1 - x0
            wx = torch.ones(tw, dtype=torch.float32)
            if x0 > 0 and overlap > 0:
                ramp = min(overlap, tw // 2)
                wx[:ramp] = torch.linspace(0.0, 1.0, ramp + 2)[1:-1]
            if x1 < w and overlap > 0:
                ramp = min(overlap, tw // 2)
                wx[-ramp:] = torch.linspace(1.0, 0.0, ramp + 2)[1:-1]

            w2d = (wy.unsqueeze(1) * wx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
            tile = x[:, :, y0:y1, x0:x1]
            pred_tile = model(tile).clamp(0.0, 1.0).detach().float().cpu()
            out_sum[:, :, y0:y1, x0:x1] += pred_tile * w2d
            w_sum[:, :, y0:y1, x0:x1] += w2d

    return (out_sum / w_sum.clamp_min(1e-6)).clamp(0.0, 1.0).to(x.device)


def _try_build_lpips(device):
    try:
        import pyiqa
        return pyiqa.create_metric("lpips", device=device), "pyiqa"
    except Exception:
        pass
    try:
        import lpips
        return lpips.LPIPS(net="alex").to(device).eval(), "lpips"
    except Exception:
        return None, None


@torch.no_grad()
def evaluate_paired(
    model: torch.nn.Module,
    val_loader,
    device: torch.device,
    use_lpips: bool = False,
    save_dir: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluates a paired test set and reports BOTH Standard and GT-Mean metrics
    (ensuring apples-to-apples comparison with both CIDNet/CIDNet+ and ICLR).
    """
    model.eval()
    lpips_fn, lpips_backend = _try_build_lpips(device) if use_lpips else (None, None)

    psnr_std, ssim_std, lpips_std = [], [], []
    psnr_gtm, ssim_gtm = [], []

    for batch in val_loader:
        low = batch["low"].to(device, non_blocking=True)
        high = batch["high"].to(device, non_blocking=True)
        name = batch["name"][0]

        pred = tiled_forward(model, low)
        psnr_std.append(compute_psnr(pred, high))
        ssim_std.append(compute_ssim(pred, high))

        pred_gtm = apply_gt_mean(pred, high)
        psnr_gtm.append(compute_psnr(pred_gtm, high))
        ssim_gtm.append(compute_ssim(pred_gtm, high))

        if lpips_fn is not None:
            if lpips_backend == "pyiqa":
                val = float(lpips_fn(pred, high).mean().item())
            else:
                val = float(lpips_fn(pred * 2.0 - 1.0, high * 2.0 - 1.0).mean().item())
            lpips_std.append(val)

        if save_dir is not None:
            _save_tensor_png(pred, Path(save_dir) / name)

    res = {
        "psnr": float(np.mean(psnr_std)),
        "ssim": float(np.mean(ssim_std)),
        "psnr_gtmean": float(np.mean(psnr_gtm)),
        "ssim_gtmean": float(np.mean(ssim_gtm)),
        "num_images": len(psnr_std),
    }
    if lpips_std:
        res["lpips"] = float(np.mean(lpips_std))
    return res


@torch.no_grad()
def evaluate_unpaired(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    metrics=("niqe", "musiq", "clipiqa"),
    save_dir: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluates an unpaired dataset (LIME/DICM/MEF/NPE/VV) using pyiqa no-reference metrics."""
    model.eval()
    metric_fns = {}
    try:
        import pyiqa
        for m in metrics:
            try:
                metric_fns[m] = pyiqa.create_metric(m, device=device)
            except Exception:
                pass
    except Exception:
        pass

    scores = {m: [] for m in metric_fns}
    n_imgs = 0
    for batch in loader:
        low = batch["low"].to(device, non_blocking=True)
        name = batch["name"][0]
        pred = tiled_forward(model, low)
        n_imgs += 1

        if save_dir is not None:
            _save_tensor_png(pred, Path(save_dir) / name)

        for m, fn in metric_fns.items():
            scores[m].append(float(fn(pred).mean().item()))

    out = {"num_images": n_imgs}
    for m, vals in scores.items():
        if vals:
            out[m] = float(np.mean(vals))
    return out
