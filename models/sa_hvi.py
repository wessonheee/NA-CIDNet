import math
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F

PI = math.pi


def _no_autocast(device_type: str):
    """Compatibility wrapper for PyTorch 1.10+ and PyTorch 2.x AMP disabling."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device_type, enabled=False)
    if device_type == "cuda":
        return torch.cuda.amp.autocast(enabled=False)
    return nullcontext()


def _ste_clamp(x: torch.Tensor, min_v: float, max_v: float, leak: float = 0.1) -> torch.Tensor:
    """
    Straight-through leaky clamp:
      - Forward: strictly identical to torch.clamp(x, min_v, max_v).
      - Backward: slope 1.0 inside [min_v, max_v] and `leak` outside,
        preventing permanent dead-clamp zero-gradient traps in dark regions.
    """
    clamped = torch.clamp(x, min_v, max_v)
    return clamped + leak * (x - x.detach()) - leak * (clamped - clamped.detach())


class SpatialCollapseNet(nn.Module):
    """
    Module 1 (SA-HVI): Predicts spatially-varying collapse exponent p(x) = 1/K(x)
    bounded in [p_min, p_max].
    - Input features: [I_max, local_mean_7x7(I_max), local_std_7x7(I_max)]
    - Operates at H/2 x W/2 to guarantee spatial smoothness & minimal FLOPs.
    - Last conv is zero-initialized so step 0 reproduces scalar p_init (~0.2) identically.
    """

    def __init__(self, hidden: int = 16, p_min: float = 0.15, p_max: float = 1.0, p_init: float = 0.2):
        super().__init__()
        if not (p_min < p_init < p_max):
            raise ValueError(f"Expected p_min < p_init < p_max, got {p_min}, {p_init}, {p_max}")
        self.p_min = float(p_min)
        self.p_max = float(p_max)

        init_ratio = (p_init - p_min) / (p_max - p_min)
        init_logit = math.log(init_ratio / (1.0 - init_ratio))
        self.raw_p_g = nn.Parameter(torch.tensor([init_logit], dtype=torch.float32))

        self.net = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, padding=1, groups=3, bias=False),
            nn.Conv2d(3, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
            nn.Conv2d(hidden, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def _local_stats(i_map: torch.Tensor, ksize: int = 7):
        pad = ksize // 2
        mu = F.avg_pool2d(F.pad(i_map, (pad, pad, pad, pad), mode="reflect"), ksize, stride=1)
        mu2 = F.avg_pool2d(F.pad(i_map * i_map, (pad, pad, pad, pad), mode="reflect"), ksize, stride=1)
        std = torch.sqrt(torch.clamp(mu2 - mu * mu, min=0.0) + 1e-6)
        return mu, std

    def forward(self, i_max: torch.Tensor) -> torch.Tensor:
        H, W = i_max.shape[-2:]
        mu, std = self._local_stats(i_max, ksize=7)
        feat = torch.cat([i_max, mu, std], dim=1)
        feat_half = F.avg_pool2d(feat, kernel_size=2, stride=2, ceil_mode=True)
        delta_p = self.net(feat_half)
        delta_p = F.interpolate(delta_p, size=(H, W), mode="bilinear", align_corners=False)
        return self.p_min + (self.p_max - self.p_min) * torch.sigmoid(self.raw_p_g + delta_p)


class SpatiallyAdaptiveHVI(nn.Module):
    """
    FP32-safe Spatially-Adaptive HVI Transform (HVIT) and Perceptual-Inverse (PHVIT).
    Fixes FP16 underflow NaNs at I_max = 0 and keeps p_map differentiable end-to-end.
    """

    def __init__(
        self,
        use_spatial_k: bool = True,
        hidden: int = 16,
        p_min: float = 0.15,
        p_max: float = 1.0,
        p_init: float = 0.2,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.use_spatial_k = use_spatial_k
        self.eps = float(eps)
        self.alpha_s = 1.0
        self.alpha_i = 1.0
        if use_spatial_k:
            self.collapse_net = SpatialCollapseNet(hidden=hidden, p_min=p_min, p_max=p_max, p_init=p_init)
        else:
            # Matches official CIDNet's scalar density_k (reciprocal of paper's k)
            self.density_k = nn.Parameter(torch.full([1], float(p_init), dtype=torch.float32))

    def predict_p(self, img_fp32: torch.Tensor) -> torch.Tensor:
        value = img_fp32.max(dim=1, keepdim=True)[0]
        if self.use_spatial_k:
            return self.collapse_net(value)
        return torch.clamp(self.density_k, 0.05, 2.0).view(1, 1, 1, 1)

    def collapse_fn(self, value: torch.Tensor, p_map: torch.Tensor) -> torch.Tensor:
        v = torch.clamp(value, 0.0, 1.0)
        return torch.pow(torch.sin(v * (0.5 * PI)) + self.eps, p_map)

    def HVIT(self, img: torch.Tensor, p_map: torch.Tensor = None):
        orig_dtype = img.dtype
        with _no_autocast(img.device.type):
            img_f = img.float().clamp(0.0, 1.0)
            eps = 1e-6
            value, max_idx = img_f.max(dim=1)
            img_min = img_f.min(dim=1)[0]
            delta = value - img_min

            r, g, b = img_f[:, 0], img_f[:, 1], img_f[:, 2]
            hue_r = ((g - b) / (delta + eps)) % 6.0
            hue_g = 2.0 + (b - r) / (delta + eps)
            hue_b = 4.0 + (r - g) / (delta + eps)
            hue = torch.where(max_idx == 0, hue_r, torch.where(max_idx == 1, hue_g, hue_b))
            hue = torch.where(delta < 1e-6, torch.zeros_like(hue), hue) / 6.0

            sat = torch.where(value > 1e-6, delta / (value + eps), torch.zeros_like(value))

            hue = hue.unsqueeze(1)
            sat = sat.unsqueeze(1)
            val = value.unsqueeze(1)

            if p_map is None:
                p_map_f = self.predict_p(img_f)
            else:
                p_map_f = p_map.float()

            c_k = self.collapse_fn(val, p_map_f)
            ch = torch.cos(2.0 * PI * hue)
            cv = torch.sin(2.0 * PI * hue)
            H_map = c_k * sat * ch
            V_map = c_k * sat * cv
            hvi = torch.cat([H_map, V_map, val], dim=1)
        return hvi.to(orig_dtype), p_map_f.to(orig_dtype)

    def PHVIT(self, hvi: torch.Tensor, p_map: torch.Tensor) -> torch.Tensor:
        orig_dtype = hvi.dtype
        with _no_autocast(hvi.device.type):
            hvi_f = hvi.float()
            p_f = p_map.float()
            H_c = _ste_clamp(hvi_f[:, 0:1], -1.0, 1.0, leak=0.1)
            V_c = _ste_clamp(hvi_f[:, 1:2], -1.0, 1.0, leak=0.1)
            I_c = _ste_clamp(hvi_f[:, 2:3], 0.0, 1.0, leak=0.1)

            c_k = self.collapse_fn(I_c, p_f)
            h_hat = _ste_clamp(H_c / (c_k + self.eps), -1.0, 1.0, leak=0.1)
            v_hat = _ste_clamp(V_c / (c_k + self.eps), -1.0, 1.0, leak=0.1)

            # Avoid (0, 0) singular atan2 gradient while preserving sign
            h_safe = torch.where(h_hat.abs() < 1e-6, torch.full_like(h_hat, 1e-6), h_hat)
            hue = (torch.atan2(v_hat, h_safe) / (2.0 * PI)) % 1.0
            sat = torch.clamp(torch.sqrt(h_hat * h_hat + v_hat * v_hat + 1e-6) * self.alpha_s, 0.0, 1.0)
            val = torch.clamp(I_c * self.alpha_i, 0.0, 1.0)

            h6 = hue * 6.0
            hi = torch.floor(h6).long() % 6
            f = h6 - torch.floor(h6)
            p = val * (1.0 - sat)
            q = val * (1.0 - f * sat)
            t = val * (1.0 - (1.0 - f) * sat)

            r = torch.where(hi == 0, val, torch.where(hi == 1, q, torch.where(hi == 2, p,
                torch.where(hi == 3, p, torch.where(hi == 4, t, val)))))
            g = torch.where(hi == 0, t, torch.where(hi == 1, val, torch.where(hi == 2, val,
                torch.where(hi == 3, q, torch.where(hi == 4, p, p)))))
            b = torch.where(hi == 0, p, torch.where(hi == 1, p, torch.where(hi == 2, t,
                torch.where(hi == 3, val, torch.where(hi == 4, val, q)))))
            rgb = torch.cat([r, g, b], dim=1)
        return rgb.to(orig_dtype)
