import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class L1Loss(nn.Module):
    def __init__(self, loss_weight: float = 1.0):
        super().__init__()
        self.loss_weight = float(loss_weight)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_weight * F.l1_loss(pred, target)


class EdgeLoss(nn.Module):
    """Device-safe Laplacian edge loss matching official CIDNet (no hardcoded .cuda())."""

    def __init__(self, loss_weight: float = 50.0):
        super().__init__()
        k = torch.tensor([[0.05, 0.25, 0.4, 0.25, 0.05]], dtype=torch.float32)
        kernel = torch.matmul(k.t(), k).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1, 1)
        self.register_buffer("kernel", kernel)
        self.loss_weight = float(loss_weight)

    def _conv_gauss(self, img: torch.Tensor) -> torch.Tensor:
        c = img.shape[1]
        k = self.kernel.to(dtype=img.dtype)
        if c != k.shape[0]:
            k = k[:1].repeat(c, 1, 1, 1)
        img = F.pad(img, (2, 2, 2, 2), mode="replicate")
        return F.conv2d(img, k, groups=c)

    def _laplacian(self, x: torch.Tensor) -> torch.Tensor:
        filtered = self._conv_gauss(x)
        down = filtered[:, :, ::2, ::2]
        up = torch.zeros_like(filtered)
        up[:, :, ::2, ::2] = down * 4.0
        return x - self._conv_gauss(up)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_weight * F.mse_loss(self._laplacian(pred), self._laplacian(target))


def _gaussian_window(window_size: int, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w2d = g.unsqueeze(1) @ g.unsqueeze(0)
    return w2d.unsqueeze(0).unsqueeze(0)


class SSIMLoss(nn.Module):
    """Device-safe 1 - SSIM loss matching official CIDNet D_loss."""

    def __init__(self, window_size: int = 11, loss_weight: float = 0.5):
        super().__init__()
        self.window_size = window_size
        self.loss_weight = float(loss_weight)
        self.register_buffer("base_window", _gaussian_window(window_size))

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        c = img1.shape[1]
        window = self.base_window.to(dtype=img1.dtype).repeat(c, 1, 1, 1)
        pad = self.window_size // 2
        mu1 = F.conv2d(img1, window, padding=pad, groups=c)
        mu2 = F.conv2d(img2, window, padding=pad, groups=c)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=c) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=c) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=c) - mu1_mu2

        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
        )
        return self.loss_weight * (1.0 - ssim_map.mean())


class VGGPerceptualLoss(nn.Module):
    """
    Lightweight VGG19 perceptual loss compatible with both torchvision 0.11 and 0.15+.
    Set `enabled=False` for offline/fast unit tests to avoid downloading VGG weights.
    """

    def __init__(self, loss_weight: float = 0.01, enabled: bool = True):
        super().__init__()
        self.loss_weight = float(loss_weight)
        self.enabled = bool(enabled) and (self.loss_weight > 0)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if self.enabled:
            import torchvision.models as tv_models
            if hasattr(tv_models, "VGG19_Weights"):
                vgg = tv_models.vgg19(weights=tv_models.VGG19_Weights.DEFAULT).features
            else:
                vgg = tv_models.vgg19(pretrained=True).features
            # Extract up to conv3_4 (idx 18) and conv4_4 (idx 27)
            self.slice1 = nn.Sequential(*list(vgg.children())[:18]).eval()
            self.slice2 = nn.Sequential(*list(vgg.children())[18:27]).eval()
            for p in self.parameters():
                p.requires_grad = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return pred.new_tensor(0.0)
        mean = self.mean.to(dtype=pred.dtype)
        std = self.std.to(dtype=pred.dtype)
        x = (pred - mean) / std
        y = (target.detach() - mean) / std
        x1, y1 = self.slice1(x), self.slice1(y)
        x2, y2 = self.slice2(x1), self.slice2(y1)
        return self.loss_weight * (F.l1_loss(x1, y1) + F.l1_loss(x2, y2))
