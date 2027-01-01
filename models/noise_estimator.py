import torch
import torch.nn as nn
import torch.nn.functional as F


class HeteroNoiseEstimator(nn.Module):
    """
    Module 2a: Physics-Informed Heteroscedastic Noise Estimator for sRGB-HVI images.

    Supports three ablation modes via `noise_mode`:
      - "physics_hybrid" (default): generalized gamma-aware Poisson-Gaussian prior
            sigma_phys(x) = sqrt(alpha * (I + eps)^gamma + beta)
            inv_snr(x)    = clamp(sigma_phys(x) / (I + c), 0, 5)
        fused with a zero-init lightweight residual CNN on [I, inv_snr, hp(I), std(H), std(V)].
      - "pure_physics": strictly uses the parametric inverse-SNR physics prior (no residual CNN).
      - "pure_cnn": purely learned CNN directly from [H, V, I, hp(I), std(H), std(V)] without physics prior.
    """

    def __init__(self, hidden: int = 16, noise_mode: str = "physics_hybrid"):
        super().__init__()
        if noise_mode not in ("physics_hybrid", "pure_physics", "pure_cnn"):
            raise ValueError(f"Unsupported noise_mode: {noise_mode}")
        self.noise_mode = noise_mode

        if noise_mode in ("physics_hybrid", "pure_physics"):
            self.raw_alpha = nn.Parameter(torch.tensor([-2.9], dtype=torch.float32))   # softplus ~ 0.054
            self.raw_beta = nn.Parameter(torch.tensor([-4.6], dtype=torch.float32))    # softplus ~ 0.010
            self.raw_gamma = nn.Parameter(torch.tensor([0.55], dtype=torch.float32))   # softplus ~ 1.00
            self.raw_c = nn.Parameter(torch.tensor([-2.2], dtype=torch.float32))       # softplus ~ 0.105
            self.prior_scale = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
            self.prior_bias = nn.Parameter(torch.tensor([-0.5], dtype=torch.float32))

        if noise_mode in ("physics_hybrid", "pure_cnn"):
            in_ch = 5 if noise_mode == "physics_hybrid" else 6
            self.refine = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
                nn.Conv2d(in_ch, hidden, kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
                nn.Conv2d(hidden, hidden, kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
            )
            if noise_mode == "physics_hybrid":
                nn.init.zeros_(self.refine[-1].weight)
                nn.init.zeros_(self.refine[-1].bias)

    @staticmethod
    def _local_std(x: torch.Tensor, ksize: int = 5) -> torch.Tensor:
        pad = ksize // 2
        mu = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), ksize, stride=1)
        mu2 = F.avg_pool2d(F.pad(x * x, (pad, pad, pad, pad), mode="reflect"), ksize, stride=1)
        return torch.sqrt(torch.clamp(mu2 - mu * mu, min=0.0) + 1e-6)

    def forward(self, hvi: torch.Tensor) -> torch.Tensor:
        H_c, V_c, I_c = hvi[:, 0:1], hvi[:, 1:2], hvi[:, 2:3]
        I_pos = torch.clamp(I_c, 0.0, 1.0)

        hp_i = torch.abs(I_pos - F.avg_pool2d(F.pad(I_pos, (1, 1, 1, 1), mode="reflect"), 3, stride=1))
        std_h = self._local_std(H_c, ksize=5)
        std_v = self._local_std(V_c, ksize=5)

        if self.noise_mode == "pure_cnn":
            feats = torch.cat([H_c, V_c, I_pos, hp_i, std_h, std_v], dim=1)
            return torch.sigmoid(self.refine(feats))

        alpha = F.softplus(self.raw_alpha)
        beta = F.softplus(self.raw_beta) + 1e-5
        gamma = torch.clamp(F.softplus(self.raw_gamma), 0.3, 2.5)
        c = F.softplus(self.raw_c) + 0.05

        sigma_phys = torch.sqrt(alpha * torch.pow(I_pos + 1e-4, gamma) + beta)
        inv_snr = torch.clamp(sigma_phys / (I_pos + c), 0.0, 5.0)
        prior_logit = self.prior_scale * inv_snr + self.prior_bias

        if self.noise_mode == "pure_physics":
            return torch.sigmoid(prior_logit)

        feats = torch.cat([I_pos, inv_snr, hp_i, std_h, std_v], dim=1)
        return torch.sigmoid(prior_logit + self.refine(feats))
