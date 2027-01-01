import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm identical to CIDNet's transformer_utils.LayerNorm."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class NormDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, scale: float = 0.5, use_norm: bool = False):
        super().__init__()
        self.use_norm = use_norm
        if use_norm:
            self.norm = LayerNorm2d(out_ch)
        self.prelu = nn.PReLU()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prelu(self.down(x))
        return self.norm(x) if self.use_norm else x


class NormUpsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, scale: float = 2.0, use_norm: bool = False):
        super().__init__()
        self.use_norm = use_norm
        if use_norm:
            self.norm = LayerNorm2d(out_ch)
        self.prelu = nn.PReLU()
        self.up_scale = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale),
        )
        self.up = nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.up_scale(x)
        if x.shape[-2:] != y.shape[-2:]:
            x = F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)
        x = self.prelu(self.up(torch.cat([x, y], dim=1)))
        return self.norm(x) if self.use_norm else x


class CAB(nn.Module):
    """Restormer-style Channel Cross-Attention identical to CIDNet's CAB."""

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, stride=1, padding=1, groups=dim * 2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        head_c = c // self.num_heads
        q = self.q_dwconv(self.q(x)).reshape(b, self.num_heads, head_c, h * w)
        k, v = self.kv_dwconv(self.kv(y)).chunk(2, dim=1)
        k = k.reshape(b, self.num_heads, head_c, h * w)
        v = v.reshape(b, self.num_heads, head_c, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = F.softmax((q @ k.transpose(-2, -1)) * self.temperature, dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.project_out(out)


class IEL(nn.Module):
    """Intensity Enhancement Layer identical to CIDNet."""

    def __init__(self, dim: int, ffn_expansion_factor: float = 2.66, bias: bool = False):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2, bias=bias)
        self.dwconv1 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=bias)
        self.dwconv2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        x1 = self.tanh(self.dwconv1(x1)) + x1
        x2 = self.tanh(self.dwconv2(x2)) + x2
        return self.project_out(x1 * x2)


class NoiseModulatedCDL(nn.Module):
    """
    Module 2b (HNCD): Noise-Modulated Color Denoise Layer replacing IEL in HV_LCA.
    Modulates low-pass chrominance smoothing vs. detail preservation using sigma_l.
    Optional Plan-B flag `cdl_multiscale=True` combines 3x3 and 5x5 low-pass smoothing.
    """

    def __init__(
        self,
        dim: int,
        ffn_expansion_factor: float = 2.66,
        cdl_multiscale: bool = False,
        bias: bool = False,
    ):
        super().__init__()
        self.cdl_multiscale = cdl_multiscale
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2, bias=bias)
        self.dwconv1 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=bias)
        self.dwconv2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=bias)
        self.noise_gate = nn.Conv2d(1, hidden, kernel_size=1, bias=True)
        nn.init.zeros_(self.noise_gate.weight)
        nn.init.constant_(self.noise_gate.bias, -2.0)
        if cdl_multiscale:
            self.ms_alpha = nn.Parameter(torch.zeros(1, hidden, 1, 1))
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor, sigma_l: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        f_det = self.tanh(self.dwconv1(x1)) + x1
        f_lp3 = F.avg_pool2d(F.pad(x1, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        if self.cdl_multiscale:
            f_lp5 = F.avg_pool2d(F.pad(x1, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
            w_ms = torch.sigmoid(self.ms_alpha)
            f_lp = (1.0 - w_ms) * f_lp3 + w_ms * f_lp5
        else:
            f_lp = f_lp3
        if sigma_l.shape[-2:] != x1.shape[-2:]:
            sigma_l = F.interpolate(sigma_l, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        g_n = torch.sigmoid(self.noise_gate(sigma_l))
        x1_mod = g_n * f_lp + (1.0 - g_n) * f_det
        x2 = self.tanh(self.dwconv2(x2)) + x2
        return self.project_out(x1_mod * x2)


class SNR_HV_LCA(nn.Module):
    """HV-branch LCA with Module 2b (NM-CDL) and Module 3 (I->HV boosted SNR gate)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        use_hncd: bool = True,
        use_snr_gci: bool = True,
        cdl_multiscale: bool = False,
        bias: bool = False,
    ):
        super().__init__()
        self.use_hncd = use_hncd
        self.use_snr_gci = use_snr_gci
        self.norm = LayerNorm2d(dim)
        self.ffn = CAB(dim, num_heads, bias)
        self.gdfn = NoiseModulatedCDL(dim, cdl_multiscale=cdl_multiscale, bias=bias) if use_hncd else IEL(dim, bias=bias)
        if use_snr_gci:
            self.raw_eta = nn.Parameter(torch.full((1, dim, 1, 1), 0.55))  # softplus ~ 1.0
            self.raw_rho = nn.Parameter(torch.full((1, dim, 1, 1), -1.4))  # sigmoid ~ 0.2

    def forward(self, x: torch.Tensor, y: torch.Tensor, sigma_l: torch.Tensor = None):
        cross = self.ffn(self.norm(x), self.norm(y))
        if self.use_snr_gci and sigma_l is not None:
            if sigma_l.shape[-2:] != x.shape[-2:]:
                sigma_l = F.interpolate(sigma_l, size=x.shape[-2:], mode="bilinear", align_corners=False)
            m_snr = torch.exp(-F.softplus(self.raw_eta) * sigma_l)
            boost = 1.0 + torch.sigmoid(self.raw_rho) * (1.0 - m_snr)
            x = x + boost * cross
        else:
            x = x + cross
        if self.use_hncd and sigma_l is not None:
            return self.gdfn(self.norm(x), sigma_l)
        return self.gdfn(self.norm(x))


class SNR_I_LCA(nn.Module):
    """I-branch LCA with Module 3 (HV->I suppressed SNR gate blocking chroma noise leakage)."""

    def __init__(self, dim: int, num_heads: int, use_snr_gci: bool = True, bias: bool = False):
        super().__init__()
        self.use_snr_gci = use_snr_gci
        self.norm = LayerNorm2d(dim)
        self.ffn = CAB(dim, num_heads, bias)
        self.gdfn = IEL(dim, bias=bias)
        if use_snr_gci:
            self.raw_eta = nn.Parameter(torch.full((1, dim, 1, 1), 0.55))  # softplus ~ 1.0

    def forward(self, x: torch.Tensor, y: torch.Tensor, sigma_l: torch.Tensor = None):
        cross = self.ffn(self.norm(x), self.norm(y))
        m_snr = None
        if self.use_snr_gci and sigma_l is not None:
            if sigma_l.shape[-2:] != x.shape[-2:]:
                sigma_l = F.interpolate(sigma_l, size=x.shape[-2:], mode="bilinear", align_corners=False)
            m_snr = torch.exp(-F.softplus(self.raw_eta) * sigma_l)
            x = x + m_snr * cross
        else:
            x = x + cross
        return x + self.gdfn(self.norm(x)), m_snr
