import torch
import torch.nn as nn
import torch.nn.functional as F

from .sa_hvi import SpatiallyAdaptiveHVI
from .noise_estimator import HeteroNoiseEstimator
from .snr_lca import NormDownsample, NormUpsample, SNR_HV_LCA, SNR_I_LCA


class NA_CIDNet(nn.Module):
    """
    Noise-Aware Spatially-Adaptive HVI Network (NA-CIDNet).

    Important fairness flag:
      - `fix_cidnet_skip=False` (default): strictly preserves official CIDNet.py UNet skip wiring
        so that any performance gain over Baseline CIDNet is 100% attributable to our proposed modules.
      - `fix_cidnet_skip=True`: routes I_LCA2/HV_LCA2 -> block3 and I_LCA5 -> ID_block2 (paper Fig. 2).
    """

    def __init__(
        self,
        channels=(36, 36, 72, 144),
        heads=(1, 2, 4, 8),
        norm: bool = False,
        use_sa_hvi: bool = True,
        use_hncd: bool = True,
        use_snr_gci: bool = True,
        fix_cidnet_skip: bool = False,
        sa_hvi_hidden: int = 16,
        p_min: float = 0.15,
        p_max: float = 1.0,
        p_init: float = 0.2,
        noise_hidden: int = 16,
        noise_mode: str = "physics_hybrid",
        cdl_multiscale: bool = False,
    ):
        super().__init__()
        self.fix_cidnet_skip = fix_cidnet_skip
        self.use_sa_hvi = use_sa_hvi
        self.use_hncd = use_hncd
        self.use_snr_gci = use_snr_gci
        self.use_noise_est = (use_hncd or use_snr_gci) and (noise_mode != "none")

        ch1, ch2, ch3, ch4 = channels
        _, head2, head3, head4 = heads

        self.trans = SpatiallyAdaptiveHVI(
            use_spatial_k=use_sa_hvi,
            hidden=sa_hvi_hidden,
            p_min=p_min,
            p_max=p_max,
            p_init=p_init,
        )
        if self.use_noise_est:
            self.noise_est = HeteroNoiseEstimator(hidden=noise_hidden, noise_mode=noise_mode)

        # HV branch
        self.HVE_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(3, ch1, 3, 1, 0, bias=False))
        self.HVE_block1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.HVE_block2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.HVE_block3 = NormDownsample(ch3, ch4, use_norm=norm)
        self.HVD_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.HVD_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.HVD_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.HVD_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(ch1, 2, 3, 1, 0, bias=False))

        # I branch
        self.IE_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(1, ch1, 3, 1, 0, bias=False))
        self.IE_block1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.IE_block2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.IE_block3 = NormDownsample(ch3, ch4, use_norm=norm)
        self.ID_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.ID_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.ID_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.ID_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(ch1, 1, 3, 1, 0, bias=False))

        # Dual-branch LCA blocks
        self.HV_LCA1 = SNR_HV_LCA(ch2, head2, use_hncd=use_hncd, use_snr_gci=use_snr_gci, cdl_multiscale=cdl_multiscale)
        self.HV_LCA2 = SNR_HV_LCA(ch3, head3, use_hncd=use_hncd, use_snr_gci=use_snr_gci, cdl_multiscale=cdl_multiscale)
        self.HV_LCA3 = SNR_HV_LCA(ch4, head4, use_hncd=use_hncd, use_snr_gci=use_snr_gci, cdl_multiscale=cdl_multiscale)
        self.HV_LCA4 = SNR_HV_LCA(ch4, head4, use_hncd=use_hncd, use_snr_gci=use_snr_gci, cdl_multiscale=cdl_multiscale)
        self.HV_LCA5 = SNR_HV_LCA(ch3, head3, use_hncd=use_hncd, use_snr_gci=use_snr_gci, cdl_multiscale=cdl_multiscale)
        self.HV_LCA6 = SNR_HV_LCA(ch2, head2, use_hncd=use_hncd, use_snr_gci=use_snr_gci, cdl_multiscale=cdl_multiscale)

        self.I_LCA1 = SNR_I_LCA(ch2, head2, use_snr_gci=use_snr_gci)
        self.I_LCA2 = SNR_I_LCA(ch3, head3, use_snr_gci=use_snr_gci)
        self.I_LCA3 = SNR_I_LCA(ch4, head4, use_snr_gci=use_snr_gci)
        self.I_LCA4 = SNR_I_LCA(ch4, head4, use_snr_gci=use_snr_gci)
        self.I_LCA5 = SNR_I_LCA(ch3, head3, use_snr_gci=use_snr_gci)
        self.I_LCA6 = SNR_I_LCA(ch2, head2, use_snr_gci=use_snr_gci)

    def HVIT(self, x: torch.Tensor, p_map: torch.Tensor = None):
        return self.trans.HVIT(x, p_map=p_map)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        # Pad input to multiple of 8 so arbitrary test image sizes work cleanly
        _, _, H, W = x.shape
        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_in = x

        hvi, p_map = self.trans.HVIT(x_in)
        i_in = hvi[:, 2:3]

        if self.use_noise_est:
            s0 = self.noise_est(hvi)
            s1 = F.avg_pool2d(s0, 2, 2, ceil_mode=True)
            s2 = F.avg_pool2d(s1, 2, 2, ceil_mode=True)
            s3 = F.avg_pool2d(s2, 2, 2, ceil_mode=True)
        else:
            s0 = s1 = s2 = s3 = None

        i_enc0 = self.IE_block0(i_in)
        i_enc1 = self.IE_block1(i_enc0)
        hv_0 = self.HVE_block0(hvi)
        hv_1 = self.HVE_block1(hv_0)
        i_jump0, hv_jump0 = i_enc0, hv_0

        i_enc2, m_snr1 = self.I_LCA1(i_enc1, hv_1, s1)
        hv_2 = self.HV_LCA1(hv_1, i_enc1, s1)
        v_jump1, hv_jump1 = i_enc2, hv_2
        i_enc2 = self.IE_block2(i_enc2)
        hv_2 = self.HVE_block2(hv_2)

        i_enc3, _ = self.I_LCA2(i_enc2, hv_2, s2)
        hv_3 = self.HV_LCA2(hv_2, i_enc2, s2)
        v_jump2, hv_jump2 = i_enc3, hv_3
        if self.fix_cidnet_skip:
            i_enc3 = self.IE_block3(i_enc3)
            hv_3 = self.HVE_block3(hv_3)
        else:
            # Strict official CIDNet.py wiring
            i_enc3 = self.IE_block3(i_enc2)
            hv_3 = self.HVE_block3(hv_2)

        i_enc4, _ = self.I_LCA3(i_enc3, hv_3, s3)
        hv_4 = self.HV_LCA3(hv_3, i_enc3, s3)

        i_dec4, _ = self.I_LCA4(i_enc4, hv_4, s3)
        hv_4 = self.HV_LCA4(hv_4, i_enc4, s3)

        hv_3 = self.HVD_block3(hv_4, hv_jump2)
        i_dec3 = self.ID_block3(i_dec4, v_jump2)
        i_dec2, _ = self.I_LCA5(i_dec3, hv_3, s2)
        hv_2 = self.HV_LCA5(hv_3, i_dec3, s2)

        hv_2 = self.HVD_block2(hv_2, hv_jump1)
        if self.fix_cidnet_skip:
            i_dec2 = self.ID_block2(i_dec2, v_jump1)
        else:
            # Strict official CIDNet.py wiring
            i_dec2 = self.ID_block2(i_dec3, v_jump1)

        i_dec1, m_snr6 = self.I_LCA6(i_dec2, hv_2, s1)
        hv_1 = self.HV_LCA6(hv_2, i_dec2, s1)

        i_dec1 = self.ID_block1(i_dec1, i_jump0)
        i_dec0 = self.ID_block0(i_dec1)
        hv_1 = self.HVD_block1(hv_1, hv_jump0)
        hv_0 = self.HVD_block0(hv_1)

        output_hvi = torch.cat([hv_0, i_dec0], dim=1) + hvi
        output_rgb = self.trans.PHVIT(output_hvi, p_map)

        # Unpad back to original input size
        if pad_h > 0 or pad_w > 0:
            output_rgb = output_rgb[:, :, :H, :W]
            output_hvi = output_hvi[:, :, :H, :W]
            if p_map.shape[-2] > 1:
                p_map = p_map[:, :, :H, :W]
            if s0 is not None:
                s0 = s0[:, :, :H, :W]

        if return_aux:
            snr_gate = None
            if m_snr6 is not None:
                snr_gate = F.interpolate(m_snr6.mean(dim=1, keepdim=True), size=(H, W), mode="bilinear", align_corners=False)
            elif m_snr1 is not None:
                snr_gate = F.interpolate(m_snr1.mean(dim=1, keepdim=True), size=(H, W), mode="bilinear", align_corners=False)
            return {
                "rgb": output_rgb,
                "hvi_raw": output_hvi,
                "p_map": p_map,
                "sigma_map": s0,
                "snr_gate": snr_gate,
            }
        return output_rgb


def build_model_from_cfg(model_cfg: dict) -> NA_CIDNet:
    return NA_CIDNet(
        channels=tuple(model_cfg.get("channels", [36, 36, 72, 144])),
        heads=tuple(model_cfg.get("heads", [1, 2, 4, 8])),
        norm=bool(model_cfg.get("norm", False)),
        use_sa_hvi=bool(model_cfg.get("use_sa_hvi", True)),
        use_hncd=bool(model_cfg.get("use_hncd", True)),
        use_snr_gci=bool(model_cfg.get("use_snr_gci", True)),
        fix_cidnet_skip=bool(model_cfg.get("fix_cidnet_skip", False)),
        sa_hvi_hidden=int(model_cfg.get("sa_hvi_hidden", 16)),
        p_min=float(model_cfg.get("p_min", 0.15)),
        p_max=float(model_cfg.get("p_max", 1.0)),
        p_init=float(model_cfg.get("p_init", 0.2)),
        noise_hidden=int(model_cfg.get("noise_hidden", 16)),
        noise_mode=str(model_cfg.get("noise_mode", "physics_hybrid")),
        cdl_multiscale=bool(model_cfg.get("cdl_multiscale", False)),
    )
