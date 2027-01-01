import torch
import torch.nn as nn

from .cid_losses import L1Loss, SSIMLoss, EdgeLoss, VGGPerceptualLoss


class InverseCollapseWeightedLoss(nn.Module):
    """
    Module 4 (ICW-Loss):
    Weights raw pre-PHVIT chrominance L1 errors by bounded inverse-collapse sensitivity
        w(x) = stopgrad( 1 / (C_{p(x)}(I_gt(x)) + tau) ), normalized by its batch mean,
    plus piecewise-smooth TV regularization on spatially-varying p(x).
    """

    def __init__(self, tau: float = 0.2, lambda_icw: float = 0.5, lambda_tv: float = 0.01):
        super().__init__()
        self.tau = float(tau)
        self.lambda_icw = float(lambda_icw)
        self.lambda_tv = float(lambda_tv)

    def forward(self, output_hvi_raw: torch.Tensor, gt_hvi: torch.Tensor, p_map: torch.Tensor, hvi_module) -> dict:
        i_gt = gt_hvi[:, 2:3]
        with torch.no_grad():
            c_k_gt = hvi_module.collapse_fn(i_gt.float(), p_map.detach().float())
            w = 1.0 / (c_k_gt + self.tau)
            w = (w / (w.mean() + 1e-6)).to(output_hvi_raw.dtype)

        hv_err = torch.abs(output_hvi_raw[:, 0:2] - gt_hvi[:, 0:2])
        loss_icw = (w * hv_err).mean()

        if p_map.numel() > 1 and p_map.shape[-2] > 1 and p_map.shape[-1] > 1:
            tv_h = torch.abs(p_map[:, :, 1:, :] - p_map[:, :, :-1, :]).mean()
            tv_w = torch.abs(p_map[:, :, :, 1:] - p_map[:, :, :, :-1]).mean()
            loss_tv = tv_h + tv_w
        else:
            loss_tv = output_hvi_raw.new_tensor(0.0)

        return {
            "icw": self.lambda_icw * loss_icw,
            "tv": self.lambda_tv * loss_tv,
        }


class NACIDTotalLoss(nn.Module):
    """Combined CIDNet dual-space loss (sRGB + HVI) + optional ICW-Loss."""

    def __init__(self, loss_cfg: dict):
        super().__init__()
        self.hvi_weight = float(loss_cfg.get("hvi_weight", 1.0))
        self.use_icw = bool(loss_cfg.get("use_icw", True))
        self.l1 = L1Loss(loss_weight=float(loss_cfg.get("l1_weight", 1.0)))
        self.ssim = SSIMLoss(loss_weight=float(loss_cfg.get("ssim_weight", 0.5)))
        self.edge = EdgeLoss(loss_weight=float(loss_cfg.get("edge_weight", 50.0)))
        self.percep = VGGPerceptualLoss(
            loss_weight=float(loss_cfg.get("percep_weight", 0.01)),
            enabled=bool(loss_cfg.get("use_vgg", True)),
        )
        if self.use_icw:
            self.icw = InverseCollapseWeightedLoss(
                tau=float(loss_cfg.get("icw_tau", 0.2)),
                lambda_icw=float(loss_cfg.get("icw_weight", 0.5)),
                lambda_tv=float(loss_cfg.get("tv_weight", 0.01)),
            )

    def _space_loss(self, pred: torch.Tensor, target: torch.Tensor, use_percep: bool = True) -> torch.Tensor:
        loss = self.l1(pred, target) + self.ssim(pred, target) + self.edge(pred, target)
        if use_percep:
            loss = loss + self.percep(pred, target)
        return loss

    def forward(self, aux: dict, gt_rgb: torch.Tensor, hvi_module) -> dict:
        pred_rgb = aux["rgb"]
        pred_hvi_raw = aux["hvi_raw"]
        p_map = aux["p_map"]

        # Detach p_map when projecting GT into HVI so p_map cannot cheat HVI loss by collapsing C_p -> 0
        p_det = p_map.detach()
        gt_hvi, _ = hvi_module.HVIT(gt_rgb, p_map=p_det)

        loss_rgb = self._space_loss(pred_rgb, gt_rgb, use_percep=True)
        # Supervise raw pre-PHVIT HVI predictions directly (unclipped linear gradients + faster)
        loss_hvi = self._space_loss(pred_hvi_raw, gt_hvi, use_percep=False)

        total = loss_rgb + self.hvi_weight * loss_hvi
        out = {"rgb": loss_rgb, "hvi": loss_hvi}

        if self.use_icw:
            icw_dict = self.icw(pred_hvi_raw, gt_hvi, p_map, hvi_module)
            total = total + icw_dict["icw"] + icw_dict["tv"]
            out["icw"] = icw_dict["icw"]
            out["tv"] = icw_dict["tv"]

        out["total"] = total
        return out
