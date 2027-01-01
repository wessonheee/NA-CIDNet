import csv
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn

from .checkpoint import save_checkpoint_atomic, load_checkpoint
from .evaluator import evaluate_paired


def _make_amp_context(device: torch.device, amp_mode: str):
    if device.type != "cuda" or amp_mode == "off":
        return nullcontext(), None

    if amp_mode == "auto":
        # BF16 on Ampere/Ada/Hopper/Blackwell (L4, A100, G4); FP16 on Turing (T4) / older
        if torch.cuda.is_bf16_supported() if hasattr(torch.cuda, "is_bf16_supported") else False:
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
    elif amp_mode == "bf16":
        dtype = torch.bfloat16
    elif amp_mode == "fp16":
        dtype = torch.float16
    else:
        raise ValueError(f"Unknown amp_mode: {amp_mode}")

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=(dtype == torch.float16))
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        ctx_factory = lambda: torch.amp.autocast(device_type="cuda", dtype=dtype)
    else:
        ctx_factory = lambda: torch.cuda.amp.autocast(dtype=dtype)
    return ctx_factory, scaler


def _build_warmup_cosine_scheduler(optimizer, total_epochs: int, warmup_epochs: int, min_lr_ratio: float):
    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class Trainer:
    """Colab-hardened training engine with atomic checkpointing, AMP, and CSV logging."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        train_loader,
        val_loader,
        train_cfg: Dict[str, Any],
        out_dir: str,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.criterion = criterion.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = train_cfg
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        self.epochs = int(train_cfg.get("epochs", 300))
        self.warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
        self.lr = float(train_cfg.get("lr", 1e-4))
        self.min_lr = float(train_cfg.get("min_lr", 1e-7))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.val_every = int(train_cfg.get("val_every", 5))
        self.save_every = int(train_cfg.get("save_every", 5))
        self.amp_mode = str(train_cfg.get("amp", "auto"))

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            betas=(0.9, 0.999),
            weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        )
        self.scheduler = _build_warmup_cosine_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=self.warmup_epochs,
            min_lr_ratio=self.min_lr / max(self.lr, 1e-12),
        )

        amp_res, scaler = _make_amp_context(device, self.amp_mode)
        self._amp_ctx_factory = amp_res if callable(amp_res) else (lambda: nullcontext())
        self.scaler = scaler

        self.start_epoch = 0
        self.best_psnr = 0.0
        self.csv_path = self.out_dir / "metrics.csv"

    def resume_if_exists(self, ckpt_path: Optional[str] = None) -> bool:
        target = Path(ckpt_path) if ckpt_path else (self.out_dir / "last.pth")
        if not target.exists():
            return False
        meta = load_checkpoint(
            str(target),
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            map_location=self.device,
            restore_rng=True,
        )
        self.start_epoch = meta["start_epoch"]
        self.best_psnr = meta["best_psnr"]
        print(f"[Resume] Loaded {target} -> epoch={self.start_epoch}, best_psnr={self.best_psnr:.3f} dB")
        return True

    def _log_csv(self, row: Dict[str, Any]):
        file_exists = self.csv_path.exists()
        fieldnames = [
            "epoch", "lr", "loss_total", "loss_rgb", "loss_hvi", "loss_icw", "loss_tv",
            "val_psnr", "val_ssim", "val_psnr_gtmean", "val_ssim_gtmean", "epoch_sec",
        ]
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        accum = {"total": 0.0, "rgb": 0.0, "hvi": 0.0, "icw": 0.0, "tv": 0.0}
        n_steps = 0

        for batch in self.train_loader:
            low = batch["low"].to(self.device, non_blocking=True)
            high = batch["high"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with self._amp_ctx_factory():
                aux = self.model(low, return_aux=True)

            # Compute all losses (SSIM, Edge, VGG, ICW) in FP32 for BF16/FP16 numerical accuracy
            aux_fp32 = {
                k: (v.float() if isinstance(v, torch.Tensor) else v)
                for k, v in aux.items()
            }
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                no_amp = torch.amp.autocast(device_type=self.device.type, enabled=False)
            elif self.device.type == "cuda":
                no_amp = torch.cuda.amp.autocast(enabled=False)
            else:
                no_amp = nullcontext()
            with no_amp:
                loss_dict = self.criterion(aux_fp32, high.float(), self.model.trans)
                loss = loss_dict["total"]

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at epoch {epoch}: {loss.item()}")

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            for k in accum:
                if k in loss_dict:
                    accum[k] += float(loss_dict[k].detach().item())
            n_steps += 1

        self.scheduler.step()
        return {k: v / max(1, n_steps) for k, v in accum.items()}

    def fit(self) -> Dict[str, float]:
        last_val = {}
        for epoch in range(self.start_epoch + 1, self.epochs + 1):
            t0 = time.time()
            losses = self.train_one_epoch(epoch)
            dt = time.time() - t0
            lr_now = self.optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "lr": f"{lr_now:.3e}",
                "loss_total": f"{losses['total']:.5f}",
                "loss_rgb": f"{losses['rgb']:.5f}",
                "loss_hvi": f"{losses['hvi']:.5f}",
                "loss_icw": f"{losses['icw']:.5f}",
                "loss_tv": f"{losses['tv']:.5f}",
                "epoch_sec": f"{dt:.1f}",
            }

            do_val = (self.val_loader is not None) and (epoch % self.val_every == 0 or epoch == self.epochs)
            if do_val:
                last_val = evaluate_paired(self.model, self.val_loader, self.device, use_lpips=False)
                row["val_psnr"] = f"{last_val['psnr']:.4f}"
                row["val_ssim"] = f"{last_val['ssim']:.4f}"
                row["val_psnr_gtmean"] = f"{last_val['psnr_gtmean']:.4f}"
                row["val_ssim_gtmean"] = f"{last_val['ssim_gtmean']:.4f}"

                if last_val["psnr"] > self.best_psnr:
                    self.best_psnr = last_val["psnr"]
                    save_checkpoint_atomic(
                        str(self.out_dir / "best.pth"),
                        self.model, self.optimizer, self.scheduler, self.scaler,
                        epoch=epoch, best_psnr=self.best_psnr, extra=last_val,
                    )

            if epoch % self.save_every == 0 or epoch == self.epochs:
                save_checkpoint_atomic(
                    str(self.out_dir / "last.pth"),
                    self.model, self.optimizer, self.scheduler, self.scaler,
                    epoch=epoch, best_psnr=self.best_psnr, extra=last_val,
                )

            self._log_csv(row)
            val_str = (
                f" | Val PSNR={last_val['psnr']:.3f} (GTm={last_val['psnr_gtmean']:.3f}) SSIM={last_val['ssim']:.4f}"
                if do_val else ""
            )
            print(
                f"Epoch [{epoch:04d}/{self.epochs:04d}] lr={lr_now:.2e} "
                f"loss={losses['total']:.4f} (rgb={losses['rgb']:.4f}, hvi={losses['hvi']:.4f}, icw={losses['icw']:.4f})"
                f"{val_str} [{dt:.1f}s]",
                flush=True,
            )

        return {"best_psnr": self.best_psnr, **last_val}
