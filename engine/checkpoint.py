import os
import random
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _capture_rng_state() -> Dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Optional[Dict[str, Any]]):
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_st = state["torch_cpu"]
        if not isinstance(cpu_st, torch.ByteTensor):
            cpu_st = cpu_st.cpu().to(torch.uint8)
        torch.set_rng_state(cpu_st)
    if torch.cuda.is_available() and "torch_cuda" in state:
        try:
            cuda_st = [s.cpu().to(torch.uint8) for s in state["torch_cuda"]]
            if len(cuda_st) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_st)
        except Exception:
            pass


def save_checkpoint_atomic(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    best_psnr: float,
    extra: Optional[Dict[str, Any]] = None,
):
    """
    Crash-safe atomic checkpoint writer for Google Drive / Colab.
    Writes to `<path>.tmp` first and atomically replaces `<path>` via os.replace.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")

    payload = {
        "epoch": int(epoch),
        "best_psnr": float(best_psnr),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_state": _capture_rng_state(),
        "extra": extra or {},
    }
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(dst))


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    scaler=None,
    map_location="cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Loads full training checkpoint and returns metadata (start_epoch, best_psnr, extra)."""
    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=map_location)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
    else:
        # Support loading bare state_dict weights
        model.load_state_dict(ckpt, strict=True)
        return {"start_epoch": 0, "best_psnr": 0.0, "extra": {}}

    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if restore_rng:
        _restore_rng_state(ckpt.get("rng_state"))

    return {
        "start_epoch": int(ckpt.get("epoch", 0)),
        "best_psnr": float(ckpt.get("best_psnr", 0.0)),
        "extra": ckpt.get("extra", {}),
    }
