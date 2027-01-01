import argparse
import json
import sys
from pathlib import Path

import yaml
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import build_model_from_cfg
from losses import NACIDTotalLoss
from data import build_dataloaders
from engine import Trainer, seed_everything


def parse_args():
    p = argparse.ArgumentParser(description="Train NA-CIDNet with automatic Drive checkpoint resume.")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory (e.g. Drive runs/<exp_name>).")
    p.add_argument("--seed", type=int, default=None, help="Override random seed.")
    p.add_argument("--epochs", type=int, default=None, help="Override total training epochs.")
    p.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    p.add_argument("--crop_size", type=int, default=None, help="Override crop size.")
    p.add_argument("--train_low", type=str, default=None, help="Override train_low dir.")
    p.add_argument("--train_high", type=str, default=None, help="Override train_high dir.")
    p.add_argument("--val_low", type=str, default=None, help="Override val_low dir.")
    p.add_argument("--val_high", type=str, default=None, help="Override val_high dir.")
    p.add_argument("--no_resume", action="store_true", help="Start fresh instead of resuming last.pth.")
    p.add_argument("--no_vgg", action="store_true", help="Disable VGG perceptual loss.")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.crop_size is not None:
        cfg["data"]["crop_size"] = args.crop_size
    for key in ("train_low", "train_high", "val_low", "val_high"):
        val = getattr(args, key)
        if val is not None:
            cfg["data"][key] = val
    if args.no_vgg:
        cfg["loss"]["use_vgg"] = False

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_cfg(cfg["model"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] {cfg.get('exp_name', 'NA-CIDNet')} | Params={n_params:,d} ({n_params/1e6:.4f}M) | Device={device}")

    criterion = NACIDTotalLoss(cfg["loss"])
    train_loader, val_loader = build_dataloaders(cfg["data"], seed=seed)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        train_cfg=cfg["train"],
        out_dir=str(out_dir),
        device=device,
    )
    if not args.no_resume:
        trainer.resume_if_exists()

    summary = trainer.fit()
    summary["params"] = n_params
    summary["exp_name"] = cfg.get("exp_name", out_dir.name)
    with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[Done] Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
