"""
Downstream Object Detection Evaluation on ExDark using Ultralytics YOLO.
Usage on Colab (after `pip install ultralytics`):
    python tools/eval_exdark_yolo.py \
        --config configs/exp5_full_na_cidnet.yaml \
        --ckpt runs/full_sice/best.pth \
        --exdark_img_dir ./datasets/ExDark/images/val \
        --exdark_yaml ./datasets/ExDark/exdark.yaml \
        --out_dir ./eval_outputs/exdark \
        --yolo_weights yolov8s.pt
"""
import argparse
import json
import sys
from pathlib import Path

import yaml
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import build_model_from_cfg
from data import UnpairedLLIEDataset
from engine import load_checkpoint
from engine.evaluator import _save_tensor_png, tiled_forward


def parse_args():
    p = argparse.ArgumentParser(description="Enhance ExDark images and evaluate downstream YOLO detection.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--exdark_img_dir", type=str, required=True)
    p.add_argument("--exdark_yaml", type=str, default=None, help="YOLO dataset yaml for Raw vs Enhanced mAP evaluation.")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--work_dir", type=str, default="./work_dirs/exdark_eval", help="Fast local SSD staging dir for enhanced images + symlinked labels.")
    p.add_argument("--yolo_weights", type=str, default="yolov8s.pt")
    p.add_argument("--alpha_s", type=float, default=1.0)
    p.add_argument("--tile_size", type=int, default=1024)
    p.add_argument("--skip_enhance", action="store_true", help="Only run YOLO val on already enhanced images.")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage enhanced images on fast local disk (images/val + labels/val) so Ultralytics resolves labels automatically!
    work_dir = Path(args.work_dir)
    enh_img_dir = work_dir / "images" / "val"
    enh_img_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.skip_enhance:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        model = build_model_from_cfg(cfg["model"]).to(device)
        load_checkpoint(args.ckpt, model=model, map_location=device, restore_rng=False)
        model.trans.alpha_s = float(args.alpha_s)
        model.eval()

        ds = UnpairedLLIEDataset(args.exdark_img_dir)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
        for i, batch in enumerate(loader, 1):
            low = batch["low"].to(device, non_blocking=True)
            pred = tiled_forward(model, low, tile_size=args.tile_size, overlap=64)
            stem = Path(batch["name"][0]).stem
            _save_tensor_png(pred, enh_img_dir / f"{stem}.jpg")
            if i % 200 == 0 or i == len(ds):
                print(f"[ExDark] Enhanced {i}/{len(ds)} images...")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.exdark_yaml:
        raw_yaml = Path(args.exdark_yaml)
        with open(raw_yaml, "r", encoding="utf-8") as f:
            ycfg = yaml.safe_load(f)

        # Symlink labels/val from raw ExDark into work_dir/labels/val
        raw_labels = Path(ycfg["path"]) / "labels" / "val"
        work_labels = work_dir / "labels" / "val"
        work_labels.parent.mkdir(parents=True, exist_ok=True)
        if work_labels.exists() or work_labels.is_symlink():
            if work_labels.is_symlink():
                work_labels.unlink()
        if not work_labels.exists() and raw_labels.exists():
            work_labels.symlink_to(raw_labels)

        enh_yaml = work_dir / "exdark_enhanced.yaml"
        ycfg_enh = dict(ycfg)
        ycfg_enh["path"] = str(work_dir)
        with open(enh_yaml, "w", encoding="utf-8") as f:
            yaml.safe_dump(ycfg_enh, f, sort_keys=False)

        from ultralytics import YOLO
        det = YOLO(args.yolo_weights)

        print("\n>>> [1/2] Evaluating YOLO on RAW ExDark...")
        res_raw = det.val(data=str(raw_yaml), split="val", verbose=False)
        print(">>> [2/2] Evaluating YOLO on ENHANCED ExDark...")
        res_enh = det.val(data=str(enh_yaml), split="val", verbose=False)

        summary = {
            "yolo_weights": args.yolo_weights,
            "alpha_s": float(args.alpha_s),
            "raw": {
                "mAP50": round(float(res_raw.box.map50), 4),
                "mAP50_95": round(float(res_raw.box.map), 4),
                "precision": round(float(res_raw.box.mp), 4),
                "recall": round(float(res_raw.box.mr), 4),
            },
            "enhanced": {
                "mAP50": round(float(res_enh.box.map50), 4),
                "mAP50_95": round(float(res_enh.box.map), 4),
                "precision": round(float(res_enh.box.mp), 4),
                "recall": round(float(res_enh.box.mr), 4),
            },
            "delta_mAP50": round(float(res_enh.box.map50 - res_raw.box.map50), 4),
            "delta_mAP50_95": round(float(res_enh.box.map - res_raw.box.map), 4),
        }
        with open(out_dir / "exdark_yolo_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("\n[ExDark YOLO Raw vs Enhanced]\n", json.dumps(summary, indent=2))
    else:
        print("[ExDark] --exdark_yaml not provided; skipped YOLO mAP scoring.")


if __name__ == "__main__":
    main()
