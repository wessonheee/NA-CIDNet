"""
Convert raw ExDark images and bbGt annotations into a stratified COCO-80-aligned
YOLO validation split (`images/val`, `labels/val`, and `exdark.yaml`) for zero-shot
evaluation with off-the-shelf Ultralytics YOLOv8/v11 detectors.

Usage:
    python tools/prepare_exdark_yolo.py \
        --exdark_dir ./datasets/ExDark_raw \
        --out_dir ./datasets/ExDark \
        --val_ratio 0.2 \
        --seed 42
"""
import argparse
import random
import shutil
from pathlib import Path

from PIL import Image

# Exact mapping from ExDark 12 classes to COCO-80 class IDs for zero-shot YOLO evaluation
EXDARK_TO_COCO = {
    "People": 0,
    "Bicycle": 1,
    "Car": 2,
    "Motorbike": 3,
    "Bus": 5,
    "Boat": 8,
    "Cat": 15,
    "Dog": 16,
    "Bottle": 39,
    "Cup": 41,
    "Chair": 56,
    "Table": 60,
}

COCO_NAMES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus",
    6: "train", 7: "truck", 8: "boat", 9: "traffic light", 10: "fire hydrant",
    11: "stop sign", 12: "parking meter", 13: "bench", 14: "bird", 15: "cat",
    16: "dog", 17: "horse", 18: "sheep", 19: "cow", 20: "elephant", 21: "bear",
    22: "zebra", 23: "giraffe", 24: "backpack", 25: "umbrella", 26: "handbag",
    27: "tie", 28: "suitcase", 29: "frisbee", 30: "skis", 31: "snowboard",
    32: "sports ball", 33: "kite", 34: "baseball bat", 35: "baseball glove",
    36: "skateboard", 37: "surfboard", 38: "tennis racket", 39: "bottle",
    40: "wine glass", 41: "cup", 42: "fork", 43: "knife", 44: "spoon", 45: "bowl",
    46: "banana", 47: "apple", 48: "sandwich", 49: "orange", 50: "broccoli",
    51: "carrot", 52: "hot dog", 53: "pizza", 54: "donut", 55: "cake", 56: "chair",
    57: "couch", 58: "potted plant", 59: "bed", 60: "dining table", 61: "toilet",
    62: "tv", 63: "laptop", 64: "mouse", 65: "remote", 66: "keyboard",
    67: "cell phone", 68: "microwave", 69: "oven", 70: "toaster", 71: "sink",
    72: "refrigerator", 73: "book", 74: "clock", 75: "vase", 76: "scissors",
    77: "teddy bear", 78: "hair drier", 79: "toothbrush",
}


def convert_exdark(exdark_dir: Path, out_dir: Path, val_ratio: float = 0.2, seed: int = 42):
    img_root = exdark_dir / "images"
    ann_root = exdark_dir / "Annotations"
    if not ann_root.exists():
        # Official ExDark release sometimes uses the typo folder name "Annnotations"
        ann_root = exdark_dir / "Annnotations"
    if not img_root.exists() or not ann_root.exists():
        raise FileNotFoundError(
            f"Expected `images/` and `Annotations/` (or `Annnotations/`) inside {exdark_dir}"
        )

    rng = random.Random(seed)
    selected = []
    for cls_dir in sorted([d for d in img_root.iterdir() if d.is_dir()]):
        imgs = sorted([f for f in cls_dir.iterdir() if f.is_file()])
        rng.shuffle(imgs)
        k = max(1, int(round(len(imgs) * val_ratio)))
        for img_p in sorted(imgs[:k]):
            ann_p = ann_root / cls_dir.name / (img_p.name + ".txt")
            if ann_p.exists():
                selected.append((img_p, ann_p))

    img_out = out_dir / "images" / "val"
    lbl_out = out_dir / "labels" / "val"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n_imgs, n_boxes = 0, 0
    for img_p, ann_p in selected:
        try:
            with Image.open(img_p) as im:
                w_img, h_img = im.size
        except Exception:
            continue
        if w_img <= 0 or h_img <= 0:
            continue

        yolo_lines = []
        for raw in ann_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            raw = raw.strip()
            if not raw or raw.startswith("%"):
                continue
            parts = raw.split()
            if len(parts) < 5:
                continue
            cls_name = parts[0]
            if cls_name not in EXDARK_TO_COCO:
                continue
            x, y, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            cx = max(0.0, min(1.0, (x + bw * 0.5) / w_img))
            cy = max(0.0, min(1.0, (y + bh * 0.5) / h_img))
            nw = max(0.0, min(1.0, bw / w_img))
            nh = max(0.0, min(1.0, bh / h_img))
            if nw <= 1e-4 or nh <= 1e-4:
                continue
            yolo_lines.append(f"{EXDARK_TO_COCO[cls_name]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            n_boxes += 1

        if not yolo_lines:
            continue

        shutil.copy2(img_p, img_out / img_p.name)
        (lbl_out / f"{img_p.stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        n_imgs += 1

    yaml_lines = [
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/val",
        "val: images/val",
        "names:",
    ]
    for cid, cname in COCO_NAMES.items():
        yaml_lines.append(f"  {cid}: {cname}")
    (out_dir / "exdark.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"[OK] Prepared {n_imgs} validation images ({n_boxes} COCO-aligned boxes) in {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Convert ExDark to COCO-80-aligned YOLO val format.")
    p.add_argument("--exdark_dir", type=str, required=True, help="Raw ExDark root containing images/ and Annotations/.")
    p.add_argument("--out_dir", type=str, default="./datasets/ExDark", help="Output YOLO directory.")
    p.add_argument("--val_ratio", type=float, default=0.2, help="Stratified validation split ratio (default: 0.2).")
    p.add_argument("--seed", type=int, default=42, help="Random seed for stratified split.")
    args = p.parse_args()
    convert_exdark(Path(args.exdark_dir), Path(args.out_dir), val_ratio=args.val_ratio, seed=args.seed)


if __name__ == "__main__":
    main()
