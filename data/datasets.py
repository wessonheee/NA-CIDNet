import os
import random
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(folder: str) -> List[Path]:
    p = Path(folder)
    if not p.exists():
        raise FileNotFoundError(f"Image directory does not exist: {folder}")
    return sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS])


def _pair_files(low_dir: str, high_dir: str) -> List[Tuple[Path, Path]]:
    low_p, high_p = Path(low_dir), Path(high_dir)
    if not low_p.exists():
        raise FileNotFoundError(f"Low-light directory does not exist: {low_dir}")
    if not high_p.exists():
        raise FileNotFoundError(f"High-light directory does not exist: {high_dir}")

    low_files = _list_images(low_dir)
    high_files = _list_images(high_dir)

    # Case B & C: Scene subdirectories inside low_dir (SID train/test, SICE train)
    if not low_files:
        low_subdirs = sorted([d for d in low_p.iterdir() if d.is_dir()])
        if not low_subdirs:
            raise RuntimeError(f"No images or scene subdirectories found in {low_dir}")

        high_by_stem = {f.stem.lower(): f for f in high_files}
        pairs: List[Tuple[Path, Path]] = []
        for sdir in low_subdirs:
            s_low_imgs = _list_images(str(sdir))
            if not s_low_imgs:
                continue
            # Case B: SID style -> high_dir/<scene_id>/* (many-to-one)
            h_sdir = high_p / sdir.name
            if h_sdir.is_dir():
                s_high_imgs = _list_images(str(h_sdir))
                if not s_high_imgs:
                    continue
                h_by_name = {f.name: f for f in s_high_imgs}
                for lf in s_low_imgs:
                    hf = h_by_name.get(lf.name, s_high_imgs[0])
                    pairs.append((lf, hf))
            # Case C: SICE style -> high_dir/<scene_id>.JPG (many-to-one)
            elif sdir.name.lower() in high_by_stem:
                hf = high_by_stem[sdir.name.lower()]
                for lf in s_low_imgs:
                    pairs.append((lf, hf))

        if pairs:
            return pairs
        raise RuntimeError(
            f"Found {len(low_subdirs)} subdirectories in {low_dir} but could not match targets in {high_dir}."
        )

    # Case A: Standard flat paired directories (LOLv1, LOLv2, SICE_Grad/Mix, SID/eval)
    if not high_files:
        raise RuntimeError(f"No images found in {high_dir}")

    high_by_name = {f.name: f for f in high_files}
    high_by_stem = {f.stem: f for f in high_files}
    high_by_stem_lower = {f.stem.lower(): f for f in high_files}

    pairs = []
    for lf in low_files:
        if lf.name in high_by_name:
            pairs.append((lf, high_by_name[lf.name]))
        elif lf.stem in high_by_stem:
            pairs.append((lf, high_by_stem[lf.stem]))
        elif lf.stem.lower() in high_by_stem_lower:
            pairs.append((lf, high_by_stem_lower[lf.stem.lower()]))
        elif lf.stem.startswith("low"):
            # LOLv2 convention: low00001.png <-> normal00001.png
            cand = "normal" + lf.stem[3:]
            if cand in high_by_stem:
                pairs.append((lf, high_by_stem[cand]))

    if len(pairs) == len(low_files):
        return pairs

    # Fallback: align by sorted order if counts match
    if len(low_files) == len(high_files):
        return list(zip(low_files, high_files))

    raise RuntimeError(
        f"Could not pair all files between {low_dir} ({len(low_files)}) and {high_dir} ({len(high_files)}). "
        f"Matched only {len(pairs)}."
    )


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class PairedLLIEDataset(Dataset):
    """Paired low-light / normal-light dataset supporting LOLv1, LOLv2, SICE, and SID-sRGB."""

    def __init__(
        self,
        low_dir: str,
        high_dir: str,
        crop_size: Optional[int] = 256,
        is_train: bool = True,
        cache_in_ram: bool = False,
        gamma_range: Optional[Tuple[float, float]] = None,
    ):
        super().__init__()
        self.pairs = _pair_files(low_dir, high_dir)
        self.crop_size = crop_size
        self.is_train = is_train
        self.cache_in_ram = cache_in_ram
        self.gamma_range = gamma_range
        self._cache = {}
        if cache_in_ram:
            for idx, (lp, hp) in enumerate(self.pairs):
                with Image.open(lp) as li, Image.open(hp) as hi:
                    self._cache[idx] = (_pil_to_tensor(li), _pil_to_tensor(hi))

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_pair(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx in self._cache:
            return self._cache[idx][0].clone(), self._cache[idx][1].clone()
        lp, hp = self.pairs[idx]
        with Image.open(lp) as li, Image.open(hp) as hi:
            return _pil_to_tensor(li), _pil_to_tensor(hi)

    def __getitem__(self, idx: int):
        low, high = self._load_pair(idx)
        # Ensure spatial dimensions match (guards minor 1-2px diffs in SICE multi-exposure pairs)
        if high.shape[-2:] != low.shape[-2:]:
            high = torch.nn.functional.interpolate(
                high.unsqueeze(0), size=low.shape[-2:], mode="bilinear", align_corners=False
            ).squeeze(0)
        name = self.pairs[idx][0].name

        if self.is_train:
            _, H, W = low.shape
            cs = self.crop_size
            if cs is not None and (H >= cs and W >= cs):
                top = random.randint(0, H - cs)
                left = random.randint(0, W - cs)
                low = low[:, top : top + cs, left : left + cs]
                high = high[:, top : top + cs, left : left + cs]
            elif cs is not None:
                # Resize up slightly if an image is smaller than crop_size
                low = torch.nn.functional.interpolate(
                    low.unsqueeze(0), size=(max(H, cs), max(W, cs)), mode="bilinear", align_corners=False
                ).squeeze(0)
                high = torch.nn.functional.interpolate(
                    high.unsqueeze(0), size=(max(H, cs), max(W, cs)), mode="bilinear", align_corners=False
                ).squeeze(0)

            # Random flip & 90-degree rotations
            if random.random() < 0.5:
                low = torch.flip(low, dims=[2])
                high = torch.flip(high, dims=[2])
            if random.random() < 0.5:
                low = torch.flip(low, dims=[1])
                high = torch.flip(high, dims=[1])
            k_rot = random.randint(0, 3)
            if k_rot > 0:
                low = torch.rot90(low, k_rot, dims=[1, 2])
                high = torch.rot90(high, k_rot, dims=[1, 2])

            if self.gamma_range is not None:
                g = random.uniform(self.gamma_range[0], self.gamma_range[1])
                low = torch.clamp(low, 0.0, 1.0).pow(g)

        return {"low": low, "high": high, "name": name}


class UnpairedLLIEDataset(Dataset):
    """Unpaired evaluation dataset (LIME, DICM, MEF, NPE, VV, ExDark)."""

    def __init__(self, img_dir: str):
        super().__init__()
        self.files = _list_images(img_dir)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        fp = self.files[idx]
        with Image.open(fp) as im:
            low = _pil_to_tensor(im)
        return {"low": low, "name": fp.name, "path": str(fp)}


def build_dataloaders(data_cfg: dict, seed: int = 42):
    gamma_cfg = data_cfg.get("gamma_range", None)
    gamma_range = tuple(gamma_cfg) if gamma_cfg is not None else None

    train_set = PairedLLIEDataset(
        low_dir=data_cfg["train_low"],
        high_dir=data_cfg["train_high"],
        crop_size=int(data_cfg.get("crop_size", 256)),
        is_train=True,
        cache_in_ram=bool(data_cfg.get("cache_in_ram", False)),
        gamma_range=gamma_range,
    )
    val_set = PairedLLIEDataset(
        low_dir=data_cfg["val_low"],
        high_dir=data_cfg["val_high"],
        crop_size=None,
        is_train=False,
        cache_in_ram=False,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_set,
        batch_size=int(data_cfg.get("batch_size", 8)),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        generator=g,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=int(data_cfg.get("val_workers", 1)),
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader
