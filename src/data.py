"""Data loading for original MMOTU splits (image suffix .JPG, mask _binary.PNG)."""
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def split_stems(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    stems = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            stems.append(Path(entry.split()[0].replace("\\", "/")).stem)
    if not stems:
        raise ValueError(f"Split file is empty: {path}")
    return stems



def file_index(folder, masks=False):
    folder = Path(folder)

    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")

    mapping = {}

    for p in folder.iterdir():

        if not p.is_file() or p.suffix.lower() not in IMAGE_TYPES:
            continue

        stem = p.stem.lower()

        if masks:

            # Ignore double-binary annotations
            if stem.endswith("_binary_binary"):
                continue

            # Use only the official binary mask
            if not stem.endswith("_binary"):
                continue

            stem = stem[:-7]

        if stem in mapping:
            raise ValueError(
                f"Duplicate file mapping for {stem}: "
                f"{mapping[stem].name} and {p.name}"
            )

        mapping[stem] = p

    return mapping



class MMOTUDataset(Dataset):
    def __init__(self, data_root, subset="OTU_2d", split="train.txt", image_size=256, augment=False):
        self.folder = Path(data_root) / subset
        self.stems = split_stems(self.folder / split)
        images = file_index(self.folder / "images")
        masks = file_index(self.folder / "annotations", masks=True)
        self.pairs = []
        missing = []
        for stem in self.stems:
            key = stem.lower()
            if key not in images or key not in masks:
                missing.append(stem)
            else:
                self.pairs.append((stem, images[key], masks[key]))
        if missing:
            raise FileNotFoundError(
                f"{subset}/{split}: {len(missing)} image-mask pairs missing. "
                f"Examples: {missing[:8]}. Check image filenames and *_binary.PNG masks."
            )
        if len({stem.lower() for stem in self.stems}) != len(self.stems):
            raise ValueError(f"Duplicate image names in {subset}/{split}")
        self.size = int(image_size)
        self.augment = augment
        if self.size < 32 or self.size % 16 != 0:
            raise ValueError("image_size must be >=32 and a multiple of 16")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        stem, image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as im:
            image = im.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        with Image.open(mask_path) as m:
            mask = m.convert("L").resize((self.size, self.size), Image.Resampling.NEAREST)
        if self.augment and random.random() < 0.5:
            image = ImageOps.mirror(image)
            mask = ImageOps.mirror(mask)
        if self.augment and random.random() < 0.5:
            image = ImageOps.flip(image)
            mask = ImageOps.flip(mask)
        image_np = np.array(image, dtype=np.float32) / 255.0
        mask_np = np.array(mask, dtype=np.uint8)
        # MMOTU binary tumor mask: background is 0; ANY nonzero pixel is foreground.
        # Inspect the original mask values first to confirm they do not encode 'ignore' labels.
        mask_np = (mask_np > 0).astype(np.float32)
        image_tensor = torch.from_numpy(np.transpose((image_np - 0.5) / 0.5, (2, 0, 1)))
        mask_tensor = torch.from_numpy(mask_np[None, :, :])
        return image_tensor, mask_tensor, stem
