"""Run BEFORE training to inspect image/mask pairing and split overlap."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from src.data import file_index, split_stems


def inspect_subset(root, subset):
    folder = root / subset
    if not folder.exists():
        return {"status": "not downloaded"}
    images = file_index(folder / "images")
    masks = file_index(folder / "annotations", masks=True)
    info = {"image_files": len(images), "mask_files": len(masks), "splits": {}}
    all_splits = {}
    for split in ["train.txt", "val.txt", "test.txt"]:
        if not (folder / split).exists():
            continue
        stems = split_stems(folder / split)
        keys = [s.lower() for s in stems]
        all_splits[split] = set(keys)
        missing = [s for s in keys if s not in images or s not in masks]
        info["splits"][split] = {"count": len(stems), "missing_pairs": len(missing),
                                   "examples_missing": missing[:8]}
    for a in all_splits:
        for b in all_splits:
            if a < b:
                info[f"overlap_{a}_{b}"] = len(all_splits[a] & all_splits[b])
    values = Counter()
    sample_paths = list(masks.values())[:min(15,len(masks))]
    for p in sample_paths:
        with Image.open(p) as im:
            a = np.asarray(im.convert('L'))
        for value in np.unique(a):
            values[int(value)] += 1
    info["sample_mask_pixel_values"] = dict(values)
    info["sample_masks_checked"] = len(sample_paths)
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/MMOTU")
    args = parser.parse_args()
    root = Path(args.data_root)
    result = {"OTU_2d": inspect_subset(root, "OTU_2d"),
              "OTU_3d_CEUS": inspect_subset(root, "OTU_3d")}
    print(json.dumps(result, indent=2))
    print("\nRESEARCH CHECK: patient identifiers are not contained in this file audit.")
    print("Verify patient-level separation with dataset metadata before publication.")
    print("If nonzero mask pixels include ignore labels, change mask handling BEFORE training.")
    if not (root / "OTU_2d").exists():
        print("\nNEXT: download MMOTU, then place OTU_2d under data/MMOTU/.")


if __name__ == "__main__":
    main()
