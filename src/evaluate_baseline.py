"""Evaluate checkpoint on source validation or separately held-out CEUS subset."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
import torch
from torch.utils.data import DataLoader
from src.data import MMOTUDataset
from src.model import SmallUNet, binary_metrics


def hd95_pixels(pred, truth):
    """95th percentile symmetric boundary distance in RESIZED pixels, not millimeters."""
    pred = pred.astype(bool)
    truth = truth.astype(bool)
    if not pred.any() and not truth.any():
        return 0.0
    if not pred.any() or not truth.any():
        return None
    a = pred ^ binary_erosion(pred)
    b = truth ^ binary_erosion(truth)
    dist_to_b = distance_transform_edt(~b)
    dist_to_a = distance_transform_edt(~a)
    return float(np.percentile(np.concatenate([dist_to_b[a], dist_to_a[b]]), 95))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/MMOTU")
    p.add_argument("--subset", choices=["OTU_2d", "OTU_3d"], default="OTU_2d")
    p.add_argument("--split", default="val.txt")
    p.add_argument("--checkpoint", default="outputs/baseline/best.pth")
    p.add_argument("--out", default="outputs/evaluation")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--save-images", type=int, default=6)
    args = p.parse_args()
    if not 0 < args.threshold < 1:
        raise ValueError("Threshold must be between 0 and 1")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    size = int(ckpt["image_size"])
    ds = MMOTUDataset(args.data_root, args.subset, args.split, image_size=size, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallUNet(base=16).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    out = Path(args.out) / args.subset
    out.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rows = []
    with torch.inference_mode():
        for n, (images, masks, stem) in enumerate(loader):
            images = images.to(device)
            masks = masks.to(device)
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(images)
            if device.type == "cuda": torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            prob = torch.sigmoid(logits)
            pred = (prob >= args.threshold).float()
            # binary_metrics uses its own threshold 0.5; explicitly compute here for custom threshold.
            pred_np = pred[0, 0].cpu().numpy().astype(np.uint8)
            true_np = masks[0, 0].cpu().numpy().astype(np.uint8)
            overlap = int(np.logical_and(pred_np, true_np).sum())
            den = int(pred_np.sum()) + int(true_np.sum())
            dice = (2 * overlap / den) if den else 1.0
            iou_den = den - overlap
            iou = (overlap / iou_den) if iou_den else 1.0
            hd = hd95_pixels(pred_np, true_np)
            rows.append({"stem": stem[0], "dice": dice, "iou": iou,
                         "hd95_resized_pixels": hd, "forward_ms": ms})
            if n < args.save_images:
                raw = ((images[0].cpu().numpy().transpose(1,2,0) * 0.5 + 0.5)*255)
                raw = np.clip(raw,0,255).astype(np.uint8)
                combined = np.concatenate([raw,
                    np.repeat((true_np * 255)[:,:,None],3,axis=2),
                    np.repeat((pred_np * 255)[:,:,None],3,axis=2)],axis=1)
                Image.fromarray(combined).save(out / f"example_{n+1:02d}.png")
    with (out / "per_image_metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    hd_values = [r["hd95_resized_pixels"] for r in rows if r["hd95_resized_pixels"] is not None]
    report = {"subset": args.subset, "split": args.split, "n":len(rows),
              "threshold": args.threshold, "dice_mean": float(np.mean([r['dice'] for r in rows])),
              "iou_mean": float(np.mean([r['iou'] for r in rows])),
              "hd95_mean_resized_pixels_nonempty":float(np.mean(hd_values)) if hd_values else None,
              "hd95_undefined_images":len(rows)-len(hd_values),
              "forward_ms_mean":float(np.mean([r['forward_ms'] for r in rows])),
              "device":str(device),
              "peak_cuda_memory_MB": (torch.cuda.max_memory_allocated()/1024**2 if device.type == 'cuda' else None)}
    (out / "metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report, indent=2))
    print("Outputs:", out)
    print("HD95 is measured in resized pixels, NOT physical units. Latency is model forward only.")


if __name__ == "__main__":
    main()
