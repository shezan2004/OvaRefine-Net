"""Train a lightweight U-Net baseline on source-domain OTU_2d only."""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.data import MMOTUDataset
from src.model import SmallUNet, combined_loss, binary_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, optimizer, scaler, amp):
    training = optimizer is not None
    model.train(training)
    total_loss = total_dice = total_iou = 0.0
    count = 0
    for images, masks, _ in tqdm(loader, leave=False, desc="train" if training else "val"):
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", enabled=amp):
                logits = model(images)
                loss = combined_loss(logits, masks)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        with torch.no_grad():
            d, iou = binary_metrics(logits.detach(), masks)
        n = images.size(0)
        total_loss += float(loss.item()) * n
        total_dice += float(d.sum().item())
        total_iou += float(iou.sum().item())
        count += n
    return {"loss": total_loss/count, "dice": total_dice/count, "iou": total_iou/count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/MMOTU")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/baseline")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    print("Device:", device, "| CUDA:", torch.version.cuda, "| mixed precision:", amp)
    if device.type == "cpu":
        print("WARNING: Training is using CPU. Check your GPU PyTorch install if RTX 2050 was expected.")
    train_data = MMOTUDataset(args.data_root, "OTU_2d", "train.txt", args.image_size, augment=True)
    val_data = MMOTUDataset(args.data_root, "OTU_2d", "val.txt", args.image_size, augment=False)
    train_keys = {s.lower() for s in train_data.stems}
    val_keys = {s.lower() for s in val_data.stems}
    if train_keys & val_keys:
        raise ValueError("Training and validation splits overlap by image filename!")
    print("Source train images:", len(train_data), "| source validation images:", len(val_data))
    print("NOTE: image-level overlap checked; patient-level overlap needs separate metadata audit.")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=amp)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=amp)
    model = SmallUNet(base=16).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    best = float("-inf")
    stale = 0
    with (out / "history.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_dice", "train_iou", "val_loss", "val_dice", "val_iou"])
        for epoch in range(1, args.epochs + 1):
            train = run_epoch(model, train_loader, device, optimizer, scaler, amp)
            val = run_epoch(model, val_loader, device, None, scaler, amp)
            writer.writerow([epoch, train["loss"], train["dice"], train["iou"],
                             val["loss"], val["dice"], val["iou"]])
            f.flush()
            print(f"Epoch {epoch}: train Dice={train['dice']:.4f}, val Dice={val['dice']:.4f}, val IoU={val['iou']:.4f}")
            if val["dice"] > best:
                best, stale = val["dice"], 0
                torch.save({"model_state": model.state_dict(), "image_size": args.image_size,
                            "epoch": epoch, "val_dice": best, "seed": args.seed}, out / "best.pth")
                print("  Saved best checkpoint ->", out / "best.pth")
            else:
                stale += 1
                if stale >= args.patience:
                    print("Early stopping. No improvement for", args.patience, "epochs.")
                    break
    print("Best source-validation Dice:", round(best, 4))
    print("NEXT: run evaluation script on source validation, review predicted masks.")


if __name__ == "__main__":
    main()
