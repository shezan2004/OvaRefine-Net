"""Small U-Net baseline for 4GB GPUs; no external library model dependencies."""
import torch
from torch import nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, out_ch), nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, out_ch), nn.SiLU(inplace=True)
        )


class Up(nn.Module):
    def __init__(self, low_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(low_channels + skip_channels, out_channels)

    def forward(self, low, skip):
        up = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([up, skip], dim=1))


class SmallUNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        if base < 8 or base % 4 != 0:
            raise ValueError("base must be >=8 and a multiple of 4")
        self.enc1 = DoubleConv(3, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.center = DoubleConv(base * 8, base * 16)
        self.dropout = nn.Dropout2d(0.15)
        self.up4 = Up(base * 16, base * 8, base * 8)
        self.up3 = Up(base * 8, base * 4, base * 4)
        self.up2 = Up(base * 4, base * 2, base * 2)
        self.up1 = Up(base * 2, base, base)
        self.out = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(F.max_pool2d(x1, 2))
        x3 = self.enc3(F.max_pool2d(x2, 2))
        x4 = self.enc4(F.max_pool2d(x3, 2))
        x5 = self.dropout(self.center(F.max_pool2d(x4, 2)))
        x = self.up4(x5, x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)
        return self.out(x)


def combined_loss(logits, masks):
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    preds = torch.sigmoid(logits)
    axes = (1, 2, 3)
    intersection = (preds * masks).sum(axes)
    dice = (2 * intersection + 1.0) / (preds.sum(axes) + masks.sum(axes) + 1.0)
    return bce + (1.0 - dice.mean())


def binary_metrics(logits, masks):
    pred = (torch.sigmoid(logits) >= 0.5).float()
    dims = (1, 2, 3)
    tp = (pred * masks).sum(dims)
    ps = pred.sum(dims)
    gs = masks.sum(dims)
    dice = (2 * tp + 1e-7) / (ps + gs + 1e-7)
    iou = (tp + 1e-7) / (ps + gs - tp + 1e-7)
    return dice, iou
