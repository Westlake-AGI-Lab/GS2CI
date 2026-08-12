#!/usr/bin/env python3
"""Evaluate rendered RGB images with PSNR, SSIM, and LPIPS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SSIM_DATA_RANGE = 2.0


def files(path: Path) -> list[Path]:
    return sorted(item for item in path.iterdir() if item.suffix.lower() in EXTENSIONS)


def load(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    gt_files = files(args.gt)
    pred_files = files(args.pred)
    if len(gt_files) != len(pred_files) or not gt_files:
        raise ValueError(f"Expected equal nonzero image counts, got GT={len(gt_files)} and pred={len(pred_files)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    per_image = []
    for gt_path, pred_path in zip(gt_files, pred_files):
        gt = load(gt_path, device)
        pred = load(pred_path, device)
        if gt.shape != pred.shape:
            raise ValueError(f"Image shape mismatch: {gt_path} {gt.shape} vs {pred_path} {pred.shape}")
        gt_np = gt[0].permute(1, 2, 0).cpu().numpy()
        pred_np = pred[0].permute(1, 2, 0).cpu().numpy()
        per_image.append(
            {
                "gt": gt_path.name,
                "pred": pred_path.name,
                "psnr": float(peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0)),
                # Preserve the reported protocol and its legacy skimage float-image convention.
                "ssim": float(structural_similarity(gt_np, pred_np, channel_axis=-1, data_range=SSIM_DATA_RANGE)),
                "lpips": float(lpips_model(gt * 2 - 1, pred * 2 - 1).item()),
            }
        )
    report = {
        "count": len(per_image),
        "average": {key: float(np.mean([row[key] for row in per_image])) for key in ("psnr", "ssim", "lpips")},
        "images": per_image,
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
