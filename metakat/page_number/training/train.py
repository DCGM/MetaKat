"""Train a page-number detector with document-oriented augmentation."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="YOLO detection dataset YAML")
    parser.add_argument("--name", default="pn_v1")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--save-period", type=int, default=-1)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"dataset YAML does not exist: {args.data}")

    import albumentations as A
    from ultralytics import YOLO

    augmentations = [
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        A.ImageCompression(quality_range=(40, 90), p=0.2),
        A.GaussNoise(std_range=(0.01, 0.04), p=0.1),
        A.ToGray(p=0.2),
        A.CLAHE(p=0.05),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.3, p=0.3),
        A.Downscale(scale_range=(0.5, 0.9), p=0.1),
    ]

    # Preserve page margins and avoid mirroring digits. Use mild zoom, shift, and skew.
    YOLO("yolo26m.pt").train(
        data=str(args.data.resolve()),
        imgsz=1280,
        batch=8,
        epochs=args.epochs,
        patience=args.patience,
        save_period=args.save_period,
        workers=2,
        cos_lr=True,
        seed=2026,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        plots=True,
        mosaic=0.0,
        close_mosaic=0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        fliplr=0.0,
        flipud=0.0,
        scale=0.25,
        translate=0.05,
        degrees=2.0,
        shear=0.0,
        perspective=0.0,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        augmentations=augmentations,
    )


if __name__ == "__main__":
    main()
