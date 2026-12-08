# Page-number detector training

Supply a YOLO detection dataset YAML with training and validation splits and a
single page-number class. Keep images and labels outside the repository. Use a
separate training environment for each recipe.

## pn_v4 (YOLO26m)

`train.py` extracts the training recipe for the pn_v4 page-number detector.
It uses scan-oriented pixel augmentations and trains at 1280 pixels.

```sh
python -m pip install ultralytics==8.4.210 albumentations==2.0.8
python metakat/page_number/training/train.py /path/to/dataset_v4_1280/data.yaml --name pn_v4 \
    --epochs 50 --patience 50 --save-period 5
```

The example writes to `runs/pn_v4`. Choose a fresh run name for a new run.
Run `train.py --help` for the available options.

## Selected checkpoint

Use `runs/pn_v4/weights/last.pt` from the 50-epoch run. It reached 98.1%
page-level accuracy on 1,856 validation pages at a detector confidence threshold
of 0.25. For the OCR + YOLO page-number engine, use 1280 px inference, batch
size 8, and map the detector's `PageNumber` class to `page-number`.

SHA-256 of the selected weights:
`4bff3da9b4812524638b347330ff53b233e3a27b87e954f0fc6a2d7f177fe9f4`.
