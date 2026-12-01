# Experiment scripts

The scripts used to build the splits and targets and to train and evaluate the U-Net and YOLO models of the paper. They are published so that the training protocol can be inspected. They are copies of the code that ran the experiments (comments and messages are in Portuguese), with a few comments edited. They are separate from the `sprayzone` package, which reimplements the evaluation protocol and has the tests.

The full dataset and the trained weights are not distributed, so these scripts do not reproduce the results of the paper on their own.

| Script | What it does |
|---|---|
| `make_folds.py` | Builds the three folds of the map rotation and the buffered and original masks. Split rule: the test map is held out entirely; each remaining map is shuffled with one `random.Random(42)` (map order A, B, C) and divided 85/15 into training and validation. The fold with Map C as the test field keeps the split of the first submission. The tile list it reads (`--tiles-csv`) belongs to the dataset and is not distributed. |
| `create_masks.py` | Spraying-zone masks: dilation of the annotated polygons by 1.5 m, converted to pixels with the GSD of the longer tile side (50 m). |
| `train/` | U-Net: data loading and augmentation, loss, metrics, training loop with early stopping, checkpoint selection by TR@60 on validation, threshold calibration and test evaluation. |
| `train_yolo/` | YOLO segmentation (Ultralytics): conversion of masks to polygons, training with the same selection criterion and evaluation with the same metrics. |
| `eval_post_dilation.py` | U-Net route "no buffer + dilation": dilates the predictions of a model trained on the original masks and recalibrates the threshold on validation. |
| `eval_yolo_conf.py` | YOLO confidence sweep, with and without inference-time dilation. |

## Environment

Python 3.14, PyTorch 2.11.0 (CUDA 12.8), torchvision 0.26.0, segmentation-models-pytorch 0.5.0, Ultralytics 8.4.126, albumentations, OpenCV, Pillow, numpy, matplotlib, tqdm. The `sprayzone` package does not need these.

## Commands

Run from this folder. `DATA` is one fold, with `{train,valid,test}/{images,labels,masks_buffer,masks_no_buffer}`.

U-Net (seeds 0, 1 and 2; `--masks-dirname masks_no_buffer` for the original boundaries):

```bash
python -m train.train --data DATA --output runs --run-name resnet34_drop_0.2_aug_seed0 \
    --encoder resnet34 --masks-dirname masks_buffer --seed 0 --dropout 0.2 --augment \
    --img-size 512 --batch-size 8 --epochs 100 --lr 1e-4 --patience 20 --min-select-epoch 10
```

YOLO:

```bash
python -m train_yolo.train_yolo --data DATA --masks-dirname masks_buffer --yolo-cache-dir cache \
    --output runs --run-name yolo26m-seg_noaug_seed0 --model yolo26m-seg.pt --no-augment --seed 0 \
    --img-size 512 --batch-size 8 --epochs 100 --lr 1e-3 --optimizer AdamW \
    --patience 20 --min-select-epoch 10 --eval-device 0
```

The main options are described by `--help`. Epochs before `--min-select-epoch` do not compete for the best checkpoint and do not count towards the patience.
