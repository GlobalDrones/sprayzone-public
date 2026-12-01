# sprayzone

Reference implementation of the evaluation protocol and geospatial post-processing used in the study on buffered spraying-zone segmentation of early-stage weeds in soybean from UAV imagery at 60 m. The repository contains the code that defines what is being learned and how it is scored, so that the methods can be inspected and reused on other data.

## Contents

| Module | Paper section | What it implements |
|---|---|---|
| `sprayzone/buffer.py` | Buffered spraying-zone targets | Conversion of the 1.5 m margin to pixels from the effective tile GSD (longer side of the tile), circular dilation of the rasterized annotations (training targets) and of predictions (inference-time dilation). |
| `sprayzone/metrics.py` | Evaluation metrics | Polygon coverage `C_i = |G_i ∩ P| / |G_i|`, Target Recall `TR@k` for k ∈ {0.25, 0.50, 0.60, 0.75, 0.90}, micro pixel metrics, Dice/IoU Macro, positive- and negative-tile statistics, the area measures with a single reference (Area, Waste outside the 1.5 m ring, Missed), and the validation threshold search (maximum Dice Micro over 0.02 to 0.09 in steps of 0.01 and 0.10 to 0.90 in steps of 0.05). |
| `sprayzone/geo.py` | Full-orthomosaic inference and geospatial reconstruction | 50 m sliding windows with 20% overlap, resizing of each window with the antialiased bilinear filter used in training, vectorization with `rasterio.features.shapes`, merging with `shapely.ops.unary_union`, invalid-geometry repair, Douglas-Peucker simplification (0.1 m), removal of polygons below 0.5 m², GeoJSON export with `id`, `area_m2`, `area_ha` and `perimeter_m`. |
| `sprayzone/labels.py` | Annotation format | Reading and writing polygon annotations in the YOLO segmentation text format. |
| `sprayzone/model.py` | Segmentation models | U-Net with a ResNet encoder, spatial dropout before the segmentation head, and the BCE + soft Dice loss. Optional dependency. |
| `experiments/` | Training and evaluation protocol | Scripts that built the splits and masks and trained and evaluated the U-Net and YOLO models (`experiments/README.md`). |

`TR@k` is always computed against the original, non-dilated weed polygons, whatever target the model was trained on, so it is comparable across buffered training, boundary training and inference-time dilation. Pixel metrics are computed against the reference mask of each experimental condition.

## Installation

```bash
pip install -e .             # buffer, metrics, geospatial pipeline
pip install -e ".[model]"    # adds torch and segmentation-models-pytorch for model.py
pip install -e ".[test]"
```

## Quick start

```bash
python examples/quickstart.py --out demo_output
```

The script generates synthetic 50 m × 50 m tiles with weed polygons, builds the 1.5 m buffered targets, calibrates the threshold of a stand-in predictor on validation tiles and scores it on test tiles with and without inference-time dilation. It then builds a synthetic georeferenced raster, runs the sliding-window pipeline and writes `demo_output/spraying_zones.geojson`, which can be opened in QGIS over `demo_output/synthetic_ortho.tif`. It runs on CPU in under a minute.

The stand-in predictor is an Excess Green threshold that takes the place of the trained network. The numbers it produces illustrate how the metrics behave and do not correspond to any result in the paper.

Using the metrics with your own predictions:

```python
from sprayzone import labels, metrics

polys = labels.read_yolo_polygons("tile.txt", size=512)  # original, non-dilated annotations
cov = metrics.polygon_coverages(pred_mask, polys)          # pred_mask: binary (512, 512)
print(metrics.target_recall(cov, 0.60))                    # TR@60 of this tile

# whole split at a frozen threshold
m = metrics.evaluate(prob_maps, target_masks, polygons_per_tile, threshold=0.65)
```

Running the geospatial pipeline with any model:

```python
from sprayzone import geo

def predict(batch_rgb):              # (B, 512, 512, 3) uint8 -> (B, 512, 512) binary
    ...

polys, epsg = geo.predict_orthomosaic("orthomosaic.tif", predict)
geo.to_geojson(polys, epsg, "spraying_zones.geojson")
```

## Sample tiles

`sample_tiles/` contains four tiles from the held-out test field, each covering 50 m × 50 m at about 2 cm/px, with their weed polygon annotations in YOLO format: one tile without weeds and three with 161, 288 and 601 annotated weeds. They are interior tiles of the field, distributed without georeferencing or embedded metadata. They are enough to run the evaluation on real imagery and to see how small an early-stage weed is at 60 m. Four tiles from a single field are too few to reproduce any result of the paper.

```bash
python examples/evaluate_tiles.py --tiles sample_tiles --dilate              # Excess Green stand-in
python examples/evaluate_tiles.py --tiles sample_tiles --pred-dir my_preds   # your own predictions
```

With `--dilate`, the Excess Green stand-in reaches a TR@60 of 0.998 on these tiles with an FP Ratio of 0.370, because it also marks the soybean rows as spraying zone. The sample tiles are distributed under the terms in `sample_tiles/README.md`, which differ from the license of the code.

## Tests

```bash
pytest
```

The tests cover the coverage and Target Recall computation on hand-built cases, the pixel and area metrics, the window resizing, the threshold tie-breaking rule, the metric-to-pixel radius conversion, the equivalence between dilating a probability map and dilating its thresholded mask, and the vectorization and merging of overlapping windows.

## What is not included

Apart from the four sample tiles, the UAV orthomosaics, tiles and annotations were acquired on commercial farms and are owned by Global Drones LTDA under agreements with the landowners that do not allow redistribution. Trained weights are also not distributed. The training scripts are in `experiments/`; the scripts that scheduled the runs and built the tables and figures of the paper are not included.

## License

The code is released under the MIT License (`LICENSE`). The sample tiles in `sample_tiles/` are licensed separately under CC BY-NC-ND 4.0, which forbids commercial use and redistribution of modified versions (`sample_tiles/README.md`).

## Citation

To be added after publication.
