# Additional RGB baselines

These are **local CPU results** from the 10 m, 1,280 px imagery, using the published 208 test windows, 138 reference plants and two local map coordinate frames. They extend the [DGX archive](../dgx_10m_1280/) without changing the original 135-rule selection or its NGRDI winner. The standalone VARI rule is separate from U-Net RGB+VARI.

## What the files contain

- [metrics.csv](metrics.csv) contains plant-level counts, F1 and two spray strategies per index. F1, TR@60, TR@90 and Dice are fractions. Area and waste percentages use the union of evaluated windows as the denominator.
- [vari_validation.csv](vari_validation.csv) records all 50 candidates on the 102 validation tiles. We froze the rule with the highest plant-level F1 before evaluating the test windows.
- Each `<index>.geojson.gz` contains stitched instances. Each `<index>_E2.geojson.gz` contains the undilated spray zone. Each `<index>_E3.geojson.gz` contains the zone with a 1 m margin. All coordinates are in local meters. Window overlaps count once.

| Index | Threshold | Minimum area (m²) | Local TP / FP / FN | Original DGX TP / FP / FN |
|---|---:|---:|---:|---:|
| ExG | 0.25 | 1 | 43 / 408 / 95 | 42 / 395 / 96 |
| ExGR | 0.25 | 1 | 46 / 310 / 92 | 44 / 298 / 94 |
| VARI | 0.20 | 1 | 32 / 366 / 106 | No standalone run in the archive |

The ExG and ExGR thresholds and areas come from the best validation rule for each index in the original DGX search. The reconstructed counts differ from the archived counts. The original per-index vectors were unavailable for comparison, so the cause remains unresolved. Keep the local zones and their corresponding local map scores together. The DGX per-window spray report evaluates 202 annotation fragments and cannot substitute for the per-plant zone scores here.

## Recompute the six rows from the published vectors

Run from the repository root. No images, training weights or GPU are needed.

```sh
uv run python scripts/check_rgb_layers.py
```

## Generate fresh layers in the training workspace

Use a separate output directory to preserve this snapshot. The same command works on the DGX with access to the original private dataset. It runs on CPU and does not require training.

```sh
uv run --extra rgb python scripts/rgb_baselines.py /path/to/ds_mamona_t10m_1280 --output local/rgb-run
uv run python scripts/check_rgb_layers.py local/rgb-run
```

The input must contain `valid` and `test`, each with matching `images/*.png` and `labels/*.json` files. The script checks the four corners of every test tile against the published geometry before using its anonymous ID. The validation export uses capture IDs, longitude/latitude bounding boxes and latitude/longitude annotation rings projected to EPSG 32725. Repeated annotation IDs within a capture are merged.

ExG is (2G − R − B)/(R + G + B). ExGR subtracts (1.4R − G)/(R + G + B) from ExG. Both denominators include a small epsilon. VARI is (G − R)/(G + R − B), clipped to [−1, 1], with zero assigned to a zero denominator. VARI candidates combine eight fixed thresholds from 0.05 through 0.40 in steps of 0.05, Otsu's method or the mean plus two standard deviations with minimum areas of 0.05, 0.10, 0.30, 0.50 or 1.00 m². Adaptive thresholds are computed per tile. Ties retain the first maximum in CSV order.

The script extracts external contours above the threshold, filters by nominal pixel area, projects them using all four tile corners and stitches instances within each map. It matches predictions at IoU ≥ 0.5. For E3 it dilates individual polygons before union to limit memory use on dense RGB contours. Circular arcs use 16 segments per quadrant. Both zones are clipped to the evaluated footprint. The reference neighborhood extends 1 m around the annotated crowns.

The published local run used Python 3.15, NumPy 2.6.0, OpenCV 5.1.0, Shapely 2.2.0 and pyproj 3.8.0. Dependency versions in a fresh locked environment may differ.
