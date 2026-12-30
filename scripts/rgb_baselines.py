"""Additional RGB experiments on private 10 m tiles. Never export geographic coordinates."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

from castor_eval.loading import Prediction, Tile, footprints_by_map, load_plants, load_tiles
from castor_eval.matching import match_greedy
from castor_eval.predict import _polygonal_part, _touches_border, pixels_to_local
from castor_eval.stitching import TileInstance, stitch
from castor_eval.zones import build_zone, score_zone

DATA = Path("dataset/dgx_10m_1280")
AREAS = (0.05, 0.10, 0.30, 0.50, 1.00)
VARI_GRID = [("fixed", i / 100) for i in range(5, 41, 5)] + [("otsu", None), ("mean_std", None)]
PROJECT = Transformer.from_crs(4326, 32725, always_xy=True)
cv2.setNumThreads(1)


def vegetation(bgr, index):
    b, g, r = cv2.split(bgr.astype(np.float32))
    if index == "vari":
        d = g + r - b
        return np.clip(np.divide(g - r, d, out=np.zeros_like(d), where=d != 0), -1, 1)
    if index == "ngrdi":
        return (g - r) / (g + r + 1e-6)
    total = b + g + r + 1e-6
    exg = (2 * g - r - b) / total
    if index == "exg":
        return exg
    if index == "exgr":
        return exg - (1.4 * r - g) / total
    raise ValueError(index)


def threshold(x, method, value):
    if method == "fixed":
        return value
    if method == "mean_std":
        return float(x.mean() + 2 * x.std())
    if method != "otsu":
        raise ValueError(method)
    lo, hi = float(x.min()), float(x.max())
    if hi == lo:
        return lo
    scaled = ((x - lo) * 255 / (hi - lo)).clip(0, 255).astype(np.uint8)
    cut, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_OTSU)
    return lo + cut * (hi - lo) / 255


def corners(record):
    (west, south), (east, north) = record["bbox"]
    return tuple(
        PROJECT.transform(x, y)
        for x, y in ((west, north), (east, north), (east, south), (west, south))
    )


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != (1280, 1280, 3):
        raise ValueError(f"Missing or unexpected tile: {path.name}")
    return image


def components(x, tile, method, value, minimum):
    mask = (x > threshold(x, method, value)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scale = 100 / (tile.width_px * tile.height_px)
    for contour in contours:
        if cv2.contourArea(contour) * scale < minimum:
            continue
        poly = _polygonal_part(shapely.make_valid(Polygon(contour.reshape(-1, 2))))
        if poly is None or poly.area * scale < minimum:
            continue
        metric = shapely.transform(poly, lambda xy: pixels_to_local(xy, tile))
        yield (
            poly.area * scale,
            TileInstance(metric, 1.0, (tile.name,), _touches_border(poly, tile)),
        )


def counts(predictions, truth):
    tp = len(match_greedy(predictions, truth, 0.5))
    return np.array([tp, len(predictions) - tp, len(truth) - tp])


def stats(total):
    tp, fp, fn = map(int, total)
    return dict(tp=tp, fp=fp, fn=fn, f1=2 * tp / max(1, 2 * tp + fp + fn))


def validation_rule(args):
    directory, method, value = args
    instances = defaultdict(list)
    labels = defaultdict(lambda: defaultdict(list))
    paths = sorted((directory / "labels").glob("*.json"))
    if len(paths) != 102:
        raise ValueError("Expected 102 validation tiles")
    for path in paths:
        record = json.loads(path.read_bytes())
        key = record["capture_id"]
        tile = Tile(path.stem, key, 1280, 1280, corners(record))
        image = read_image(directory / "images" / (path.stem + ".png"))
        instances[key].extend(
            components(vegetation(image, "vari"), tile, method, value, min(AREAS))
        )
        for ann in record["annotations"]:
            if not any(
                (p.get("allowed_value") or {}).get("name") == "Mamona" for p in ann["properties"]
            ):
                continue
            ring = ann["geometry"]["coordinates"][0]
            geom = Polygon([PROJECT.transform(lon, lat) for lat, lon in ring]).buffer(0)
            part = geom.intersection(tile.footprint_m)
            if part.area:
                labels[key][ann["id"]].append(part)
    totals = {a: np.zeros(3, dtype=int) for a in AREAS}
    for key, parts in instances.items():
        truth = [unary_union(group) for group in labels[key].values()]
        for a in AREAS:
            joined = stitch([obj for area, obj in parts if area >= a])
            totals[a] += counts([obj.geometry_m for obj in joined], truth)
    if not any(totals[1.0][[0, 2]]):
        raise ValueError("Missing validation annotations")
    return [
        dict(index="vari", method=method, value=value, min_area_m2=a, **stats(total))
        for a, total in totals.items()
    ]


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate(directory, output, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = pool.map(validation_rule, [(directory / "valid", m, v) for m, v in VARI_GRID])
        rows = [row for batch in batches for row in batch]
    save_rows(output / "vari_validation.csv", rows)
    return max(rows, key=lambda row: row["f1"])


def test_tiles(directory):
    """Check all corners before pairing private PNGs with anonymous public test IDs."""
    tiles = load_tiles(DATA / "tiles.csv")
    paths = sorted((directory / "test/labels").glob("*.json"))
    shifts = {}
    for tile, path in zip(tiles, paths, strict=True):
        record = json.loads(path.read_bytes())
        offsets = np.array(corners(record)) - np.array(tile.corners_m)
        expected = shifts.setdefault(tile.map_id, np.rint(offsets[0] / 20) * 20)
        if not np.allclose(offsets, expected, rtol=0, atol=0.001):
            raise ValueError(f"Test georeferencing mismatch at {tile.name}")
        yield tile, directory / "test/images" / (path.stem + ".png")


def write_layer(path, features, **metadata):
    obj = dict(type="FeatureCollection", coordinate_frame="local_m", features=features, **metadata)
    data = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))


def feature(key, geom, **properties):
    return dict(type="Feature", properties=dict(map=key, **properties), geometry=mapping(geom))


def spray_zone(predictions, footprints, radius):
    if not radius:
        return build_zone(predictions, 1.0, footprints, 0.0)
    # Dilation distributes over union. Buffer one polygon at a time to bound GEOS memory.
    zones = {}
    for key, footprint in footprints.items():
        parts = [
            poly.buffer(radius, quad_segs=16)
            for pred in predictions
            if pred.map_id == key
            for poly in shapely.get_parts(pred.geometry_m)
        ]
        zones[key] = unary_union(parts).intersection(footprint) if parts else None
    return zones


def export(args):
    directory, output, rule = args
    index = rule["index"]
    rows = list(test_tiles(directory))
    plants = load_plants(DATA / "plants.geojson")
    footprints = footprints_by_map([tile for tile, _ in rows])
    instances = defaultdict(list)
    for tile, path in rows:
        x = vegetation(read_image(path), index)
        parts = components(x, tile, rule["method"], rule["value"], rule["min_area_m2"])
        instances[tile.map_id].extend(obj for _, obj in parts)
    total = np.zeros(3, dtype=int)
    predictions = []
    for key in sorted(footprints):
        geoms = [obj.geometry_m for obj in stitch(instances[key])]
        truth = [plant.geometry_m for plant in plants if plant.map_id == key]
        total += counts(geoms, truth)
        predictions.extend(Prediction(key, g, 1.0) for g in geoms)
    metrics = stats(total)
    print(index, metrics, flush=True)
    features = [feature(q.map_id, q.geometry_m, confidence=1.0) for q in predictions]
    write_layer(output / f"{index}.geojson.gz", features, run_id=index, conf_threshold=1.0)
    return score_layers(output, rule, predictions, plants, footprints, metrics)


def score_layers(output, rule, predictions, plants, footprints, metrics):
    index = rule["index"]
    results = []
    for strategy, radius in [("E2", 0.0), ("E3", 1.0)]:
        zones = spray_zone(predictions, footprints, radius)
        ev = score_zone(zones, plants, footprints)
        name = f"{index}_{strategy}"
        features = [feature(k, g) for k, g in zones.items() if g is not None]
        write_layer(
            output / f"{name}.geojson.gz",
            features,
            zone_id=name,
            strategy=strategy,
            dilation_m=radius,
            source_run=index,
        )
        results.append(
            dict(
                index=index,
                strategy=strategy,
                method=rule["method"],
                threshold=rule["value"],
                min_area_m2=rule["min_area_m2"],
                **metrics,
                plants=ev.n_plants,
                tr60=ev.coverage_recall(0.6),
                tr90=ev.coverage_recall(0.9),
                area_pct=ev.sprayed_pct_of_footprint,
                waste_pct=ev.clean_pct_of_footprint,
                dice=ev.dice_micro,
                waste_m2_per_plant=ev.clean_m2_per_plant,
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    vari = validate(args.dataset, args.output, args.workers)
    rules = [dict(index=k, method="fixed", value=0.25, min_area_m2=1.0) for k in ("exg", "exgr")]
    rules.append(vari)
    results = [export((args.dataset, args.output, rule)) for rule in rules]
    save_rows(args.output / "metrics.csv", [row for group in results for row in group])


if __name__ == "__main__":
    main()
