"""Recompute scores from public RGB vectors, without the private images."""

import argparse
import csv
from math import isclose
from pathlib import Path

from castor_eval.evaluation import evaluate_run
from castor_eval.loading import footprints_by_map, load_plants, load_predictions, load_tiles
from castor_eval.zones import load_zone_layer, score_zone


def check(path):
    dataset = Path("dataset/dgx_10m_1280")
    plants = load_plants(dataset / "plants.geojson")
    footprints = footprints_by_map(load_tiles(dataset / "tiles.csv"))
    with (path / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    pairs = {(k, s) for k in ("exg", "exgr", "vari") for s in ("E2", "E3")}
    if len(rows) != len(pairs) or {(r["index"], r["strategy"]) for r in rows} != pairs:
        raise ValueError("Expected one E2 and one E3 row for each RGB index")
    counts = {}
    for row in rows:
        key, strategy = row["index"], row["strategy"]
        if key not in counts:
            run = load_predictions(path / f"{key}.geojson.gz")
            counts[key] = evaluate_run(
                run.predictions, plants, footprints, run.conf_threshold
            ).counts
        c = counts[key]
        layer = load_zone_layer(path / f"{key}_{strategy}.geojson.gz")
        if layer.zone_id != f"{key}_{strategy}" or set(layer.zones) != set(footprints):
            raise ValueError(f"Unexpected layer or map IDs for {key} {strategy}")
        ev = score_zone(layer.zones, plants, footprints)
        values = dict(
            tp=c.tp,
            fp=c.fp,
            fn=c.fn,
            f1=c.f1,
            plants=ev.n_plants,
            tr60=ev.coverage_recall(0.6),
            tr90=ev.coverage_recall(0.9),
            area_pct=ev.sprayed_pct_of_footprint,
            waste_pct=ev.clean_pct_of_footprint,
            dice=ev.dice_micro,
            waste_m2_per_plant=ev.clean_m2_per_plant,
        )
        for metric, value in values.items():
            if not isclose(value, float(row[metric]), abs_tol=1e-8):
                raise ValueError(f"{key} {strategy} {metric}: {value} vs {row[metric]}")
        print(f"{layer.zone_id}: {ev.n_plants} plants, F1 {c.f1:.2%}, TR@90 {values['tr90']:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("predictions/rgb_extension"))
    check(parser.parse_args().path)
