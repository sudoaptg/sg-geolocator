"""How well does refining work once the area is known? Scored offline on photos with known
positions, from their saved features (benchmarks/photo_features.json.gz): the start point is
up to 400 m off, as when somebody picks an area by eye.

    python scripts/local_rank_eval.py --buildings buildings.npz --plan sgplan.json.gz
"""

import argparse
import base64
import gzip
import json

import numpy as np

from sg_geolocator import panorama, plan2d, raster
from sg_geolocator.skyline import Buildings


def load():
    photos = {p["image"]: p for p in json.load(gzip.open("benchmarks/photo_features.json.gz"))["photos"]}
    cases = [(c["image"], c["lat"], c["lon"]) for c in json.load(open("benchmarks/commons_cases.json"))["cases"]]
    cases += [(c["image"], c["truth"]["lat"], c["truth"]["lon"]) for c in json.load(open("benchmarks/cases.json"))["cases"]]
    return photos, [c for c in cases if c[0] in photos]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buildings", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--off", type=float, default=400.0, help="Start point is up to this many metres off")
    a = ap.parse_args()
    b, plan = Buildings.load(a.buildings), raster.Plan.load(a.plan)
    photos, cases = load()
    start, end = [], []
    for i, (img, lat, lon) in enumerate(cases):
        rng = np.random.default_rng(i)
        t, th = plan2d.to_xy(lat, lon), rng.uniform(0, 2 * np.pi)
        c = t + a.off * np.sqrt(rng.uniform()) * np.array([np.cos(th), np.sin(th)])
        d = photos[img]["labels64"]
        labels = np.frombuffer(base64.b64decode(d["b64"]), np.uint8).reshape(d["shape"])
        r = panorama.nudge(plan, b, labels, *plan2d.to_latlon(c), photos[img]["hfov"])
        start.append(np.hypot(*(c - t)))
        end.append(np.hypot(*(plan2d.to_xy(r["lat"], r["lon"]) - t)))
    print(f"{len(cases)} photos, start up to {a.off:.0f} m off\n\n| | median | within 100 m | within 200 m |\n|---|---|---|---|")
    for name, e in (("start point", start), ("after refining", end)):
        e = np.array(e)
        print(f"| {name} | {np.median(e):.0f} m | {np.mean(e <= 100):.0%} | {np.mean(e <= 200):.0%} |")


if __name__ == "__main__":
    main()
