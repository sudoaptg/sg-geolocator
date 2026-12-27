"""What the location search uses from each photo, saved so ranking can be tuned offline
(no photos, no models): scene labels, vertical edges, sky outline, lens angle and text.

    python scripts/photo_features.py --out benchmarks/photo_features.json.gz DIR [DIR ...]
"""

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sg_geolocator import plan2d, scene
from sg_geolocator.clues import TextReader, stacked_numbers
from sg_geolocator.skyline import _exif_hfov

WIDTH = 128


def features(path) -> dict:
    seg = scene.Segmenter.shared()
    lab = seg.labels(path, width=WIDTH)
    small = seg.labels(path, width=64)  # what the search itself uses
    pack = lambda a: {"shape": list(a.shape), "b64": base64.b64encode(a.astype(np.uint8).tobytes()).decode()}
    return {"image": Path(path).name, "labels": pack(lab), "labels64": pack(small),
            "edges": [round(float(x), 4) for x in plan2d.photo_edges(path)], "hfov": _exif_hfov(Image.open(path)),
            "shares": {k: round(v, 4) for k, v in seg.class_shares(path).items() if v >= 0.002},
            "texts": {t: [round(float(v), 4) for v in xy] for t, xy in TextReader().read_positions(path).items()},
            "stacked": [[t, round(float(s), 3), round(float(x), 4)] for t, s, x in stacked_numbers(path)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = [p for d in a.dirs for p in sorted(Path(d).iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    out = []
    for p in files:
        out.append(features(p))
        print(p.name, len(out[-1]["edges"]), "edges", list(out[-1]["texts"])[:5], flush=True)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write(json.dumps({"photos": out}).encode())
    print(f"{len(out)} photos -> {a.out}")


if __name__ == "__main__":
    main()
