"""Build the Commons benchmark: geotagged Wikimedia Commons photos of Singapore estates and
skylines, whose camera position is the answer.

    python scripts/commons_cases.py --boundary sg_boundary.geojson --images commons_images \
        --out benchmarks/commons_cases.json --n 60

Keeps links, licence and author only (photos stay on Commons; the benchmark downloads them
when it runs). A photo is kept when the segmenter sees buildings (20%+) and some sky (5%+)
and it has at least 6 long vertical edges, i.e. the kind of view the plan-view search works on.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sg_geolocator import commons, plan2d, raster, scene
from sg_geolocator.geo import Boundary


def download(s, url: str, path: Path) -> bool:
    if path.exists():
        return True
    r = s.get(url, timeout=60)
    if r.status_code != 200:
        return False
    path.write_bytes(r.content)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundary")
    ap.add_argument("--images", default="commons_images")
    ap.add_argument("--out", default="benchmarks/commons_cases.json")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    s = commons.session()
    found = commons.search(Boundary.from_geojson(a.boundary) if a.boundary else None, s=s)
    pids = commons.benchmark_candidates(found)
    print(f"{len(pids)} of {len(found)} titles read like estate/skyline views", flush=True)
    recs = commons.spread(commons.benchmark_details(found, pids, s=s), 4 * a.n)
    img_dir = Path(a.images)
    img_dir.mkdir(exist_ok=True)
    seg = scene.Segmenter.shared()
    kept = []
    for r in recs:
        path = img_dir / f"{r['name']}.jpg"
        if not download(s, r["url"], path):
            continue
        comp = raster.composition(seg.labels(path, width=64))
        edges = len(plan2d.photo_edges(path))
        if comp["building"] >= 0.2 and comp["sky"] >= 0.05 and edges >= 6:
            kept.append({**r, "image": path.name, "composition": {k: round(v, 2) for k, v in comp.items()}, "edges": edges})
            print(f"  keep {r['name']} {r['title'][:60]} {comp} edges {edges}", flush=True)
        else:
            path.unlink()
        if len(kept) == a.n:
            break
    Path(a.out).write_text(json.dumps({
        "note": "Geotagged Wikimedia Commons photos (camera position = answer), estate and skyline views spread over "
                "the island, for the island-wide search benchmark. Links only: photos remain on Commons under the "
                "licence named in each case (see 'page').",
        "cases": kept}, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(kept)} cases -> {a.out}")


if __name__ == "__main__":
    main()
