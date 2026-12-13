"""Which area guesser works on high-floor / estate views? Scored on the Commons benchmark.

    python scripts/area_eval.py --cases benchmarks/commons_cases.json \
        --commons-clip commons-streetclip.npz --commons-megaloc commons-megaloc.npz \
        --mapillary index.npz --geocell geocell.npz > area_eval.md

Every method sees the same benchmark photos (their embeddings are looked up in the Commons
embedding files by page id). Leakage control: for each case, the case photo itself and every
photo by the same uploader within 2 km are removed from what the method may use, since one
person's photos of one place are near-duplicates. The retrained area classifier is trained
in 5 folds over the cases for the same reason.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from sg_geolocator.geocell import GeoCellClassifier
from sg_geolocator.retrieval import RetrievalIndex

M = 111_000.0
COS = math.cos(math.radians(1.35))


def km(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.hypot((a[..., 0] - b[..., 0]) * 111.0, (a[..., 1] - b[..., 1]) * 111.0 * COS)


def load(path):
    d = np.load(path)
    pid = np.array([str(p).split(":")[-1] for p in d["paths"]])
    return {"emb": d["embeddings"].astype(np.float32), "coords": d["coords"].astype(np.float64), "pid": pid,
            "user": np.asarray(d["sequences"]).astype(str), "model": str(d["model"])}


def leak_mask(c, i_case, case_coord):
    """Rows usable for case `i_case`: not the photo itself, not the same uploader within 2 km."""
    same_user = c["user"] == c["user"][i_case]
    near = km(c["coords"], case_coord) <= 2.0
    keep = ~(same_user & near)
    keep[i_case] = False
    return keep


def row(name, errs, note=""):
    e = np.array([x for x in errs if x is not None]) * 1000
    if not len(e):
        return f"| {name} | – | – | – | – | {note} |"
    w = lambda m: f"{(e <= m).mean():.0%}"
    return f"| {name} | {w(200)} | {w(1000)} | {w(5000)} | {np.median(e) / 1000:.1f} km | {note} |"


def knn_errors(c, idx_cases, truths, k=10, radius_km=1.0, extra=None):
    """kNN (densest agreeing group) over Commons (plus `extra` gallery rows), leakage-controlled."""
    errs, confs = [], []
    for i, t in zip(idx_cases, truths):
        keep = leak_mask(c, i, t)
        emb, coords = c["emb"][keep], c["coords"][keep]
        if extra is not None:
            emb, coords = np.concatenate([emb, extra["emb"]]), np.concatenate([coords, extra["coords"]])
        q = c["emb"][i]
        p = RetrievalIndex(embeddings=emb, coords=coords).predict(q / (np.linalg.norm(q) + 1e-9), k=k,
                                                                  method="cluster", radius_km=radius_km)
        errs.append(float(km((p.lat, p.lon), t)))
        confs.append(p.confidence)
    return errs, confs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--commons-clip", required=True, help="Commons photos embedded with the area classifier's model")
    ap.add_argument("--commons-megaloc", help="Commons photos embedded with MegaLoc")
    ap.add_argument("--mapillary", help="Mapillary index embedded with the same model as --commons-clip")
    ap.add_argument("--geocell", help="The current area classifier")
    ap.add_argument("--commons-weight", type=int, default=5, help="Copies of each Commons photo when retraining")
    ap.add_argument("--out-geocell", help="Save an area classifier retrained on everything (Mapillary + Commons)")
    a = ap.parse_args()

    cases = json.load(open(a.cases))["cases"]
    clip = load(a.commons_clip)
    pos = {p: i for i, p in enumerate(clip["pid"])}
    found = [(pos[c["name"].split("-")[-1]], (c["lat"], c["lon"])) for c in cases if c["name"].split("-")[-1] in pos]
    idx = [i for i, _ in found]
    truths = [t for _, t in found]
    print(f"## Area guess on the Commons benchmark ({len(found)} of {len(cases)} cases found in the embeddings)\n")
    print(f"Model for the area classifier: `{clip['model']}`; {len(clip['emb'])} Commons photos"
          + (f", plus a Mapillary index" if a.mapillary else "") + ".\n")
    print("| method | within 200 m | within 1 km | within 5 km | median | note |\n|---|---|---|---|---|---|")
    print("| full first guess (Commons benchmark run, Dec 2026) | 4% | 13% | 38% | 8.2 km | for reference |")
    q = clip["emb"][idx]

    if a.geocell:
        g = GeoCellClassifier.load(a.geocell)
        pred, _ = g.predict(q)
        print(row("current area classifier (Mapillary only)", list(km(pred, np.array(truths)))))

    mp = None
    if a.mapillary:
        d = np.load(a.mapillary)
        mp = {"emb": d["embeddings"].astype(np.float32), "coords": d["coords"].astype(np.float64)}
        if mp["emb"].shape[1] != clip["emb"].shape[1]:
            print(f"\n(Mapillary index has {mp['emb'].shape[1]}-d embeddings, Commons {clip['emb'].shape[1]}-d: skipped)\n")
            mp = None

    e, conf_clip = knn_errors(clip, idx, truths)
    print(row("kNN over Commons (StreetCLIP)", e))
    if mp is not None:
        e2, _ = knn_errors(clip, idx, truths, extra=mp)
        print(row("kNN over Commons + Mapillary (StreetCLIP)", e2))
    if a.commons_megaloc:
        ml = load(a.commons_megaloc)
        mpos = {p: i for i, p in enumerate(ml["pid"])}
        sub = [(mpos[clip["pid"][i]], t) for i, t in found if clip["pid"][i] in mpos]
        em, _ = knn_errors(ml, [i for i, _ in sub], [t for _, t in sub])
        print(row("kNN over Commons (MegaLoc)", em, f"{len(sub)} cases"))

    # Area classifier retrained with Commons photos (weighted), 5 folds over the cases.
    folds = np.arange(len(found)) % 5
    errs_g = [None] * len(found)
    probs_best = [None] * len(found)
    for f in range(5):
        test = np.flatnonzero(folds == f)
        keep = np.ones(len(clip["emb"]), bool)
        for j in test:
            keep &= leak_mask(clip, idx[j], truths[j])
        X = np.concatenate([clip["emb"][keep]] * a.commons_weight + ([mp["emb"]] if mp is not None else []))
        C = np.concatenate([clip["coords"][keep]] * a.commons_weight + ([mp["coords"]] if mp is not None else []))
        g2 = GeoCellClassifier(cell_deg=0.01).fit(X, C)
        pred, conf = g2.predict(q[test])
        for j, p_, c_ in zip(test, pred, conf):
            errs_g[j] = float(km(p_, truths[j]))
            probs_best[j] = float(c_)
    print(row(f"area classifier retrained, Mapillary + Commons x{a.commons_weight}", errs_g, "5-fold"))

    # Ensemble: trust the Commons kNN when its neighbours agree, else the retrained classifier.
    for thr in (0.3, 0.5):
        ens = [k_ if c_ >= thr else g_ for k_, c_, g_ in zip(e, conf_clip, errs_g)]
        print(row(f"Commons kNN if agreement >= {thr}, else retrained classifier", ens))

    if a.out_geocell:
        X = np.concatenate([clip["emb"]] * a.commons_weight + ([mp["emb"]] if mp is not None else []))
        C = np.concatenate([clip["coords"]] * a.commons_weight + ([mp["coords"]] if mp is not None else []))
        GeoCellClassifier(cell_deg=0.01).fit(X, C).save(a.out_geocell, model=clip["model"])
        print(f"\nSaved the retrained classifier (all data) to `{a.out_geocell}`.")


if __name__ == "__main__":
    main()
