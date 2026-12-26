"""Summarise an island-search benchmark (JSON lines from `sg-geolocate island-search --cases`)
as Markdown: first guess vs island search, and how the ranking would do with other weights
on the first stage's prior (from the saved components, no re-run needed)."""

import json
import math
import sys

from sg_geolocator.islandsearch import Candidate
from sg_geolocator.shortlist import pick_areas

M = 111_000.0


def dist(a, b):
    return math.hypot((a[0] - b[0]) * M, (a[1] - b[1]) * M * math.cos(math.radians(1.35)))


def stats(errs):
    errs = sorted(e for e in errs if e is not None)
    if not errs:
        return "–"
    within = lambda m: f"{sum(e <= m for e in errs) / len(errs):.0%}"
    return f"{within(200)} | {within(1000)} | {within(5000)} | {errs[len(errs) // 2] / 1000:.1f} km"


def reweighted(rows, w):
    errs, ranks = [], []
    for r in rows:
        t = (r["truth"]["lat"], r["truth"]["lon"])
        cands = [c for c in r.get("all_candidates", []) if not c.get("checks")]
        if not cands:
            continue
        lp = lambda c: math.log(c["prior"] + 1e-6)
        if w is None:  # first stage only
            key = lambda c: c["prior"]
        else:
            key = lambda c: (c["edge"] - c["typical"] if c.get("edge") is not None else -1.0) + w * lp(c)
        ranked = sorted(cands, key=key, reverse=True)
        best = ranked[0].get("spot") or ranked[0]
        errs.append(dist((best["lat"], best["lon"]), t))
        ranks.append(next((i + 1 for i, c in enumerate(ranked) if dist((c["lat"], c["lon"]), t) <= 500), None))
    return errs, ranks


def _z(vals):
    ok = [v for v in vals if v is not None]
    if len(ok) < 2:
        return [0.0 if v is not None else -3.0 for v in vals]
    m = sum(ok) / len(ok)
    sd = (sum((v - m) ** 2 for v in ok) / len(ok)) ** 0.5 or 1.0
    return [(v - m) / sd if v is not None else -3.0 for v in vals]


def combined(rows, a_edge, b_sky, w_prior):
    """Rank each photo's areas by a mix of standardised signals: edge margin, skyline fit
    (lower error = better), log prior of the first stage."""
    errs, ranks = [], []
    for r in rows:
        t = (r["truth"]["lat"], r["truth"]["lon"])
        cands = [c for c in r.get("all_candidates", []) if not c.get("checks")]
        if not cands:
            continue
        ze = _z([c["edge"] - c["typical"] if c.get("edge") is not None else None for c in cands])
        zs = _z([-c["sky"] if c.get("sky") is not None else None for c in cands])
        zp = _z([math.log(c["prior"] + 1e-6) for c in cands])
        sc = [a_edge * e + b_sky * k + w_prior * q for e, k, q in zip(ze, zs, zp)]
        ranked = [c for _, c in sorted(zip(sc, cands), key=lambda x: -x[0])]
        best = ranked[0].get("spot") or ranked[0]
        errs.append(dist((best["lat"], best["lon"]), t))
        ranks.append(next((i + 1 for i, c in enumerate(ranked) if dist((c["lat"], c["lon"]), t) <= 500), None))
    return errs, ranks


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    ok = [r for r in rows if "report" in r]
    bad = [r for r in rows if "error" in r]
    print(f"## Island-wide search on {len(ok)} Commons photos" + (f" ({len(bad)} failed)" if bad else ""))
    print("\n| method | within 200 m | within 1 km | within 5 km | median |\n|---|---|---|---|---|")
    print(f"| pipeline first guess | {stats([r['report'].get('first_error_m') for r in ok])} |")
    print(f"| island search (top 1) | {stats([r['report'].get('top1_error_m') for r in ok])} |")
    cov = [r["report"].get("truth_among_candidates_m") for r in ok]
    ranks = [r["report"].get("rank_within_500m") for r in ok]
    n = max(1, len(ok))
    print(f"\nTrue place among the candidate areas (within 500 m): {sum(c is not None and c <= 500 for c in cov) / n:.0%}; "
          f"ranked 1st {sum(k == 1 for k in ranks if k) / n:.0%}, top 3 {sum(k <= 3 for k in ranks if k) / n:.0%}, "
          f"top 10 {sum(k <= 10 for k in ranks if k) / n:.0%}. Median time {sorted(r['seconds'] for r in rows)[len(rows) // 2]} s.")
    print("\n### Shortlist (what `predict` offers: likeliest areas at least 1 km apart)\n\n"
          "| areas shown | one within 500 m | within 1 km | within 2 km |\n|---|---|---|---|")
    lists = [pick_areas([Candidate(c["lat"], c["lon"], c["prior"], c["source"]) for c in r.get("all_candidates", [])], 10)
             for r in ok]
    for k in (1, 3, 5, 10):
        hit = [min([dist((c.lat, c.lon), (r["truth"]["lat"], r["truth"]["lon"])) for c in l[:k]], default=1e9)
               for l, r in zip(lists, ok)]
        print(f"| {k} | " + " | ".join(f"{sum(h <= m for h in hit) / n:.0%}" for m in (500, 1000, 2000)) + " |")
    print("\n### Prior weight (re-ranked offline)\n\n| weight | within 200 m | within 1 km | within 5 km | median | true area 1st |\n|---|---|---|---|---|---|")
    for w in (None, 0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        errs, rk = reweighted(ok, w)
        first = f"{sum(k == 1 for k in rk if k) / max(1, len(rk)):.0%}"
        print(f"| {'prior only' if w is None else w} | {stats(errs)} | {first} |")
    print("\n### Signal mix (standardised within each photo; few photos, so treat small differences as noise)\n\n"
          "| edges | skyline | prior | within 200 m | within 1 km | within 5 km | median | true area 1st | true area top 3 |\n"
          "|---|---|---|---|---|---|---|---|---|")
    for a, b_, w in ((0, 0, 1), (1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1), (1, 1, 2), (1, 1, 0.5)):
        errs, rk = combined(ok, a, b_, w)
        nn = max(1, len(rk))
        print(f"| {a} | {b_} | {w} | {stats(errs)} | {sum(k == 1 for k in rk if k) / nn:.0%} | "
              f"{sum(k <= 3 for k in rk if k) / nn:.0%} |")
    if bad:
        print("\nFailures: " + "; ".join(f"{r.get('name')}: {r['error'][:80]}" for r in bad[:5]))


if __name__ == "__main__":
    main(sys.argv[1])
