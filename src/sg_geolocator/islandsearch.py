"""Island-wide search: don't trust a single first guess.

With no readable clue, the first guess (area classifier + map features, or a place-index
match) is usually several kilometres off, and the plan-view search only looks a few hundred
metres around it, so the photo is lost. Here the first stage proposes many distinct areas
instead of one:

- the best ~450 m blocks of the map matcher's island-wide score (what the scene looks like:
  HDB era, school, park, rail, water...),
- the places of the photo's nearest neighbours in the dense place index, even when they
  don't agree well enough to be an answer on their own,

then cheap checks drop areas that can't show what the photo shows (lots of water but no
mapped water nearby, a rail viaduct but no elevated track nearby, ...), and every remaining
area gets a coarse plan-view search: how much better than a typical spot there the best
spot lines up with the photo's vertical edges. Areas are ranked by that margin plus a
little of the first stage's own score; every component is returned so the weighting can be
tuned on the benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .plan2d import to_xy

BLOCK_DEG = 0.004  # ~450 m: one map-matcher candidate per block
MIN_SEP_M = 400.0  # candidates closer than this are merged
# Commons benchmark (55 geotagged estate/skyline views, Dec 2026): the true place is among the
# candidate areas (within 500 m) for 55% of photos, but neither the edge margin nor the
# skyline fit picks it out: ranked by edges alone it came first for 0%, by the first stage's
# prior alone for 9%, and every mix did no better than the prior. So the prior dominates
# here and the geometric scores only break near-ties; picking the area needs a clue about
# what the scene is (signs, a landmark, a person's or a vision model's area hint).
PRIOR_WEIGHT = 0.2


@dataclass
class Candidate:
    lat: float
    lon: float
    prior: float  # probability mass the first stage gives this area (0-1)
    source: str
    checks: list[str] = field(default_factory=list)
    edge: float | None = None
    typical: float | None = None
    sky: float | None = None  # best skyline error in the area (degrees; lower is better)
    spot: dict | None = None

    @property
    def margin(self) -> float | None:
        return None if self.edge is None else self.edge - self.typical

    def score(self, prior_weight: float = PRIOR_WEIGHT) -> float:
        return (self.margin if self.margin is not None else -1.0) + prior_weight * float(np.log(self.prior + 1e-6))

    def as_dict(self, prior_weight: float = PRIOR_WEIGHT) -> dict:
        d = {"lat": round(self.lat, 6), "lon": round(self.lon, 6), "prior": round(self.prior, 5), "source": self.source,
             "edge": self.edge, "typical": self.typical, "sky": self.sky, "score": round(self.score(prior_weight), 4)}
        if self.spot:
            d["spot"] = self.spot
        if self.checks:
            d["checks"] = self.checks
        return d


def _dist_m(a, b) -> float:
    return float(np.hypot(*(to_xy(*a) - to_xy(*b))))


def map_candidates(score: np.ndarray, cells, n: int = 40, block_deg: float = BLOCK_DEG) -> list[Candidate]:
    """The best cell of each of the `n` best blocks of the map matcher's score (one score per
    land cell); prior = posterior mass of the block's cells."""
    from .mapmatch import STEP, MapGrid, spread_candidates

    r, c, _ = cells
    post = np.exp(score - score.max())
    post /= post.sum()
    per = max(1, int(round(block_deg / STEP)))
    block = (r // per) * 100_000 + c // per
    uniq, inv = np.unique(block, return_inverse=True)
    sums = np.bincount(inv, weights=post)
    mass = dict(zip(uniq.tolist(), sums.tolist()))
    top = spread_candidates(score, r, c, n, block_deg)
    lat, lon = MapGrid.centre(r[top], c[top])
    return [Candidate(float(a), float(b), float(mass[int(block[t])]), "map") for a, b, t in zip(lat, lon, top)]


def place_candidates(sims: np.ndarray, coords: np.ndarray, n: int = 20, k: int = 300, temperature: float = 0.05,
                     radius_m: float = MIN_SEP_M) -> list[Candidate]:
    """Groups of the photo's `k` nearest place-index neighbours (greedily, `radius_m` wide),
    best `n` by summed weight; prior = that weight."""
    k = min(k, len(sims))
    if k == 0:
        return []
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    w = np.exp((sims[top] - sims[top].max()) / temperature)
    w /= w.sum()
    xy = to_xy(coords[top, 0], coords[top, 1])
    used = np.zeros(k, bool)
    out = []
    for i in range(k):
        if used[i]:
            continue
        near = (~used) & (np.hypot(*(xy - xy[i]).T) <= radius_m)
        used |= near
        cw = w[near]
        lat, lon = (coords[top[near]] * cw[:, None]).sum(0) / cw.sum()
        out.append(Candidate(float(lat), float(lon), float(cw.sum()), "place"))
    return sorted(out, key=lambda c: -c.prior)[:n]


def merge(cands: list[Candidate], min_sep_m: float = MIN_SEP_M) -> list[Candidate]:
    """One candidate per area: a later one within `min_sep_m` of a kept one adds its prior."""
    kept: list[Candidate] = []
    for c in sorted(cands, key=lambda c: -c.prior):
        hit = next((k for k in kept if _dist_m((k.lat, k.lon), (c.lat, c.lon)) < min_sep_m), None)
        if hit is None:
            kept.append(Candidate(c.lat, c.lon, c.prior, c.source))
        else:
            hit.prior += c.prior
            if c.source not in hit.source.split("+"):
                hit.source += "+" + c.source
    return kept


def scene_checks(cands: list[Candidate], comp: dict, plan=None, transit=None, rail_share: float = 0.0,
                 radius_m: float = 400.0) -> list[Candidate]:
    """Drop areas that can't show what the photo shows."""
    out = []
    for c in cands:
        why = []
        if plan is not None and comp.get("water", 0) >= 0.08 and not plan.has("water", c.lat, c.lon, radius_m):
            why.append("water in view, none mapped nearby")
        if plan is not None and comp.get("green", 0) >= 0.3 and not plan.has("green", c.lat, c.lon, radius_m):
            why.append("mostly greenery, no park/wood mapped nearby")
        if transit is not None and rail_share >= 0.05:
            from .plan2d import elevated_tracks_near

            if not elevated_tracks_near(transit, c.lat, c.lon, radius_m):
                why.append("rail viaduct in view, no elevated track nearby")
        c.checks = why
        if not why:
            out.append(c)
    return out


_JOB: dict = {}


def _sky_cost(buildings, lat, lon, az, el, radius_m: float, step_m: float = 75.0) -> float | None:
    """Best skyline error (degrees) over a coarse grid of spots in the area."""
    from .skyline import _best_cost

    k = int(radius_m // step_m)
    best = None
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            if (i * i + j * j) * step_m * step_m > radius_m * radius_m:
                continue
            la = lat + i * step_m / 111_000.0
            lo = lon + j * step_m / (111_000.0 * np.cos(np.radians(1.35)))
            c = _best_cost(buildings, la, lo, az, el)
            if c is not None and (best is None or c < best):
                best = c
    return best


def _score_one(c: Candidate):
    from .plan2d import resect

    j = _JOB
    try:
        r = resect(j["buildings"], j["edges"], c.lat, c.lon, j["radius"], None, j["hfovs"], j["step"],
                   min_height=j["min_height"], top=1)
    except Exception:  # an area with no tall buildings at all
        r = []
    sky = _sky_cost(j["buildings"], c.lat, c.lon, *j["sky"], j["radius"]) if j.get("sky") is not None else None
    return (r[0] if r else None), sky


def score_candidates(buildings, edges, cands: list[Candidate], hfovs, radius_m: float = 300.0, step_m: float = 25.0,
                     min_height: float = 20.0, sky=None, workers: int | None = None) -> None:
    """Coarse plan-view search in every area (in parallel); fills edge / typical / spot, and
    the skyline error when `sky` (photo skyline: azimuths, elevations) is given."""
    import multiprocessing as mp
    import os

    _JOB.update(buildings=buildings, edges=np.asarray(edges, float), hfovs=list(hfovs), radius=radius_m,
                step=step_m, min_height=min_height, sky=sky)
    with mp.get_context("fork").Pool(workers or os.cpu_count() or 1) as pool:
        results = pool.map(_score_one, cands, chunksize=1)
    for c, (r, sky_cost) in zip(cands, results):
        c.sky = None if sky_cost is None else round(float(sky_cost), 3)
        if r is not None:
            c.edge, c.typical = float(r["edge_match"]), float(r["typical_score"])
            c.spot = {k: r[k] for k in ("lat", "lon", "heading", "hfov")}


def rank(cands: list[Candidate], prior_weight: float = PRIOR_WEIGHT) -> list[Candidate]:
    return sorted(cands, key=lambda c: -c.score(prior_weight))


def truth_report(ranked: list[Candidate], truth: tuple[float, float], near_m: float = 500.0) -> dict:
    """Where the true place sits among the ranked areas (for the benchmark)."""
    d = [_dist_m((c.lat, c.lon), truth) for c in ranked]
    hit = next((i + 1 for i, x in enumerate(d) if x <= near_m), None)
    best = ranked[0] if ranked else None
    top_err = _dist_m((best.spot["lat"], best.spot["lon"]) if best and best.spot else (best.lat, best.lon), truth) \
        if best else None
    return {"rank_within_%dm" % near_m: hit, "nearest_candidate_m": round(min(d), 1) if d else None,
            "top1_error_m": None if top_err is None else round(top_err, 1)}


def first_stage(path, geo, first=None, n_map: int = 40, n_place: int = 20) -> list[Candidate]:
    """Every distinct area the loaded Geolocator considers possible, its own answer included."""
    cands = []
    if geo._map is not None and geo._geocell is not None:
        emb = geo.scene_embedding(path)
        cands += map_candidates(geo._map.scores(emb[None, :], geo._geocell)[0], geo._map.cells, n_map)
    if geo._places is not None:
        cands += place_candidates(geo._places.embeddings @ geo.place_embedding(path), geo._places.coords, n_place)
    if first is not None:  # the pipeline's own answer (text clues, landmark, ...) is always a candidate
        cands.append(Candidate(first.lat, first.lon, max(float(first.confidence), 1e-3), "first:" + first.source))
    return merge(cands)


def island_search(path, geo, buildings, plan=None, transit=None, truth=None, n_map: int = 40, n_place: int = 20,
                  radius_m: float = 300.0, step_m: float = 25.0, refine_top: int = 3, workers: int | None = None,
                  log=None) -> dict:
    """The whole search for one photo. `geo` is a loaded pipeline.Geolocator (map matcher,
    area classifier and place index); `truth` (lat, lon) adds a report for the benchmark."""
    from PIL import Image

    from . import plan2d, raster, scene
    from .skyline import _exif_hfov

    say = log or (lambda *_: None)
    geo._load_models()
    first = geo.predict(path)
    cands = first_stage(path, geo, first, n_map, n_place)
    seg = scene.Segmenter.shared()
    labels = seg.labels(path, width=64)
    comp = raster.composition(labels)
    rail = scene.rail_share(seg.class_shares(path))
    kept = scene_checks(cands, comp, plan, transit, rail)
    say(f"  {len(cands)} candidate areas, {len(kept)} pass the scene checks ({comp}, rail {rail:.0%})")
    edges = plan2d.photo_edges(path)
    hfov = _exif_hfov(Image.open(path))
    hfovs = [hfov] if hfov else [50.0, 65.0, 80.0]
    out = {"image": str(path), "photo_edges": len(edges), "candidates_total": len(cands), "candidates_kept": len(kept)}
    if first is not None:
        out["first"] = {"lat": round(first.lat, 6), "lon": round(first.lon, 6), "source": first.source,
                        "confidence": round(float(first.confidence), 3)}
    if len(edges) < 4:  # too few vertical edges for the plan view to say anything
        ranked = sorted(kept, key=lambda c: -c.prior)
        out["note"] = "too few vertical edges; ranked by the first stage only"
    else:
        from .skyline import photo_skyline

        score_candidates(buildings, edges, kept, hfovs, radius_m, step_m, sky=photo_skyline(path, hfov), workers=workers)
        ranked = rank(kept)
        for c in ranked[:refine_top]:  # finer search around the leading areas
            if c.spot:
                r = plan2d.resect(buildings, edges, c.spot["lat"], c.spot["lon"], 120.0, None, hfovs, 8.0, top=1)
                if r and r[0]["edge_match"] > c.edge:
                    c.edge = float(r[0]["edge_match"])
                    c.spot = {k: r[0][k] for k in ("lat", "lon", "heading", "hfov")}
        ranked = rank(ranked)
    out["ranked"] = [c.as_dict() for c in ranked[:15]]
    out["dropped"] = [c.as_dict() for c in cands if c.checks][:15]
    if ranked:
        best = ranked[0]
        loc = best.spot or {"lat": best.lat, "lon": best.lon}
        out["answer"] = {"lat": loc["lat"], "lon": loc["lon"], "heading": loc.get("heading"),
                         "map": f"https://www.google.com/maps?q={loc['lat']},{loc['lon']}"}
    if truth is not None:
        out["truth"] = {"lat": truth[0], "lon": truth[1]}
        out["report"] = truth_report(ranked, truth)
        if first is not None:
            out["report"]["first_error_m"] = round(_dist_m((first.lat, first.lon), truth), 1)
        out["report"]["truth_among_candidates_m"] = round(min(_dist_m((c.lat, c.lon), truth) for c in cands), 1) \
            if cands else None
        out["all_candidates"] = [c.as_dict() for c in cands]  # with checks/edges, for re-weighting offline
    return out
