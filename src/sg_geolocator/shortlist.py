"""How far to trust a guess, and where else to look.

A single point with a percentage misleads: on the Commons benchmark (55 estate and skyline
views, Dec 2026) the area guess was equally wrong at 10% and at 50% "confidence", while an
exact-spot match at 55% was usually right. So the stage that answered decides how a guess is
described, and guesses that are not reliable come with a shortlist of distinct areas.
"""

from __future__ import annotations

from collections import Counter

from .geo import Prediction, nearest_landmark

AREAS = 5
TRUSTED_AREA_M = 2000.0  # refining a given or reliable area: block numbers and signs further away are misreads
AREA_SEP_M = 1000.0  # one entry per neighbourhood; closer ones only repeat each other

# Counts are from benchmarks/runs/commons-island-20261213-1640-commonsplaces.jsonl.
RELIABILITY = {
    "exif": ("exact", "GPS stored in the photo"),
    "given": ("given", "area given by you"),
    "text": ("good", "read from a sign; wrong if the sign was misread or is far from the camera"),
    "text+skyline": ("good", "read from a sign, then matched to the skyline"),
    "place-match": ("good", "matches reference photos of one spot (test photos: 5 of 7 within 1 km, all within 2 km)"),
    "landmark": ("low", "position of the landmark in view, not of the camera (test photos: 0 of 9 within 1 km)"),
    "map-match": ("low", "from how the scene looks (test photos: 4 of 38 within 1 km); see the other areas"),
}
_LOW = ("low", "from how the scene looks; see the other areas")


def reliability(source: str) -> tuple[str, str]:
    """(level, reason) for the stage that produced a guess: exact, given, good or low."""
    return RELIABILITY.get(source, _LOW)


def pick_areas(cands, n: int = AREAS, sep_m: float = AREA_SEP_M) -> list:
    """The `n` likeliest candidates that are at least `sep_m` apart. By the first stage's prior
    only: ranking by building edges or skyline did no better (see islandsearch)."""
    from .islandsearch import _dist_m

    out = []
    for c in sorted(cands, key=lambda c: -c.prior):
        if all(_dist_m((c.lat, c.lon), (o.lat, o.lon)) >= sep_m for o in out):
            out.append(c)
            if len(out) == n:
                break
    return out


def area_name(lat: float, lon: float, buildings=None) -> str:
    """The commonest street among the addressed buildings around, else the nearest landmark."""
    if buildings is not None and buildings.labels:
        for radius in (300.0, 700.0):
            streets = Counter()
            for i in buildings.addressed_near(lat, lon, radius):
                parts = buildings.labels[i].split(" ", 2)  # "Blk 221 Bishan Street 23"
                if len(parts) == 3 and parts[0] == "Blk":
                    streets[parts[2]] += 1
            if streets:
                return min(streets, key=lambda s: (-streets[s], s))
    name, km = nearest_landmark(lat, lon)
    return f"near {name}" if km < 1 else f"{km:.0f} km from {name}"


def shortlist(path, geo, first: Prediction | None, n: int = AREAS) -> list[dict]:
    """Likely areas for a photo, best first. `geo` is a loaded pipeline.Geolocator."""
    from .islandsearch import first_stage

    return [{"rank": i, "name": area_name(c.lat, c.lon, geo._buildings), "lat": round(c.lat, 6), "lon": round(c.lon, 6),
             "map": f"https://www.google.com/maps?q={c.lat:.6f},{c.lon:.6f}"}
            for i, c in enumerate(pick_areas(first_stage(path, geo, first), n), 1)]
