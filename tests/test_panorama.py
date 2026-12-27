import json

import numpy as np
import pytest

from sg_geolocator import cli, panorama, plan2d
from sg_geolocator.raster import Plan, PlanRaster
from sg_geolocator.skyline import Buildings

LAT, LON = 1.35, 103.85


def _plan():
    c = plan2d.to_xy(LAT, LON)
    rng = np.random.default_rng(3)
    items = []
    for x, y in rng.uniform(-400, 400, (22, 2)):
        if np.hypot(x, y) < 60 or np.hypot(x - 120, y - 80) < 50:
            continue
        w, h = rng.uniform(15, 45, 2)
        ring = [(x - w, y - h), (x + w, y - h), (x + w, y + h), (x - w, y + h), (x - w, y - h)]
        items.append({"pts": [plan2d.to_latlon(c + p) for p in ring], "height": str(int(rng.uniform(15, 90)))})
    return Plan({"buildings": items, "water": [], "green": []}), c


def test_heading_recovered_from_a_drawn_view():
    plan, c = _plan()
    pr = PlanRaster(plan.near(LAT, LON, 1500), LAT, LON, 1500)
    lab = pr.render(c, 1.6, 120.0, 65.0, 0.6, 64, 48)
    t = panorama.Templates(lab)
    s = t.score(panorama.panorama(pr, c))
    e, v, h = np.unravel_index(s.argmax(), s.shape)
    assert s.max() > 0.85 and abs((h * panorama.AZ_STEP - 120 + 180) % 360 - 180) <= 6


def test_nudge_moves_towards_the_true_spot():
    plan, c = _plan()
    true = c + (120, 80)
    lab = PlanRaster(plan.near(LAT, LON, 1500), LAT, LON, 1500).render(true, 1.6, 200.0, 65.0, 0.6, 64, 48)
    r = panorama.nudge(plan, None, lab, LAT, LON, radius_m=200, workers=2)
    assert np.hypot(*(plan2d.to_xy(r["lat"], r["lon"]) - true)) < np.hypot(120, 80)


def test_nearest_blocks_orders_by_distance():
    pts = np.array([[1.3578, 103.849], [1.38, 103.77]])
    b = Buildings(pts, np.full(2, 30.0), np.arange(2), ["Blk 221 Bishan Street 23", "Blk 221 Pending Road"])
    got = plan2d.nearest_blocks(b, "221", 1.36, 103.85)
    assert [g["block"] for g in got] == ["Blk 221 Bishan Street 23", "Blk 221 Pending Road"]


@pytest.mark.parametrize("extra,block,want", [(["--hints-only"], None, 0), (["--within", "2000"], "221=0.5", 1)])
def test_resect_auto_uses_only_what_it_can_trust(monkeypatch, capsys, tmp_path, extra, block, want):
    from PIL import Image

    pts = np.array([[1.3578, 103.849], [1.38, 103.77]])
    b = Buildings(pts, np.full(2, 30.0), np.arange(2), ["Blk 221 Bishan Street 23", "Blk 221 Pending Road"])
    monkeypatch.setattr(cli, "_buildings", lambda p: b)
    monkeypatch.setattr(cli, "_auto_hints", lambda args, *_: setattr(args, "block", block))
    Image.new("RGB", (64, 48)).save(tmp_path / "p.jpg")
    assert cli.main(["resect", str(tmp_path / "p.jpg"), "--buildings", "b", "--auto", "--near", "1.358,103.849", *extra]) == 0
    spots = json.loads(capsys.readouterr().out)["spots"]
    assert len(spots) == want
    if want:
        assert spots[0]["block"] == "Blk 221 Bishan Street 23"  # not the one across the island
