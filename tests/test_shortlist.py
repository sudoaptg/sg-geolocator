import json

import numpy as np
import pytest

from sg_geolocator import cli
from sg_geolocator import shortlist as S
from sg_geolocator.geo import Prediction
from sg_geolocator.islandsearch import Candidate
from sg_geolocator.skyline import Buildings


def test_pick_areas_best_first_and_apart():
    c = [Candidate(1.30, 103.80, 0.2, "map"), Candidate(1.305, 103.80, 0.3, "map"),  # 555 m apart: one neighbourhood
         Candidate(1.35, 103.85, 0.1, "place"), Candidate(1.40, 103.90, 0.05, "map")]
    got = S.pick_areas(c, n=2)
    assert [(x.lat, x.prior) for x in got] == [(1.305, 0.3), (1.35, 0.1)]


def test_area_name_uses_commonest_street_then_landmark():
    pts = np.array([[1.3578, 103.849], [1.3579, 103.8491], [1.358, 103.849]])
    b = Buildings(pts, np.full(3, 30.0), np.arange(3), ["Blk 221 Bishan Street 23", "Blk 222 Bishan Street 23", "Blk 9 Other Road"])
    assert S.area_name(1.3578, 103.849, b) == "Bishan Street 23"
    assert "Marina Bay Sands" in S.area_name(1.2834, 103.8607, b)  # no address nearby


def test_reliability_depends_on_stage():
    assert S.reliability("place-match")[0] == "good"
    assert S.reliability("map-match")[0] == S.reliability("landmark")[0] == S.reliability("geocell")[0] == "low"


@pytest.mark.parametrize("source,listed", [("map-match", True), ("place-match", False)])
def test_predict_lists_areas_only_when_unreliable(monkeypatch, capsys, source, listed):
    from sg_geolocator.pipeline import Geolocator

    monkeypatch.setattr(Geolocator, "predict", lambda self, p: Prediction(1.3, 103.8, 0.5, source))
    assert cli.main(["predict", "x.jpg"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert ("areas" in out) == listed
    if listed:
        assert out["areas"][0]["lat"] == 1.3


def test_predict_near_skips_the_guess(monkeypatch, capsys):
    from sg_geolocator.pipeline import Geolocator

    monkeypatch.setattr(Geolocator, "predict", lambda self, p: pytest.fail("should not guess"))
    assert cli.main(["predict", "x.jpg", "--near", "1.3578,103.849"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["lat"], out["reliability"]) == (1.3578, "given") and "areas" not in out
    for bad in ("Bishan", "1.3", "51.5,0.1"):
        with pytest.raises(SystemExit):
            cli.main(["predict", "x.jpg", "--near", bad])


def test_trusted_area_limits_block_numbers():
    from sg_geolocator.plan2d import block_candidates

    pts = np.array([[1.3578, 103.849], [1.38, 103.77]])
    b = Buildings(pts, np.full(2, 30.0), np.arange(2), ["Blk 221 Bishan Street 23", "Blk 221 Pending Road"])
    assert block_candidates(b, "221") == [0, 1]
    assert block_candidates(b.addressed_within(1.3578, 103.849, 2000), "221") == [0]
    assert len([x for x in b.labels if x]) == 2  # the shared original is untouched


@pytest.mark.parametrize("source,limited", [("given", True), ("place-match", True), ("map-match", False), ("landmark", False)])
def test_refine_stays_in_a_trusted_area(monkeypatch, source, limited):
    from argparse import Namespace

    seen = []
    monkeypatch.setattr(cli, "main", lambda argv: seen.extend(argv))
    cli._refine_with_resect("x.jpg", Prediction(1.3, 103.8, 0.5, source), Namespace(buildings="b", plan=None, transit=None))
    assert ("--within" in seen) == limited
    assert ("--hints-only" in seen) == (source != "given")
