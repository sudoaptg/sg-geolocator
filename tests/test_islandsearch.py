import numpy as np

from sg_geolocator import islandsearch as I
from sg_geolocator.mapmatch import BOUNDS, STEP


def test_map_candidates_one_per_block_with_mass():
    # 3 x 3 km of land cells; the score peaks in two separate places
    r, c = np.meshgrid(np.arange(500, 560), np.arange(400, 460), indexing="ij")
    r, c = r.ravel(), c.ravel()
    score = np.zeros(len(r))
    score[(r == 510) & (c == 410)] = 8.0
    score[(r == 550) & (c == 450)] = 6.0
    cands = I.map_candidates(score, (r, c, None), n=5)
    assert len(cands) == 5
    top = cands[:2] if cands[0].prior >= cands[1].prior else cands[1::-1]
    lats = sorted(round((x.lat - BOUNDS[0]) / STEP - 0.5) for x in cands)
    assert 510 in lats and 550 in lats
    assert sum(x.prior for x in cands) <= 1.0 + 1e-9


def test_place_candidates_group_neighbours():
    coords = np.array([[1.30, 103.80], [1.3001, 103.8001], [1.3002, 103.8], [1.40, 103.90], [1.25, 103.70]])
    sims = np.array([0.9, 0.88, 0.87, 0.89, 0.2])
    cands = I.place_candidates(sims, coords, n=3, k=5)
    assert len(cands) == 3
    assert abs(cands[0].lat - 1.3001) < 2e-4  # the three agreeing neighbours win
    assert cands[0].prior > cands[1].prior


def test_merge_and_scene_checks():
    a = I.Candidate(1.30, 103.80, 0.3, "map")
    b = I.Candidate(1.3005, 103.8005, 0.2, "place")  # ~80 m away: same area
    c = I.Candidate(1.35, 103.85, 0.1, "map")
    m = I.merge([a, b, c])
    assert len(m) == 2 and abs(m[0].prior - 0.5) < 1e-9 and m[0].source == "map+place"

    class FakePlan:
        def has(self, kind, lat, lon, radius):
            return kind == "water" and lat > 1.32

    kept = I.scene_checks(m, {"water": 0.3, "green": 0.1}, FakePlan())
    assert [round(k.lat, 2) for k in kept] == [1.35]
    assert m[0].checks == ["water in view, none mapped nearby"]


def test_ranking_prefers_edge_margin_then_prior_and_reports_truth():
    a = I.Candidate(1.30, 103.80, 0.6, "map", edge=0.70, typical=0.60)
    b = I.Candidate(1.35, 103.85, 0.1, "map", edge=0.80, typical=0.55)
    a.spot = {"lat": 1.30, "lon": 103.80, "heading": 0, "hfov": 60}
    b.spot = {"lat": 1.3501, "lon": 103.85, "heading": 0, "hfov": 60}
    ranked = I.rank([a, b], prior_weight=0.02)
    assert ranked[0] is b  # with a light prior weight, the 0.25 margin beats 0.10
    assert I.rank([a, b])[0] is a  # the default follows the first stage (see PRIOR_WEIGHT)
    rep = I.truth_report(ranked, (1.30, 103.8002))
    assert rep["rank_within_500m"] == 2 and rep["top1_error_m"] > 5000


def test_commons_benchmark_selection():
    from sg_geolocator import commons

    found = {1: {"title": "File:View from HDB block in Bishan.jpg", "lat": 1.35, "lon": 103.85},
             2: {"title": "File:Chicken rice dish.jpg", "lat": 1.30, "lon": 103.85},
             3: {"title": "File:Tampines skyline view.jpg", "lat": 1.353, "lon": 103.94},
             4: {"title": "File:HDB block interior lobby.jpg", "lat": 1.36, "lon": 103.85}}
    assert commons.benchmark_candidates(found) == [1, 3]
    recs = [{"name": str(i), "lat": 1.30 + (i % 3) * 0.002, "lon": 103.80} for i in range(9)]  # all in one 1 km cell
    assert len(commons.spread(recs, 5)) == 1


def test_add_photos_holds_out_benchmark_neighbours(tmp_path):
    import numpy as np

    from sg_geolocator.retrieval import RetrievalIndex, add_photos

    rng = np.random.default_rng(0)
    comps = np.linalg.qr(rng.normal(size=(16, 4)))[0].astype(np.float32)
    np.savez(tmp_path / "a.npz", embeddings=rng.normal(size=(3, 4)).astype(np.float16), coords=np.zeros((3, 2)),
             sequences=np.array(["s"] * 3), paths=np.array(["m1", "m2", "m3"]), model="x",
             pca_mean=np.zeros(16, np.float32), pca_components=comps)
    np.savez(tmp_path / "b.npz", embeddings=rng.normal(size=(4, 16)).astype(np.float16),
             coords=np.array([[1.30, 103.8], [1.301, 103.8], [1.40, 103.9], [1.30, 103.8]]),
             sequences=np.array(["u1", "u1", "u1", "u2"]), paths=np.array(["commons:1", "commons:2", "commons:3", "commons:4"]),
             model="x")
    cases = [{"name": "commons-1", "lat": 1.30, "lon": 103.8}]
    n = add_photos(tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "c.npz", cases=cases, log=lambda *_: None)
    assert n == 2  # the case photo and the same uploader's photo 110 m away are held out
    idx = RetrievalIndex(tmp_path / "c.npz")
    assert idx.embeddings.shape == (5, 4) and idx.pca is not None
    assert list(np.load(tmp_path / "c.npz")["paths"][-2:]) == ["commons:3", "commons:4"]
