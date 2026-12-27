"""Search an area by panorama: from every spot the map is drawn once, all the way round, and
the labelled photo is slid along it. Every heading is scored together (circular correlation),
for each lens angle, eye height and horizon row, so nothing is skipped in a coarse first pass.

Scored on 60 photos with known positions, starting up to 400 m off (scripts/local_rank_eval.py,
Dec 2026): vertical edges can't tell the true spot from others nearby (no better than chance), and
water and greenery only blur the one signal that works, the shape of sky against buildings. That
signal is weak too: on its own it is worse than not moving at all, so it only nudges the start
point (`nudge`), which doubles the share of photos within 200 m from 18% to 35%.
"""

from __future__ import annotations

import numpy as np

from .plan2d import to_latlon, to_xy, x_from_angle
from .raster import _SAMPLES, PlanRaster
from .scene import BUILDING, GREEN, GROUND, OTHER, SKY

AZ_STEP = 2.0
EL = np.arange(-40.0, 60.1, 2.0)
KINDS = (SKY, BUILDING)
EYES = (1.6, 6.0, 15.0, 30.0, 50.0)
HFOVS = (50.0, 65.0, 80.0)
HORIZONS = tuple(np.arange(0.3, 0.81, 0.1))
NEAR_TREES_M = 30.0  # mapped greenery is mostly lawn: it hides nothing right next to the camera


def _bins() -> int:
    return int(round(360 / AZ_STEP))


def panorama(pr: PlanRaster, cam, eyes=EYES) -> np.ndarray:
    """Kinds seen from `cam`: [eye, azimuth, elevation], azimuth clockwise from north."""
    az = np.radians(np.arange(_bins()) * AZ_STEP)
    d = np.stack([np.sin(az), np.cos(az)], -1)
    ij = ((np.asarray(cam) + _SAMPLES[None, :, None] * d[:, None, :] - pr.origin) / pr.res).astype(int)
    inside = ((ij >= 0) & (ij < pr.n)).all(-1)
    ij = np.clip(ij, 0, pr.n - 1)
    k = np.where(inside, pr.kind[ij[..., 0], ij[..., 1]], GROUND)  # (A, S)
    h = np.where(inside, pr.height[ij[..., 0], ij[..., 1]], 0.0)
    h = np.where((k == GREEN) & (_SAMPLES < NEAR_TREES_M), 0.0, h)
    ground_kind = np.where(k == BUILDING, GROUND, k)
    tan_el = np.tan(np.radians(EL))
    s_n = len(_SAMPLES)
    out = np.empty((len(eyes), len(az), len(EL)), np.uint8)
    for n, eye in enumerate(eyes):
        top = np.maximum.accumulate(np.where(h > 0, (h - eye) / _SAMPLES, -np.inf), axis=1)  # tan of elevation
        first = (top[:, None, :] < tan_el[None, :, None]).sum(-1)  # nearest thing reaching each elevation
        reach = np.full(len(EL), s_n)  # sample where a downward line of sight meets the ground
        down = tan_el < 0
        reach[down] = np.minimum(np.searchsorted(_SAMPLES, eye / -tan_el[down]), s_n)
        a = np.arange(len(az))[:, None]
        obj = k[a, np.minimum(first, s_n - 1)]
        gnd = np.where(reach[None, :] < s_n, ground_kind[a, np.minimum(reach, s_n - 1)[None, :]], np.where(down, GROUND, SKY))
        out[n] = np.where(first < np.minimum(reach, s_n), obj, gnd)
    return out


class Templates:
    """The labelled photo on the panorama's angle grid, for every lens angle and horizon row."""

    def __init__(self, labels: np.ndarray, hfovs=HFOVS, horizons=HORIZONS):
        h, w = labels.shape
        nb = _bins()
        rel = (np.arange(nb) * AZ_STEP + 180) % 360 - 180
        self.views, one, mask = [], [], []
        for hf in hfovs:
            f = (w / 2) / np.tan(np.radians(hf / 2))
            seen = np.abs(rel) < hf / 2
            x = np.where(seen, x_from_angle(np.where(seen, rel, 0.0), hf), 0.5)
            col = np.clip((x * w).astype(int), 0, w - 1)
            for hz in horizons:
                row = np.floor(hz * h - f * np.tan(np.radians(EL))).astype(int)
                ok = seen[:, None] & ((row >= 0) & (row < h))[None, :]
                lab = np.where(ok, labels[np.clip(row, 0, h - 1)[None, :], col[:, None]], OTHER)
                self.views.append((float(hf), float(hz)))
                mask.append(ok & (lab != OTHER))
                one.append(np.stack([lab == kk for kk in KINDS]))
        one, mask = np.array(one, np.float32), np.array(mask, np.float32)  # [view, kind, az, el], [view, az, el]
        self.count = one.sum((2, 3))  # [view, kind]
        self.f_one = np.conj(np.fft.rfft(one, axis=2)).astype(np.complex64)
        self.f_mask = np.conj(np.fft.rfft(mask, axis=1)).astype(np.complex64)
        self.area = mask.sum((1, 2))

    def score(self, pan: np.ndarray) -> np.ndarray:
        """Mean overlap (IoU) of sky and building: [eye, view, heading]."""
        q = np.stack([pan == kk for kk in KINDS], 1).astype(np.float32)  # [eye, kind, az, el]
        fq = np.fft.rfft(q, axis=2).astype(np.complex64)
        nb = pan.shape[1]
        inter = np.fft.irfft(np.einsum("ekfl,vkfl->evkf", fq, self.f_one, optimize=True), nb, axis=-1)
        inview = np.fft.irfft(np.einsum("ekfl,vfl->evkf", fq, self.f_mask, optimize=True), nb, axis=-1)
        union = self.count[None, :, :, None] + inview - inter
        return np.where(union > 0.5, inter / np.maximum(union, 0.5), 1.0).mean(2)


_JOB: dict = {}


def _best_view(cam):
    s = _JOB["templates"].score(panorama(_JOB["raster"], cam))
    e, v, h = np.unravel_index(int(s.argmax()), s.shape)
    return float(s[e, v, h]), EYES[e], *_JOB["templates"].views[v], h * AZ_STEP


def nudge(plan, buildings, labels: np.ndarray, lat: float, lon: float, hfov: float | None = None, radius_m: float = 600.0,
          step_m: float = 40.0, weight: float = 0.5, spread_m: float = 300.0, workers: int | None = None) -> dict:
    """The likeliest spot near a trusted point: how well the sky and building shapes fit
    (standardised over the area, smoothed over neighbouring spots) against the distance moved
    (`spread_m`: how far off the point usually is)."""
    import multiprocessing as mp
    import os

    c = to_xy(lat, lon)
    k = int(radius_m // step_m)
    spots = np.array([c + (i * step_m, j * step_m) for i in range(-k, k + 1) for j in range(-k, k + 1)
                      if np.hypot(i, j) * step_m <= radius_m])
    reach = radius_m + 1200
    _JOB.update(raster=PlanRaster(plan.near(lat, lon, reach), lat, lon, reach, buildings),
                templates=Templates(labels, [hfov] if hfov else HFOVS))
    with mp.get_context("fork").Pool(workers or os.cpu_count() or 1) as pool:
        views = pool.map(_best_view, spots, chunksize=8)
    fit = np.array([v[0] for v in views])
    d = np.hypot(*(spots[:, None] - spots[None]).transpose(2, 0, 1))
    w = np.exp(-0.5 * (d / step_m) ** 2)
    fit = w @ fit / w.sum(1)
    moved = np.hypot(*(spots - c).T)
    i = int(np.argmax(weight * (fit - fit.mean()) / (fit.std() + 1e-9) - 0.5 * (moved / spread_m) ** 2))
    la, lo = to_latlon(spots[i])
    return {"lat": round(la, 6), "lon": round(lo, 6), "heading": views[i][4], "hfov": views[i][2], "eye_m": views[i][1],
            "fit": round(views[i][0], 3), "moved_m": round(float(moved[i])), "basis": "sky and building shapes near the given point",
            "map": f"https://www.google.com/maps?q={la:.6f},{lo:.6f}"}
