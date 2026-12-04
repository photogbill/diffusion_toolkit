# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Model Training plan P5: the cyclic picture, its boxes, the fuser, the
cyclic SNR experiment's bookkeeping, and the CLI wiring. Quick, numpy only
(the dataset build needs scipy and is skipped without it)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from atk_diffusion.cyclo import picture as P
from atk_diffusion.detect import fuse as F
from atk_diffusion.experiments import cyclic_snr as CS


def _bpsk(fs, n, rs, fc, on, amp, seed=0):
    rng = np.random.default_rng(seed)
    sps = int(fs // rs)
    sym = rng.choice([-1.0, 1.0], n // sps + 1)
    b = np.repeat(sym, sps)[:n].astype(complex)
    t = np.arange(n) / fs
    s = b * np.exp(2j * np.pi * fc * t) * ((t > on[0]) & (t < on[1]))
    w = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    return amp * s + w


def test_picture_shape_meta_and_conjugate_line():
    fs = 240_000.0
    x = _bpsk(fs, int(fs), 4800, 20_000, (0.3, 0.8), 0.3)
    g = P.CyclicGeometry()
    t = P.cyclic_tile(x, fs, g)
    assert t.image.shape == (2, 16, 128)
    assert t.side_by_side().shape == (16, 256)
    m = t.meta
    assert m["picture"] == "cyclic" and m["integration_s_per_row"] == pytest_approx(1 / 16)
    assert "coarse by nature" in m["time_note"]
    cc = int(P.col_of(40_000, True, fs, t.row_seconds, g))
    img = t.side_by_side()
    on = img[6:12, cc - 1:cc + 2].max(axis=1)
    off = img[[0, 1, 14, 15], cc - 1:cc + 2].max(axis=1)
    assert on.min() > off.max() + 3.0          # the burst draws a line, only while on


def pytest_approx(v, rel=1e-6):
    class A:
        def __eq__(self, o):
            return abs(o - v) <= rel * max(1.0, abs(v))
    return A()


def test_picture_refuses_a_short_span():
    with pytest.raises(P.PictureRefusal):
        P.cyclic_tile(np.zeros(1000, complex), 240_000.0, P.CyclicGeometry())


def test_columns_round_trip_and_boxes():
    fs, rs = 2_400_000.0, 1 / 16
    g = P.CyclicGeometry()
    for a, cj in ((4800.0, False), (1e6, False), (-500_000.0, True), (40_000.0, True)):
        c = P.col_of(a, cj, fs, rs, g)
        back, bcj = P.alpha_of(c, fs, rs, g)
        assert bcj == cj and abs(back - a) <= 1e-6 * max(abs(a), 1.0)
    sigs = [dict(t0=0.25, t1=0.5, symbol_rate_hz=4800, carrier_offset_hz=10_000,
                 cls="ref_bpsk"),
            dict(t0=0.0, t1=1.0, symbol_rate_hz=0.0, carrier_offset_hz=0.0,
                 cls="nfm_voice")]
    b, c = P.boxes_for(sigs, 0.0, 16, rs, fs, g, classes=["ref_bpsk", "nfm_voice"])
    assert b.shape == (2, 5)                   # rate line + conjugate line; FM draws none
    assert (b[:, 0] == 4).all() and (b[:, 2] == 8).all()
    assert b[0, 3] <= 128 and b[1, 1] >= 128
    assert list(c) == [0, 0]


def test_fuser_learns_and_round_trips():
    rng = np.random.default_rng(1)
    n = 400
    y = (rng.random(n) < 0.4).astype(float)
    X = rng.normal(0, 1, (n, len(F.FEATURES)))
    X[:, 0] += 2.0 * y
    X[:, 3] += 1.5 * y
    model, sc, words, rep = F.fit_fuser(X[:300], y[:300], X[300:], y[300:])
    p = model.predict(sc.apply(X[300:]))
    assert F.auc(p, y[300:]) > 0.85
    assert "logistic" in words or "MLP" in words
    fz = F.Fuser(model, sc)
    back = F.Fuser.from_json(fz.to_json())
    assert np.allclose(back.model.predict(back.scaler.apply(X[:5])), model.predict(sc.apply(X[:5])))
    with pytest.raises(ValueError):
        F.fit_fuser(X[:10], np.zeros(10))


class _D:
    def __init__(self, t0, t1, f_lo, f_hi, snr_db=None, confidence=None,
                 alpha_hz=None, measurements=None):
        self.t0, self.t1, self.f_lo, self.f_hi = t0, t1, f_lo, f_hi
        self.snr_db, self.confidence, self.alpha_hz = snr_db, confidence, alpha_hz
        self.measurements = measurements or {}


def test_regions_group_and_span_only():
    dets = {"energy": [_D(0, 1, 100, 200, snr_db=12)],
            "cyclic": [_D(0, 1, 110, 190, measurements={"margin": 3.0})],
            "cyclic_learned": [_D(0.2, 0.6, -1000, 1000, confidence=0.8, alpha_hz=60.0),
                               _D(0.2, 0.6, -1000, 1000, confidence=0.7, alpha_hz=5000.0)]}
    regs = F.regions(F.as_proposals(dets), (-1000, 1000))
    assert len(regs) == 2
    joined = [r for r in regs if not r.span_only][0]
    assert joined.finders() == ["cyclic", "cyclic_learned", "energy"]
    v = F.features(joined)
    assert v[F.FEATURES.index("n_finders")] == 3 and v[F.FEATURES.index("overlap")] > 0.5
    span = [r for r in regs if r.span_only][0]
    truth = {"t0": 0.3, "t1": 0.4, "f_lo": 0, "f_hi": 10, "alphas": [(5000.0, False)]}
    assert F.truth_matches(span, truth)
    assert not F.truth_matches(span, {**truth, "alphas": [(4000.0, False)]})
    assert F.truth_matches(joined, {"t0": 0.5, "t1": 0.7, "f_lo": 120, "f_hi": 180})


def test_threshold_for_holds_the_rate():
    thr, rate = CS.threshold_for([5, 4, 3, 2, 1, -math.inf, -math.inf, -math.inf,
                                  -math.inf, -math.inf], 0.2)
    assert rate <= 0.2 and 3 < thr < 4
    thr, rate = CS.threshold_for([-math.inf] * 10, 0.05)
    assert rate == 0.0 and thr < -1e299


class _FakeFinders:
    present = ("energy", "cyclic")
    errors = {}

    def run(self, x, fs, center):
        amp = float(np.abs(x).mean())
        out = {"energy": [_D(0, 1, -5000, 5000, snr_db=amp * 10)],
               "cyclic": [_D(0, 1, -5000, 5000, measurements={"margin": amp})]}
        return out


def test_experiment_bookkeeping_with_stand_ins(tmp_path):
    rng = np.random.default_rng(0)

    def sig(cls, snr, off):
        a = 10 ** (snr / 20)
        x = rng.normal(0, 1, 1000) + a
        return x, {"cls": "ref_bpsk", "sample_start": 0, "sample_count": 2400,
                   "f_lo_hz": -1000.0, "f_hi_hz": 1000.0, "symbol_rate_hz": 1000.0,
                   "carrier_offset_hz": 0.0}

    def noi():
        return rng.normal(0, 1, 1000)
    r = CS.run(None, "rtlsdr_2400000_cu8", classes=("ref_bpsk",),
               snrs_db=(-20.0, 0.0, 20.0), trials=6, noise_trials=20, pfa=0.1,
               finders=_FakeFinders(), make_signal=sig, make_noise=noi,
               window_seconds=0.001, out_dir=tmp_path)
    pd = r["curves"]["energy"]["ref_bpsk"]
    assert pd[-1] == 1.0 and pd[0] <= pd[-1]
    assert r["thresholds"]["energy"]["realised_pfa"] <= 0.1
    assert len(r["verdict"]) == 2 and "not measured" in r["verdict"][0]
    assert (tmp_path / "curves.json").exists()


def test_cli_knows_the_new_kinds():
    from atk_diffusion import cli
    assert {"proposer_cyclic", "fuser"} <= set(cli.TRAIN_KINDS)
    ap = cli.build_parser()
    a = ap.parse_args(["train", "fuser", "--profile", "rtlsdr_2400000_cu8",
                       "--dataset", "d"])
    assert a.kind == "fuser" and a.cyclic_model is None
    a = ap.parse_args(["train", "proposer_cyclic", "--profile", "rtlsdr_2400000_cu8",
                       "--dataset", "d", "--epochs", "2"])
    assert a.epochs == 2
    a = ap.parse_args(["synth", "wideband", "--profile", "rtlsdr_2400000_cu8",
                       "--name", "n", "--scenes", "2", "--cyclic"])
    assert a.cyclic and a.cyclic_rows == 16
    a = ap.parse_args(["experiment", "cyclic-snr", "--trials", "2"])
    assert a.name == "cyclic-snr" and a.trials == 2
    from atk_diffusion import cards
    assert "proposer_cyclic" in cards.KINDS and "fuser" in cards.KINDS


def test_wideband_build_writes_the_cyclic_view(tmp_path):
    pytest.importorskip("scipy")
    from atk_diffusion.paths import RfData
    from atk_diffusion.synth import datasets as D
    rf = RfData(tmp_path)
    m = D.build_wideband(rf, "rtlsdr_240000_cu8", "cyc", 2, seed=1,
                         scene_seconds=0.5, cyclic=True,
                         cyclic_geometry={"rows": 4})
    assert m["cyclic"]["picture"] == "cyclic"
    from atk_diffusion.learn import common as K
    cm = K.open_dataset(m["cyclic"]["path"], "rtlsdr_240000_cu8", "wideband")
    assert cm["cyclic"]["rows"] == 4
