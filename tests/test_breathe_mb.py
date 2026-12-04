# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""MB of the multi-waterfall plan: breathing bandwidths. numpy only."""

from __future__ import annotations

import numpy as np

from atk_diffusion.cyclo import breathe as B
from atk_diffusion.detect import significance as S
from helpers_cyclo import linmod

FS = 19_200.0
R = 2_400.0


def _noise(rng, n):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def _psk(rng, n, snr_db, beta, fc=1_000.0, kind="qpsk", fs=FS, rate=R):
    s = linmod(kind, fs, rate, n, rng, beta=beta, fc=fc)
    return np.sqrt(10 ** (snr_db / 10) * (1 + beta) * rate / fs) * s


def test_window_statistic_is_exp1_on_noise():
    rng = np.random.default_rng(1)
    sig = []
    for _ in range(4):
        b = B.breathe(_noise(rng, 200_000), FS, R, nfft=128)
        sig.append(b.significance.ravel())
        assert b.method == "energy" and not b.signals
    # overlapping windows share cells, so exceedances come in clumps and the
    # deep-tail count is noisy: 1.6x at 10^-1, 10^-2; 2.5x at 10^-3
    t = S.tail_check(np.concatenate(sig), (1.0, 2.0, 3.0))
    for lv, (got, want) in t.items():
        assert 0.5 * want < got < (2.5 if lv >= 3 else 1.6) * want, (lv, got, want)


def test_rrc_rolloffs_at_minus10db_bandwidth_and_order():
    """The acceptance: roll-offs 0.2 / 0.35 / 0.5 at −10 dB in-band, 120 s
    dwell — the occupied bandwidth within 10 % and the roll-offs in order."""
    rng = np.random.default_rng(1)
    n = int(FS * 120)
    est = []
    for beta in (0.2, 0.35, 0.5):
        x = _psk(rng, n, -10.0, beta) + _noise(rng, n)
        b = B.breathe(x, FS, R, nfft=128)
        assert b.method == "cyclic", beta
        occ = (1 + beta) * R
        got = b.best["occupied_hz"]
        print(f"\n  β {beta}: occupied {got:,.0f} Hz (true {occ:,.0f}), roll-off "
              f"{b.best['rolloff']:.2f}, peak window {b.best['width_hz']:,.0f} Hz, "
              f"sig {b.best['significance']:.1f}")
        assert abs(got / occ - 1) < 0.10, (beta, got, occ)
        assert abs(b.best["centre_fit_hz"] - 1_000.0) < 150
        est.append(b.best["rolloff"])
    assert est[0] < est[1] < est[2], est


def test_two_adjacent_signals_are_separated():
    rng = np.random.default_rng(4)
    fs = 48_000.0
    n = int(fs * 40)
    x = (_psk(rng, n, -3.0, 0.35, fc=-4_000.0, fs=fs) + _psk(rng, n, -3.0, 0.35, fc=1_000.0, fs=fs)
         + _noise(rng, n))
    b = B.breathe(x, fs, R, nfft=256)
    cs = sorted(s["centre_fit_hz"] for s in b.signals[:2])
    assert len(b.signals) >= 2
    assert abs(cs[0] + 4_000) < 200 and abs(cs[1] - 1_000) < 200, cs
    assert "2 separate signals" in b.words()


def test_conjugate_gives_the_carrier():
    rng = np.random.default_rng(5)
    n = int(FS * 30)
    x = _psk(rng, n, -10.0, 0.35, fc=1_500.0, kind="bpsk") + _noise(rng, n)
    b = B.breathe(x, FS, 3_000.0, conj=True, nfft=128)
    assert b.method == "cyclic"
    assert abs(b.best["centre_hz"] - 1_500.0) < 100, b.best
    box = B.to_box(b, 0.0, 30.0, center_hz=100e6)
    assert box["method"] == "breathe" and box["f_lo"] < 100e6 + 1_500 < box["f_hi"]


def test_no_clock_falls_back_to_energy_and_says_so():
    rng = np.random.default_rng(6)
    n = int(FS * 10)
    t = np.arange(n) / FS
    fm = np.exp(1j * 2 * np.pi * np.cumsum(1500 * np.sin(2 * np.pi * 3 * t)) / FS) * 0.7
    b = B.breathe(fm + _noise(rng, n), FS, R, nfft=128)
    assert b.method == "energy" and "energy bandwidth" in b.words()
