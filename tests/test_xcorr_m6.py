# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""M6 of the multi-waterfall plan: cross-correlation between two receivers.
numpy only (RF Hive's CAF is ATK's; without it the delay-only search runs)."""

from __future__ import annotations

import numpy as np

from atk_diffusion.detect import significance as S
from atk_diffusion.detect import xcorr as X


def _cn(rng, n):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def test_coherence_null_and_common_signal():
    rng = np.random.default_rng(1)
    sig = []
    for _ in range(4):
        ca = X.CrossAccumulator(48_000.0, 256)
        ca.push(_cn(rng, 256 * 200), _cn(rng, 256 * 200))
        sig.append(ca.significance())
    for lv, (got, want) in S.tail_check(np.concatenate(sig), (1.0, 2.0)).items():
        assert got < 1.8 * want, (lv, got, want)
    s = _cn(rng, 256 * 400) * 0.6
    ca = X.CrossAccumulator(48_000.0, 256)
    ca.push(s + _cn(rng, s.size), s + _cn(rng, s.size))
    assert np.median(ca.significance()) > 5


def test_cross_slice_and_stack_channel():
    rng = np.random.default_rng(2)
    d = X.cross_slice(_cn(rng, 1 << 16), _cn(rng, 1 << 16), 48_000.0, 4_800.0)
    for lv, (got, want) in S.tail_check(d["significance"], (1.0,)).items():
        assert got < 2.0 * want
    rows = X.coherence_rows(_cn(rng, 1 << 15), _cn(rng, 1 << 15), 48_000.0, 4, 128)
    assert rows.shape == (4, 128)


def test_align_and_segments():
    rng = np.random.default_rng(3)
    s = _cn(rng, 20_000)
    a = s[100:16_100] + _cn(rng, 16_000)
    b = s[93:16_093] + _cn(rng, 16_000)       # b[n + 7] = a[n]: lag +7 (CAF convention)
    r = X.align(a, b, 48_000.0, max_lag=32)
    assert r["lag"] == 7 and r["significance"] > 10, r
    seg = X.integrate_segments([(a[:8000], b[:8000]), (a[8000:], b[8000:])], 48_000.0, lag=r["lag"])
    assert seg["segments"] == 2 and seg["significance"] > 10


def test_measurement_matches_theory_and_falls_with_common_noise():
    """The acceptance: the coherent pair beats one receiver by what theory
    predicts for the noise split (within 1 dB) and the gain falls as the
    common-noise fraction rises."""
    snrs = np.arange(-24, -13, 0.5)
    gains = []
    for rho in (0.0, 0.7):
        r = X.simulate_pd(snrs, X.PairSim(n=4096, rho=rho), trials=120, noise_trials=600,
                          independent=(rho == 0.0), seed=4)
        print("\n ", r["words"])
        assert r["gain_db"] is not None and abs(r["gain_db"] - r["theory_db"]) < 1.0, r["words"]
        gains.append(r["gain_db"])
    assert gains[1] < gains[0]
