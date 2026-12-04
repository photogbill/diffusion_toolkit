# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""M0 of the multi-waterfall plan: every known null gives uniform p-values on
synthetic noise; the empirical null round-trips. numpy only."""

from __future__ import annotations

import math

import numpy as np

from atk_diffusion.detect import significance as S

N = 40_000
D_MAX = 0.02          # KS distance allowed at N = 40k (5σ is ~0.012)


def _uniform(sig, d_max=D_MAX):
    p = S.to_p(sig)
    d, _q = S.ks_uniform(p)
    assert d < d_max, f"KS distance {d:.4f} ≥ {d_max}"
    return d


def test_gamma_against_closed_forms():
    x = np.array([0.1, 1.0, 3.0, 10.0, 40.0])
    assert np.allclose(S.log_gammaincc(1.0, x), -x, atol=1e-10)
    for n in (2, 5, 13):
        q = np.exp(-x) * sum(x ** k / math.factorial(k) for k in range(n))
        assert np.allclose(np.exp(S.log_gammaincc(float(n), x)), q,
                           rtol=1e-9, atol=1e-300)
    # deep tail stays a number
    lq = S.log_gammaincc(8.0, 400.0)
    assert np.isfinite(lq) and lq < -300


def test_exponential_and_lag_statistic_uniform():
    rng = np.random.default_rng(1)
    _uniform(S.from_exponential(rng.exponential(1.0, N)))
    L = 13
    stat = rng.exponential(1.0, (N, L)).max(axis=1)
    _uniform(S.from_lag_statistic(stat, L))


def test_known_floor_mean_of_n_uniform():
    rng = np.random.default_rng(2)
    for n in (4, 16):
        x = rng.exponential(1.0, (N, n)).mean(axis=1)
        _uniform(S.from_known_floor(x, n))
        _uniform(S.from_db_above_floor(10 * np.log10(x), n))


def test_cfar_ratio_uniform_and_matches_cfar_formula():
    from atk_diffusion.dsp.cfar import pfa_of_alpha
    rng = np.random.default_rng(3)
    for pool, n_train in ((1, 16), (3, 24)):
        cut = rng.exponential(1.0, (N, pool)).max(axis=1)
        tr = rng.exponential(1.0, (N, n_train, pool)).max(axis=2).mean(axis=1)
        _uniform(S.from_cfar_ratio(cut / tr, n_train, pool))
        for a in (0.5, 3.0, 9.0):
            want = pfa_of_alpha(a * n_train / n_train, n_train, pool)
            got = S.to_p(S.from_cfar_ratio(np.array([a]), n_train, pool))[0]
            assert abs(got - want) <= 1e-9 + 1e-6 * want


def test_coherence_uniform():
    rng = np.random.default_rng(4)
    K = 32
    a = rng.standard_normal((N, K)) + 1j * rng.standard_normal((N, K))
    b = rng.standard_normal((N, K)) + 1j * rng.standard_normal((N, K))
    sxy = np.mean(a * np.conj(b), axis=1)
    g = np.abs(sxy) / np.sqrt(np.mean(np.abs(a) ** 2, axis=1)
                              * np.mean(np.abs(b) ** 2, axis=1))
    _uniform(S.from_coherence(g, K))


def test_spectral_kurtosis_null():
    rng = np.random.default_rng(5)
    for M in (64, 256):
        z = rng.standard_normal((M, N // 4)) + 1j * rng.standard_normal((M, N // 4))
        sk = S.spectral_kurtosis(np.abs(z) ** 2)
        mean, var, _mu3 = S.sk_moments(M)
        assert abs(np.mean(sk) - mean) < 5 * math.sqrt(var / sk.size)
        assert abs(np.var(sk) / var - 1.0) < 0.06
        _uniform(S.from_spectral_kurtosis(sk, M), d_max=0.03)
        for lv, (got, want) in S.tail_check(S.from_spectral_kurtosis(sk, M),
                                            (1.0, 2.0)).items():
            assert 0.7 * want < got < 1.4 * want, (M, lv, got, want)
    # a steady tone drives SK down, a burst up — both significant
    M = 64
    tone = np.ones((M, 8)) * 5.0 + 0j
    noise = rng.standard_normal((M, 8)) + 1j * rng.standard_normal((M, 8))
    sk_t = S.spectral_kurtosis(np.abs(tone * 3 + noise) ** 2)
    assert np.all(S.from_spectral_kurtosis(sk_t, M) > 3)
    burst = noise.copy()
    burst[:6] *= 12
    sk_b = S.spectral_kurtosis(np.abs(burst) ** 2)
    assert np.all(S.from_spectral_kurtosis(sk_b, M, "upper") > 3)


def test_lag_profile_on_noise_is_uniform_through_local_ratio():
    """The (verify) item: the lag profile's null. On complex white noise the
    local ratio, put back on the max-of-L scale, gives uniform p-values."""
    from atk_diffusion.cyclo import scf
    rng = np.random.default_rng(6)
    sig = []
    lags = [0, 1, 2, 3, 5, 8, 13, 21]
    for _ in range(6):
        x = rng.standard_normal(1 << 15) + 1j * rng.standard_normal(1 << 15)
        al, st = scf.lag_profile(x, 48_000.0, lags=lags)
        r = scf.local_ratio(st)
        keep = np.abs(al) > 200.0             # α≈0 is the power term
        sig.append(S.from_lag_ratio(r[keep], len(lags)))
    s = np.concatenate(sig)
    # neighbouring α bins are correlated by the window: check the tails,
    # which is what a threshold uses, and the bulk loosely
    for lv, (got, want) in S.tail_check(s, (1.0, 2.0)).items():
        assert 0.6 * want < got < 1.6 * want, (lv, got, want)


def test_family_correction():
    rng = np.random.default_rng(7)
    m = 50
    best = rng.exponential(1.0, (N // 10, m)).max(axis=1)
    per_cell = S.from_exponential(best)
    _uniform(S.family(per_cell, m), d_max=0.04)
    t = S.family_threshold(1e-3, 1000)
    assert abs(t - 6.0) < 0.01


def test_empirical_null_round_trips(tmp_path):
    rng = np.random.default_rng(8)
    vals = rng.exponential(2.0, 5000)
    nul = S.EmpiricalNull("kurtosis_custom", vals, source="terminated capture",
                          profile="rtlsdr_2400000_cu8")
    path = nul.save(tmp_path / "nulls" / "k.npz")
    back = S.EmpiricalNull.load(path)
    assert back.n == nul.n and back.statistic == "kurtosis_custom"
    assert back.created == nul.created and not back.stale()
    x = np.array([0.0, 1.0, 5.0, 100.0])
    assert np.allclose(back.pvalue(x), nul.pvalue(x))
    assert back.significance(np.array([1e9]))[0] <= back.max_significance + 1e-12
    # uniform on fresh draws from the same distribution
    _uniform(back.significance(rng.exponential(2.0, 20000)), d_max=0.03)
    old = S.EmpiricalNull("x", vals, created="2020-01-01")
    assert old.stale() and "STALE" in old.describe()


def test_path_for_is_under_profile(rf):
    p = S.path_for(rf, "rtlsdr_2400000_cu8", "sk/64")
    assert "nulls" in p.parts and p.suffix == ".npz"
    assert str(rf.profile_dir("rtlsdr_2400000_cu8")) in str(p)


def test_words():
    assert "1,000" in S.words(3.0)
    assert S.words(0.0).startswith("0.0")
    assert set(S.METHOD_COLOURS) >= {"energy", "cyclic", "learned", "xcorr",
                                     "fused", "accumulated"}
