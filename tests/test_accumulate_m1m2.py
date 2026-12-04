# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""M1/M2 of the multi-waterfall plan: the calming cyclic accumulator, the
pyramid, coarse-then-zoom, the disk ring and the cost. numpy only."""

from __future__ import annotations

import numpy as np

from atk_diffusion.cyclo import accumulate as A
from atk_diffusion.detect import significance as S
from helpers_cyclo import linmod

FS = 19_200.0
RATE = 4_800.0
OCC = 1.35 * RATE


def _noise(rng, n):
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n))
            / np.sqrt(2)).astype(np.complex64)


def _bpsk(rng, n, snr_db, fc=300.0, beta=0.35):
    s = linmod("bpsk", FS, RATE, n, rng, beta=beta, fc=fc)
    ps = 10 ** (snr_db / 10) * OCC / FS
    return (np.sqrt(ps) * s + _noise(rng, n)).astype(np.complex64)


def test_noise_cells_stay_uniform():
    g = A.AccumulatorGeometry(segment=4096)
    tails = []
    for seed in range(3):
        rng = np.random.default_rng(100 + seed)
        acc = A.CyclicAccumulator(FS, g)
        acc.push(_noise(rng, 4096 * 120))
        st = acc.state()
        assert st.features[0] == [], st.features[0]
        assert abs(st.floor_spread[0, 0] / st.expected_spread - 1) < 0.15
        mean = acc._S / acc._W
        keep = acc.stats.valid & (acc.stats.alphas > 0)
        for p in (0, 1):
            cells = S.from_known_floor(mean[0, p, 1][keep],
                                       st.k_eff / acc.stats.var_cell)
            d, _ = S.ks_uniform(S.to_p(cells))
            assert d < 0.06, (seed, p, d)
        tails.append(st.significance[0][:, acc.stats.valid].ravel())
    t = S.tail_check(np.concatenate(tails), (1.0, 2.0))
    for lv, (got, want) in t.items():
        assert got < 2.0 * want, (lv, got, want)


def test_bpsk_minus15_db_emerges_with_dwell():
    """The acceptance: a BPSK at −15 dB in-band — its carrier (conjugate)
    feature's significance rises with dwell time, the threshold is crossed,
    and the noise cells away from it stay uniform."""
    rng = np.random.default_rng(7)
    seg = 32768
    g = A.AccumulatorGeometry(segment=seg, span=128)
    acc = A.CyclicAccumulator(FS, g)
    x = _bpsk(rng, seg * 96, -15.0)
    sig = []
    for k in range(0, x.size, seg * 16):
        acc.push(x[k:k + seg * 16])
        st = acc.state()
        j = np.argmin(np.abs(st.alphas - 600.0))
        sig.append(float(st.significance[0, 1, j - 2:j + 3].max()))
    assert sig[-1] > sig[0] + 8, sig
    assert sig[-1] > acc.threshold(), (sig, acc.threshold())
    assert any(f["conj"] and abs(f["alpha_hz"] - 600.0) < 2 for f in st.features[0])
    far = acc.stats.valid & (np.abs(st.alphas - 600.0) > 50) & (st.alphas > 0)
    mean = acc._S / acc._W
    d, _ = S.ks_uniform(S.to_p(S.from_known_floor(
        mean[0, 1, 1][far], st.k_eff / acc.stats.var_cell)))
    assert d < 0.06, d
    print("\n  BPSK −15 dB conj significance vs dwell:",
          [round(v, 1) for v in sig], "| threshold", round(acc.threshold(), 2))


def test_gain_readout_matches_measured():
    """5·log10(K) against the measured growth of the feature's deflection
    over the noise cells' measured spread, within 1 dB."""
    seg = 8192
    g = A.AccumulatorGeometry(segment=seg)
    meas, theory = [], []
    for seed in range(3):
        rng = np.random.default_rng(40 + seed)
        acc = A.CyclicAccumulator(FS, g)
        x = _bpsk(rng, seg * 100, -12.0)
        d = {}
        for K in (10, 100):
            acc.push(x[acc.segments * seg:K * seg])
            st = acc.state()
            j = np.argmin(np.abs(st.alphas - 600.0))
            dev = st.profile[0, 1, j - 1:j + 2].max() - 1.0
            d[K] = (dev / st.floor_spread[0, 1], st.gain_db)
        meas.append(10 * np.log10(d[100][0] / d[10][0]))
        theory.append(d[100][1] - d[10][1])
    m, t = float(np.mean(meas)), float(np.mean(theory))
    print(f"\n  gain over 10→100 segments: readout {t:.2f} dB, measured {m:.2f} dB")
    assert abs(m - t) < 1.0, (meas, theory)


def test_exponential_mode_follows_and_forgets():
    rng = np.random.default_rng(3)
    seg = 4096
    acc = A.CyclicAccumulator(FS, A.AccumulatorGeometry(segment=seg),
                              mode="exponential", tau_s=2.0)
    on = _bpsk(rng, seg * 40, 0.0)
    acc.push(on)
    j = None
    st = acc.state()
    j = np.argmin(np.abs(st.alphas - 600.0))
    hi = st.significance[0, 1, j - 1:j + 2].max()
    acc.push(_noise(rng, seg * 60))
    lo = acc.state().significance[0, 1, j - 1:j + 2].max()
    assert hi > 20 and lo < 3, (hi, lo)


def test_per_burst_mode_adds_bursts():
    rng = np.random.default_rng(5)
    acc = A.CyclicAccumulator(FS, A.AccumulatorGeometry(segment=1024),
                              mode="per_burst")
    burst_n = 528          # ~27.5 ms at 19.2 kS/s — a DMR-sized burst
    out = []
    for k in range(120):
        acc.push_burst(_bpsk(rng, burst_n, -3.0))
        if k + 1 in (5, 120):
            st = acc.state()
            j = np.argmin(np.abs(st.alphas - 600.0))
            out.append(st.significance[0, 1, j - 2:j + 3].max())
    assert out[1] > out[0] + 5 and out[1] > acc.threshold(), out


def test_pyramid_short_catches_burst_long_holds():
    rng = np.random.default_rng(9)
    pyr = A.Pyramid(FS, levels_s=(0.25, 4.0))
    seg = pyr.stats.n
    assert seg / FS <= 0.25
    pyr.push(_noise(rng, int(FS * 6)))
    pyr.push(_bpsk(rng, int(FS * 0.5), -6.0))         # a half-second burst
    st = pyr.state()
    j = np.argmin(np.abs(st[0.25].alphas - 600.0))
    z = {lv: (st[lv].profile[0, 1, j - 1:j + 2].max() - 1.0)
         / st[lv].expected_spread for lv in st}
    assert z[0.25] > 1.5 * z[4.0], z                  # short rows catch bursts
    # a weak continuous signal: the long row holds it, the short row cannot
    pyr.reset("new test")
    pyr.push(_bpsk(rng, int(FS * 10), -8.0))
    st = pyr.state()
    s_short = st[0.25].significance[0, 1, j - 1:j + 2].max()
    s_long = st[4.0].significance[0, 1, j - 1:j + 2].max()
    assert s_long > pyr.acc[4.0].threshold() > s_short, (s_short, s_long)
    rows = pyr.rows()
    assert rows[4.0].shape == (1, 2, pyr.g.display_cols)


def test_refine_finds_4800_within_1hz_on_16s():
    rng = np.random.default_rng(11)
    n = int(FS * 16)
    s = linmod("qpsk", FS, RATE, n, rng, beta=0.35)
    x = (np.sqrt(10 ** (0 / 10) * OCC / FS) * s + _noise(rng, n))
    coarse = FS / 2048
    r = A.refine(x, FS, RATE + 0.4 * coarse, coarse_bin_hz=coarse, lag=0)
    print("\n ", r["words"])
    assert r["detected"] and abs(r["alpha_hz"] - RATE) < 1.0, r
    rn = A.refine(_noise(rng, n), FS, RATE, coarse_bin_hz=coarse, lag=0)
    assert not rn["detected"]


def test_display_row_and_words():
    rng = np.random.default_rng(13)
    acc = A.CyclicAccumulator(FS, A.AccumulatorGeometry(segment=4096))
    acc.push(_bpsk(rng, 4096 * 30, 3.0))
    row = acc.display_row()
    assert row.shape == (1, 2, 128) and row.max() > 10
    st = acc.state()
    assert "integrated" in st.words() and st.gain_db > 7
    ax = A.display_axes(FS, 4096, acc.g)
    assert ax["nc"].size == 128 and ax["c"].size == 128


def test_channelised_accumulator_multi_channel():
    from atk_diffusion.cyclo.proposer import channelise
    rng = np.random.default_rng(15)
    fs = 192_000.0
    n = int(fs * 4)
    s = linmod("bpsk", fs, 4800.0, n, rng, beta=0.35, fc=40_000.0)
    x = (np.sqrt(0.3) * s + _noise(rng, n)).astype(np.complex64)
    Y, centres, fs_c, _ = channelise(x, fs, 12_500, 12_500, 6)
    acc = A.CyclicAccumulator(fs_c, A.AccumulatorGeometry(segment=2048),
                              channels=Y.shape[0])
    acc.push(Y)
    st = acc.state()
    best = int(np.argmax(st.significance[:, 0].max(axis=1)))
    assert abs(centres[best] - 40_000.0) < 12_500, (centres[best],)


def test_benchmark_prints_cost():
    r = A.benchmark(30_000.0, seconds=2.0, channels=4,
                    geometry=A.AccumulatorGeometry(segment=2048))
    print("\n  cost:", r["words"])
    assert r["cost_per_channel_s"] > 0


def test_disk_ring_round_trip(rf):
    from atk_diffusion.cyclo.ring import DiskIqBuffer, ring_path
    p = ring_path(rf, "rtlsdr_2400000_cu8")
    assert "ring" in p.parts
    buf = DiskIqBuffer(p, seconds=2.0, fs=1000.0, min_free_bytes=0)
    rng = np.random.default_rng(1)
    a = _noise(rng, 1500)
    b = _noise(rng, 1500)
    buf.push(a, t_end=1.5)
    buf.push(b, t_end=3.0)
    got, t0 = buf.window()
    assert got.size == 2000 and abs(t0 - 1.0) < 1e-9
    assert np.allclose(got, np.concatenate([a, b])[-2000:])
    buf.push(_noise(rng, 100), t_end=10.0)         # a gap restarts it
    assert buf.seconds == 0.1 and "gap" in buf.notes[-1]
    buf.close()
    try:
        DiskIqBuffer(p, seconds=1e6, fs=2.4e6)
    except ValueError as e:
        assert "maximum" in str(e)
    else:
        raise AssertionError("an oversize ring was not refused")
