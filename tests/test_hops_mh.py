# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""MH of the multi-waterfall plan: learn a hopper's symbol rate across the
channels, follow its hops, dehop it. numpy only."""

from __future__ import annotations

import math

import numpy as np

from atk_diffusion.cyclo import hops as H
from atk_diffusion.detect import significance as S
from helpers_cyclo import linmod

FS = 400_000.0
RATE = 5_000.0
HOPSET = [k * 25e3 for k in range(-6, 7) if k != 0]       # 12 channels on a 25 kHz grid


def hopper(n, snr_db, hop_rate=50.0, seed=0):
    """BPSK (RRC 0.35) at RATE, a new channel every 1/hop_rate s; returns
    (x, truth [(t0, t1, centre_hz)])."""
    rng = np.random.default_rng(seed)
    dwell = int(FS / hop_rate)
    x = np.zeros(n, complex)
    truth = []
    amp = math.sqrt(10 ** (snr_db / 10) * 1.35 * RATE / FS)
    for s0 in range(0, n - dwell + 1, dwell):
        fc = float(rng.choice(HOPSET))
        seg = linmod("bpsk", FS, RATE, dwell + 400, rng, beta=0.35)[200:200 + dwell]
        x[s0:s0 + dwell] = amp * seg * np.exp(2j * np.pi * fc * (s0 + np.arange(dwell)) / FS)
        truth.append((s0 / FS, (s0 + dwell) / FS, fc))
    x += (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
    return x.astype(np.complex64), truth


def test_rate_null_on_noise():
    tails = []
    for seed in range(2):
        x, _ = hopper(int(FS * 5), -300.0, seed=seed)
        Y, chz = H._channelise(x, FS, 25e3, signal_bw_hz=12.5e3)
        lr = H.learn_rate(Y, chz.fs_out, 1024, alpha_max_hz=12.5e3)
        assert lr["rate_hz"] == 0.0
        a = lr["alphas"]
        tails.append(lr["profile"][(a >= 300) & (a <= 12.5e3)])
    for lv, (got, want) in S.tail_check(np.concatenate(tails), (1.0, 2.0)).items():
        assert got < 1.6 * want, (lv, got, want)


def test_hopper_below_the_per_cell_floor_is_followed_and_dehopped():
    """The acceptance, at +3 dB in-band: a single spectrogram cell of a hop
    clears a 1e-3 known-floor line only ~10 % of the time (below the energy
    floor on the waterfall), yet the rate is learned across all hops, the
    hop sequence comes back, and the dehopped record beats any single hop."""
    snr = 10 ** (3.0 / 10)
    pd_cell = math.exp(-math.log(1e3) / (1 + snr))
    assert pd_cell < 0.15
    x, truth = hopper(int(FS * 12), 3.0, seed=2)
    rep = H.hop_survey(x, FS, 25e3)
    acc = H.hop_accuracy(rep.hops, truth)
    print(f"\n  per-cell Pd {pd_cell:.2f}; {rep.words()}\n  accuracy {acc}")
    assert abs(rep.rate_hz - RATE) < 5.0, rep.rate_hz
    assert acc["hit_rate"] >= 0.8 and acc["seen_rate"] >= 0.95 and acc["false_rate"] <= 0.05
    assert set(rep.hopset_hz) <= set(HOPSET) and len(rep.hopset_hz) == len(HOPSET)
    assert abs(rep.hop_rate_hz - 50.0) < 5.0
    assert rep.dehop_significance > rep.best_single_hop_significance + 5


def test_nothing_hopping_says_so():
    x, _ = hopper(int(FS * 3), -300.0, seed=4)
    rep = H.hop_survey(x, FS, 25e3)
    assert rep.rate_hz == 0.0 and not rep.hops and "no hopper" in rep.words()
