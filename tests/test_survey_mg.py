# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""MG of the multi-waterfall plan, the parts that run without a card: the
streamed channelizer, the all-channel survey on the CPU, the tier watch,
and the pinned referee file matching this numpy. The card tests are in
atk_gpu (tests/test_cyclic_referee.py, mg_cyclic.bat)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from atk_diffusion.cyclo import gpu as G
from atk_diffusion.cyclo.proposer import channelise
from atk_diffusion.cyclo.survey import StreamChannelizer, Survey
from helpers_cyclo import linmod


def test_stream_channelizer_matches_one_shot():
    rng = np.random.default_rng(1)
    fs = 240_000.0
    x = (rng.standard_normal(60_000) + 1j * rng.standard_normal(60_000)).astype(np.complex64)
    Y1, c1, fs1, _ = channelise(x, fs, 6_250, 12_500, 7)
    sc = StreamChannelizer(fs, 6_250, 12_500, 7)
    parts = [sc.push(x[i:i + 7_777]) for i in range(0, x.size, 7_777)]
    Y2 = np.concatenate(parts, axis=1)
    assert np.allclose(c1, sc.centres) and fs1 == sc.fs_out
    k = Y2.shape[1]
    assert k > 0.9 * Y1.shape[1]
    err = np.max(np.abs(Y2 - Y1[:, :k])) / np.max(np.abs(Y1))
    assert err < 1e-5, err


def test_survey_finds_a_channel_on_the_cpu(tmp_path):
    rng = np.random.default_rng(2)
    fs = 240_000.0
    n = int(fs * 6)
    s = linmod("bpsk", fs, 4_800.0, n, rng, beta=0.35, fc=50_000.0)
    x = (np.sqrt(0.05) * s + (rng.standard_normal(n) + 1j * rng.standard_normal(n))
         / np.sqrt(2)).astype(np.complex64)
    sv = Survey(fs, 100e6, levels_s=(0.25, 4.0), engine="cpu",
                tier_file=tmp_path / "none.json")
    assert sv.engine == "cpu" and "CPU" in sv.engine_words
    for i in range(0, n, 48_000):
        sv.push(x[i:i + 48_000])
    cand = sv.candidates(4.0)
    assert cand, "nothing found"
    best = cand[0]
    assert abs(best["centre_hz"] - (100e6 + 50_000.0)) < 12_500, best
    st = sv.status()
    assert st["channels"] == sv.chz.channels and st["load"] > 0 and "channels" in st["words"]
    rows = sv.rows(4.0)
    assert rows.shape[0] == sv.chz.channels
    print("\n ", st["words"])


def test_tier_watch_steps_down_at_once_and_up_after_dwell(tmp_path):
    p = tmp_path / "tier.json"
    w = G.TierWatch(p, poll_s=0.0, up_dwell_s=30.0)
    t0 = time.time()

    def at(t, tier):
        p.write_text(json.dumps({"tier": tier, "why": tier, "t": t}))
        return w.poll(t)

    assert at(t0, "open") == ""                  # up waits for the dwell
    assert at(t0 + 15, "open") == "" and w.tier == "floor"
    assert at(t0 + 31, "open") == "up" and w.tier == "open"
    assert at(t0 + 32, "floor") == "down" and w.tier == "floor"   # down at once
    assert at(t0 + 33, "cpu") == "down" and w.tier == "cpu"
    # stale file reads as floor; missing file reads as floor
    assert G.read_tier(p, t0 + 100)["tier"] == "floor"
    assert G.read_tier(tmp_path / "nope.json")["tier"] == "floor"
    assert G.tier_budget_mb("open", free_mb=5000) == 5000 - G.HEADROOM_MB


def test_make_pyramid_falls_back_with_a_reason():
    p, words = G.make_pyramid(30_000.0, (0.25, 1.0), channels=3)
    ok, _why = G.card_status()
    if not ok:
        assert p.engine == "cpu" and words.startswith("CPU")
    p2, w2 = G.make_pyramid(30_000.0, (0.25,), channels=1, tier="cpu")
    assert p2.engine == "cpu" and "off the card" in w2


def test_pinned_referee_matches_this_numpy():
    """atk_gpu's referee file must be what THIS numpy produces (else the
    card is being judged against stale numbers)."""
    from atk_diffusion.paths import toolkit_root
    f = toolkit_root().parent / "atk_gpu" / "tests" / "data" / "cyc_referee.npz"
    if not f.exists():
        pytest.skip("atk_gpu is not beside the toolkit")
    z = np.load(f)
    fresh = G.referee_data()
    for k in ("stats", "sums", "best", "lag0", "windows", "scale"):
        assert np.allclose(z[k], fresh[k], rtol=1e-6, atol=1e-7), k


def test_survey_runs_on_bills_pfb_and_keeps_the_wola_option(tmp_path):
    from atk_diffusion.cyclo.pfb import ChannelBank
    fs = 400_000.0
    sv = Survey(fs, 0.0, levels_s=(0.25,), engine="cpu", tier_file=tmp_path / "none.json")
    assert isinstance(sv.chz, ChannelBank) and sv.chz.engine in ("atkdsp", "numpy")
    st = sv.status()
    assert st["channelizer"] == sv.chz.engine and "Bill's PFB" in st["words"]
    assert np.allclose(np.diff(sv.chz.centres), sv.chz.spacing / 2)
    sv.push(np.zeros(20_000, np.complex64))
    old = Survey(fs, 0.0, levels_s=(0.25,), engine="cpu", tier_file=tmp_path / "none.json",
                 channelizer="wola")
    assert isinstance(old.chz, StreamChannelizer)
    assert "WOLA" in old.status()["words"]
