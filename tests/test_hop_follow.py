"""Learning a hopper's pattern and following it (Bill, 2026-12-04): the
timing and the order scored on hops never seen; follow mode keeps only the
predicted channel, verifies it, stitches one signal, and says when it loses
lock. numpy only."""

import json

import numpy as np

from atk_diffusion.cyclo import hop_job as J
from atk_diffusion.cyclo import hop_predict as HP

HS = [k * 25e3 for k in range(-6, 7) if k]


def _hops(order_fn, n=200, period=0.02, miss=0.1, jit=0.0005, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        if rng.random() < miss:
            continue
        t0 = 0.003 + k * period + rng.normal(0, jit)
        out.append({"t0": t0, "t1": t0 + 0.9 * period, "centre_hz": HS[order_fn(k, rng)]})
    return out


def test_cycle_step_and_random_orders():
    cyc = list(np.random.default_rng(9).permutation(12)) * 2
    p = HP.learn(_hops(lambda k, r: cyc[k % 24]))
    assert p.model == "cycle" and p.predictable and p.regular and len(p.cycle) in (12, 24)
    assert abs(p.period_s - 0.02) < 2e-5
    s = HP.learn(_hops(lambda k, r: (3 + 5 * k) % 12))
    assert s.model == "step" and s.step in (5, -7) and s.predictable
    r = HP.learn(_hops(lambda k, r_: int(r_.integers(12))))
    assert not r.predictable and r.score < 0.3 and "NOT predictable" in r.words()
    assert not HP.learn(_hops(lambda k, r_: 0, n=8)).period_s


def test_follow_a_cycle_end_to_end(tmp_path):
    res = J.run(J.HopSpec(source="scripted", out_dir=str(tmp_path), seconds=6.0, snr_db=3.0,
                          order="cycle", follow=True, follow_s=6.0))
    assert res["pattern"]["predictable"] and res["pattern"]["regular"]
    assert abs(res["pattern"]["period_s"] - 0.02) < 1e-4
    f = res["follow"]
    assert f["verified_frac"] > 0.9 and f["truth_right"] >= 0.95 * f["truth_tested"] > 0
    assert f["followed_bytes"] < 0.2 * f["wideband_bytes"]
    meta = json.loads((tmp_path / "followed.sigmf-meta").read_text())
    assert meta["global"]["core:sample_rate"] == res["fs_dehop"]
    assert len(meta["annotations"]) == f["slots"] - f["unpredicted"]
    n = (tmp_path / "followed.sigmf-data").stat().st_size // 8
    assert n == f["written_samples"] and "LOST" not in f["words"]


def test_random_order_is_not_followed(tmp_path):
    res = J.run(J.HopSpec(source="scripted", out_dir=str(tmp_path), seconds=5.0, snr_db=3.0,
                          order="random", follow=True, follow_s=2.0))
    assert not res["pattern"]["predictable"]
    assert res["follow"]["slots"] == 0 and res["follow"]["words"].startswith("not followed")


def test_follow_reports_a_lost_lock(tmp_path):
    """A pattern that predicts the wrong channels on a record of noise: eight
    empty predicted hops in a row and following stops, saying so."""
    from atk_diffusion.cyclo.hops import _channelise
    fs = 400_000.0
    rng = np.random.default_rng(3)
    n = int(fs * 2)
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)
    Y, chz = _channelise(x, fs, 25e3, 0.45, 12.5e3)
    pat = HP.HopPattern(period_s=0.02, phase_s=0.0, dwell_s=0.02, hopset_hz=HS, regular=True,
                        model="step", step=1, predictable=True)
    more = (((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64),)
    st = J.follow(pat, Y, chz, chz.centres, chz.fs_out, fs, iter(more), tmp_path, 12.5e3)
    assert "LOST LOCK" in st["words"] or st["slots"] <= 10
    assert st["verified"] < 3
