"""The DF cell map on the card (Bill, 2026-12-04: "identify any areas where
we might bog down with a higher end receiver ... move onto GPU"). A numpy
stand-in for atk_gpu (the PFB twin behind atk_gpu.Pfb's resident calls)
drives `_cell_map_card` exactly as the card would: one PFB call per window,
the mean power line, the covariance of only the gated cells. Its map must
equal the dense CPU map — power everywhere, covariance on every gated cell —
every busy cell must be gated, and the bursts' bearings must agree."""

import sys
import types

import numpy as np
import pytest

from atk_diffusion.cyclo import hop_df as D
from atk_diffusion.cyclo import pfb as P


class _FakePfb:
    def __init__(self, fs, nchan, os_, K, atten, max_nel, max_n=0, ctx=None):
        self.p = P.NumpyPfb(fs, nchan, os_, K, atten, max_nel)
        self.Y = None
        self.R = None

    def process_raw_n(self, raws, fmt, nel, download=True):
        self.Y = np.asarray(self.p.process_n([np.asarray(r, np.complex64) for r in raws], nel), np.complex64)
        return self.Y.shape[2]

    def channel_power(self, nel, mean_only=False):
        p = np.mean(np.abs(self.Y) ** 2, axis=2)               # [nel, nchan]
        return (None if mean_only else p), p.mean(axis=0).astype(np.float32)

    def cov_reset(self, gate=None):
        self.R = None

    def cov_accumulate(self, gate=None):
        self.R = np.einsum("ekt,fkt->kef", self.Y, self.Y.conj())

    def cov_get_bins(self, nel, bins):
        return self.R[np.asarray(bins)].astype(np.complex64)

    def close(self):
        pass


@pytest.fixture
def fake_card(monkeypatch):
    mod = types.ModuleType("atk_gpu")
    mod.available = lambda: (True, "")
    mod.load = lambda: types.SimpleNamespace(atkgpu_pfb_cov_get_bins=True)
    mod.Pfb = _FakePfb
    monkeypatch.setitem(sys.modules, "atk_gpu", mod)
    from atk_diffusion.cyclo import gpu as G
    monkeypatch.setattr(G, "_load", lambda: None)
    monkeypatch.setattr(G, "read_tier", lambda *a, **k: {"tier": "open"})
    monkeypatch.setattr(G, "tier_budget_mb", lambda *a, **k: 4096.0)
    monkeypatch.setattr(G, "_ctx", lambda b: None)
    return mod


def test_card_map_equals_the_dense_map_on_every_gated_cell(fake_card):
    pytest.importorskip("scipy")
    fs, centre = 400_000.0, 100e6
    man, geo, _w = D.make_array({"n": 5, "radius_m": 0.18})
    X, truth = D.scripted_array(fs, 0.6, centre, 40.0, 6.0, order="random", manifold=man, seed=3, nel=5)
    cpu = D.cell_map(X, fs, centre, engine="numpy")
    card = D.cell_map(X, fs, centre, engine="gpu")
    assert card.engine == "gpu" and "on the card" in card.words
    W = min(cpu.power.shape[0], card.power.shape[0])
    assert W >= cpu.power.shape[0] - 1
    np.testing.assert_allclose(card.power[:W], cpu.power[:W], rtol=2e-4, atol=1e-9)
    assert card.R_cells, "nothing passed the gate"
    for (w, c), R in card.R_cells.items():
        if w < W:
            np.testing.assert_allclose(R, cpu.R[w, c], rtol=2e-3, atol=1e-6 * np.abs(cpu.R[w, c]).max())
    mask, _sig, _fl = D.busy(cpu)
    missed = [(w, c) for w, c in zip(*np.nonzero(mask[:W])) if (int(w), int(c)) not in card.R_cells]
    assert len(missed) <= 0.02 * max(1, mask[:W].sum()), f"{len(missed)} busy cells not gated"
    gated_frac = len(card.R_cells) / (W * card.power.shape[1])
    assert gated_frac < 0.25, gated_frac                    # the point: most cells never cross the bus
    bc = D.df_bursts(cpu, man, geo)
    bg = D.df_bursts(card, man, geo)
    assert len(bc) >= 5 and abs(len(bg) - len(bc)) <= 1
    a = np.array([b.theta_deg for b in bc[:len(bg)]])
    g = np.array([b.theta_deg for b in bg[:len(bc)]])
    d = (a - g + 180.0) % 360.0 - 180.0
    assert np.median(np.abs(d)) < 0.5 and np.median(np.abs((g - 40.0 + 180) % 360 - 180)) < 3.0


def test_auto_uses_the_card_only_for_wide_inputs(fake_card, monkeypatch):
    called = []
    real = D._cell_map_card
    monkeypatch.setattr(D, "_cell_map_card", lambda *a, **k: called.append(1) or real(*a, **k))
    X = (np.random.default_rng(0).standard_normal((2, 40_000)) * (1 + 0j)).astype(np.complex64)
    D.cell_map(X, 400_000.0, 1e8, engine="auto")
    assert not called                                       # 0.8 MS/s: the CPU is fine
