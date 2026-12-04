"""The hop waterfall sees the whole row (2026-12-04). The first build took
one 1024-point frame per 10 ms row — at a wideband receiver's rate a short
hop between frames vanished. Rows now average their frames: every frame on
the card (atk_gpu's display chain, here a numpy stand-in), up to
CPU_FRAMES_PER_ROW on the CPU, with the coverage stated."""

import sys
import types

import numpy as np

from atk_diffusion.cyclo import hop_job as H


def _short_hop(fs=10e6, seconds=0.2, at=0.0537, dur=0.0004, f0=1.25e6, seed=1):
    r = np.random.default_rng(seed)
    n = int(fs * seconds)
    x = 0.05 * (r.standard_normal(n) + 1j * r.standard_normal(n))
    i0, i1 = int(at * fs), int((at + dur) * fs)
    x[i0:i1] += np.exp(2j * np.pi * f0 * np.arange(i1 - i0) / fs)
    return x.astype(np.complex64), fs, at, f0


def test_a_short_hop_between_frames_is_seen_on_the_cpu():
    x, fs, at, f0 = _short_hop()
    r = H.energy_rows(x, fs, 0.0, engine="cpu")
    assert r["engine"] == "cpu" and 0.3 < r["coverage"] <= 1.0
    row = int(np.argmin(np.abs(r["t"] - at)))
    col = int(np.argmin(np.abs(r["f"] - f0)))
    assert r["energy"][row, col] > 6.0                       # dB over that bin's median


class _FakeDisplay:
    def __init__(self, fs, nfft, hop, win, det, fmt, max_block=0, max_cols=0, ctx=None):
        self.nfft, self.win, self.buf = nfft, np.asarray(win, np.float32), []

    def set_avg(self, a):
        pass

    def push(self, x):
        self.buf.append(np.asarray(x))

    def row(self, cols=0, want=(), full=False):
        x = np.concatenate(self.buf)
        self.buf = []
        fr = x.reshape(-1, self.nfft)
        p = np.mean(np.abs(np.fft.fft(fr * self.win, axis=1)) ** 2, axis=0) / self.nfft ** 2
        return {"full": (10 * np.log10(np.fft.fftshift(p) + 1e-24)).astype(np.float32)}

    def close(self):
        pass


def test_the_card_route_averages_every_frame(monkeypatch):
    mod = types.ModuleType("atk_gpu")
    mod.available = lambda: (True, "")
    mod.Display = _FakeDisplay
    monkeypatch.setitem(sys.modules, "atk_gpu", mod)
    from atk_diffusion.cyclo import gpu as G
    monkeypatch.setattr(G, "_load", lambda: None)
    monkeypatch.setattr(G, "read_tier", lambda *a, **k: {"tier": "open"})
    monkeypatch.setattr(G, "tier_budget_mb", lambda *a, **k: 1536.0)
    monkeypatch.setattr(G, "_ctx", lambda b: None)
    x, fs, at, f0 = _short_hop(seed=2)
    r = H.energy_rows(x, fs, 0.0, engine="gpu")
    assert r["engine"] == "gpu" and r["coverage"] > 0.95
    row = int(np.argmin(np.abs(r["t"] - at)))
    col = int(np.argmin(np.abs(r["f"] - f0)))
    assert r["energy"][row, col] > 6.0
