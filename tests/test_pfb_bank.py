"""The survey's channelizer is Bill's PFB (atkdsp §28b): the vectorised
numpy twin against atkdsp.reference.Pfb, the half-overlapped grid, the
seamless engine move. numpy only; the C and card engines are checked by
pfb_bank_referee.bat."""

import numpy as np
import pytest

from atk_diffusion.cyclo import pfb as P


def _noise(n, seed=3):
    r = np.random.default_rng(seed)
    return (r.standard_normal(n) + 1j * r.standard_normal(n)).astype(np.complex64)


def test_prototype_and_twin_match_reference():
    _mod, ref, _why = P.atkdsp_modules()
    if ref is None:
        pytest.skip("atkdsp.reference is not importable here")
    assert np.allclose(P.prototype(24, 12, 80.0), ref.pfb_prototype(24, 12, 80.0), atol=1e-15)
    fs, nchan, os_ = 48_000.0, 24, 3
    x0, x1 = _noise(5000, 1), _noise(5000, 2)
    a = ref.Pfb(fs, nchan, os_, 12, 80.0, max_nel=2)
    b = P.NumpyPfb(fs, nchan, os_, 12, 80.0, max_nel=2, chunk_hops=7)
    outs_a, outs_b = [], []
    s = 0
    for n in (1, 13, 999, 8, 2000, 1979):          # uneven blocks, some < one hop
        outs_a.append(a.process_n([x0[s:s + n], x1[s:s + n]], 2))
        outs_b.append(b.process_n([x0[s:s + n], x1[s:s + n]], 2))
        assert outs_a[-1].shape == outs_b[-1].shape
        s += n
    A = np.concatenate(outs_a, axis=2)
    B = np.concatenate(outs_b, axis=2)
    rms = np.sqrt(np.mean(np.abs(A) ** 2))
    assert A.shape[2] == 5000 // 8
    assert np.max(np.abs(A - B)) < 2e-5 * max(rms, 1.0) + 1e-5


def test_half_overlapped_grid_and_tone():
    fs = 400_000.0
    bank = P.ChannelBank(fs, 12_500.0, engine="numpy")
    assert bank.nchan == 32 * 1 or bank.nchan % 3 == 0
    d = np.diff(bank.centres)
    assert np.allclose(d, bank.spacing / 2)                  # half-overlapped
    assert abs(bank.fs_out - 3 * bank.spacing) < 1e-6
    # a tone 1 kHz above the half-step channel at +s/2 comes out there at +1 kHz
    f = 0.5 * bank.spacing + 1000.0
    n = np.arange(80_000)
    x = np.exp(2j * np.pi * f * n / fs).astype(np.complex64)
    Y = np.concatenate([bank.push(x[:30_001]), bank.push(x[30_001:])], axis=1)
    c = int(np.argmin(np.abs(bank.centres - 0.5 * bank.spacing)))
    p = np.mean(np.abs(Y[:, 200:]) ** 2, axis=1)
    assert int(np.argmax(p)) == c
    y = Y[c, 200:]
    df = np.angle(np.mean(y[1:] * np.conj(y[:-1]))) * bank.fs_out / (2 * np.pi)
    assert abs(df - 1000.0) < 5.0                            # phase-continuous, true baseband


def test_chunking_is_invisible():
    fs = 192_000.0
    x = _noise(40_000)
    a = P.ChannelBank(fs, 12_000.0, engine="numpy")
    b = P.ChannelBank(fs, 12_000.0, engine="numpy")
    Ya = a.push(x)
    Yb = np.concatenate([b.push(x[s:s + 777]) for s in range(0, x.size, 777)], axis=1)
    assert Ya.shape == Yb.shape and np.max(np.abs(Ya - Yb)) < 1e-4


def test_move_is_seamless():
    fs = 192_000.0
    x = _noise(60_000, 9)
    a = P.ChannelBank(fs, 12_000.0, engine="numpy")
    Ya = a.push(x)
    b = P.ChannelBank(fs, 12_000.0, engine="numpy")
    parts = [b.push(x[:23_456])]
    b.move_to("numpy", why="test")
    parts.append(b.push(x[23_456:]))
    Yb = np.concatenate(parts, axis=1)
    assert Yb.shape == Ya.shape
    assert np.max(np.abs(Ya - Yb)) < 1e-4
    assert b.moves and b.moves[-1][2] == "test"


def test_auto_falls_back_with_words():
    bank = P.ChannelBank(2.4e6, 12_500.0)
    assert bank.engine in ("gpu", "atkdsp", "numpy")
    assert "Bill's PFB" in bank.engine_words
    assert bank.channels > 300


def _tone_pair(fs, f, n, phase):
    t = np.arange(n)
    x = np.exp(2j * np.pi * f * t / fs).astype(np.complex64)
    return x, (x * np.exp(1j * phase)).astype(np.complex64)


@pytest.mark.parametrize("engine", ["numpy", "atkdsp"])
def test_target_channel_pair_stays_coherent(engine):
    fs = 400_000.0
    if engine == "atkdsp":
        mod, _ref, why = P.atkdsp_modules()
        if mod is None or not hasattr(mod, "Osx"):
            pytest.skip(f"atkdsp library not here: {why}")
    tc = P.TargetChannel(fs, 12_500.0, 0.0, nel=2, engine="auto" if engine == "atkdsp" else "numpy")
    assert tc.engine == engine
    x, xb = _tone_pair(fs, 1_000.0, 300_000, 0.7)
    a, b, s = [], [], 0
    for k in (1, 4999, 77_777, 123, 117_100, 100_000):
        r = tc.push([x[s:s + k], xb[s:s + k]])
        assert r[0].size == r[1].size
        a.append(r[0]); b.append(r[1]); s += k
    a, b = np.concatenate(a)[2000:], np.concatenate(b)[2000:]
    df = np.angle(np.mean(a[1:] * np.conj(a[:-1]))) * tc.fs_out / (2 * np.pi)
    assert abs(df - 1000.0) < 2.0
    assert abs(np.angle(np.mean(b * np.conj(a))) - 0.7) < 1e-3
    assert tc.fs_out >= 2.5 * 12_500.0
