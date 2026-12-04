"""TargetChannel on the card (atk_gpu §34) — the toolkit's half: the taps,
decimation and tuning handed to the card are exactly what atkdsp's C Osx
uses (a numpy stand-in for the card, fed those parameters, matches the real
atkdsp library's TargetChannel); "auto" moves to the card only above
CARD_MIN_RATE; raw input converts with atk_gpu's scales. The card itself is
refereed by atk_gpu's tests/test_osx_referee.py."""

import math

import numpy as np
import pytest

from atk_diffusion.cyclo import pfb as P


def _osx_twin(xs, fs, nfft, taps, offset, decim):
    ov = nfft // 2
    hop = nfft - ov
    M, ovd = nfft // decim, ov // decim
    s = math.floor(offset / fs * nfft + 0.5)
    sh, delta = s % nfft, offset - s * fs / nfft
    hp = np.zeros(nfft, np.complex64)
    hp[: taps.size] = taps
    H = np.fft.fft(hp)
    outs = []
    for x in xs:
        st = np.concatenate([np.zeros(ov, np.complex64), x])
        res = []
        for i in range(x.size // hop):
            X = np.fft.fft(st[i * hop:i * hop + nfft])
            k = np.arange(M)
            Yf = sum(X[(k + j * M + sh) % nfft] * H[k + j * M] for j in range(decim))
            y = np.fft.ifft(Yf) / decim
            a0 = ((sh * (i * hop - ov)) % nfft) / nfft
            nabs = i * hop + np.arange(M - ovd) * decim
            res.append(y[ovd:] * np.exp(-2j * np.pi * (a0 + delta * nabs / fs)))
        outs.append(np.concatenate(res).astype(np.complex64))
    return np.stack(outs)


class FakeCardOsx:
    def __init__(self, fs, nfft, taps, offset, decim, nel):
        self.a = (fs, nfft, taps, offset, decim)
        self.out_rate = fs / decim
        self.buf = None
        self.sent = 0

    def process_n(self, xs):
        xs = [np.asarray(x, np.complex64) for x in xs]
        self.buf = xs if self.buf is None else [np.concatenate([b, x]) for b, x in zip(self.buf, xs)]
        y = _osx_twin(self.buf, *self.a)
        out = y[:, self.sent:]
        self.sent = y.shape[1]
        return out

    def reset(self):
        self.buf, self.sent = None, 0

    def close(self):
        pass


def _need_atkdsp():
    mod, _ref, why = P.atkdsp_modules()
    if mod is None or not hasattr(mod, "Osx"):
        pytest.skip(f"atkdsp library not loadable here: {why}")


def test_card_parameters_are_the_c_osx_parameters(monkeypatch):
    _need_atkdsp()
    fs, bw, off = 4_000_000.0, 50_000.0, -812_500.0

    def fake_open(fs_, nfft, bw_, offset, decim, nel, atten_db, engine, max_n=1 << 22):
        return FakeCardOsx(fs_, nfft, P.osx_taps(fs_, bw_, decim, nfft, atten_db), offset, decim, nel), "fake card"
    monkeypatch.setattr(P, "_open_card_osx", fake_open)
    r = np.random.default_rng(2)
    n = 120_000
    t = np.arange(n) / fs
    xs = [(np.exp(2j * np.pi * (off + 9_000.0 + 500 * e) * t)
           + 0.2 * (r.standard_normal(n) + 1j * r.standard_normal(n))).astype(np.complex64) for e in range(2)]
    card = P.TargetChannel(fs, bw, off, nel=2, engine="gpu")
    cpu = P.TargetChannel(fs, bw, off, nel=2, engine="atkdsp")
    assert card.engine == "gpu" and cpu.engine == "atkdsp" and card.fs_out == cpu.fs_out
    a = card.push(xs)
    b = cpu.push(xs)
    for ya, yb in zip(a, b):
        m = min(ya.size, yb.size)
        assert m > 1000 and abs(ya.size - yb.size) <= 1
        assert np.max(np.abs(ya[:m] - yb[:m])) / np.max(np.abs(yb[:m])) < 1e-4


def test_auto_stays_on_the_cpu_below_the_card_rate(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the card was tried below CARD_MIN_RATE")
    monkeypatch.setattr(P, "_open_card_osx", boom)
    tc = P.TargetChannel(2_400_000.0, 25_000.0, 100_000.0, nel=2, engine="auto")
    assert tc.engine in ("atkdsp", "numpy")


def test_auto_says_why_when_the_card_is_not_there(monkeypatch):
    monkeypatch.setattr(P, "_open_card_osx", lambda *a, **k: (None, "no card in this test"))
    tc = P.TargetChannel(61.44e6, 200_000.0, 1e6, nel=1, engine="auto")
    assert tc.engine in ("atkdsp", "numpy")
    if tc.engine == "numpy":
        assert "no card in this test" in tc.engine_words


def test_raw_push_without_the_card_uses_the_cards_scales():
    raw = np.random.default_rng(4).integers(-2048, 2048, size=2 * 50_000, dtype=np.int16)
    a = P.TargetChannel(1e6, 20_000.0, 50_000.0, engine="numpy")
    b = P.TargetChannel(1e6, 20_000.0, 50_000.0, engine="numpy")
    ya = a.push_raw([raw], "ci16q11")[0]
    yb = b.push([((raw[0::2] + 1j * raw[1::2]) / 2048.0).astype(np.complex64)])[0]
    assert np.array_equal(ya, yb)
