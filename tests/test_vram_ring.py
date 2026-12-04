"""The VRAM ring as an IqBuffer (Bill, 2026-12-04, for the bladeRF): the
disk ring's behaviour — stream times, wrap, restarts on a gap or a retune —
with the samples in a ring of the radio's own format. No card here: a numpy
stand-in with atk_gpu.ring.Ring's interface; the card itself is refereed by
atk_gpu's tests/test_ring.py (mg_cyclic.bat)."""

import numpy as np
import pytest

from atk_diffusion.cyclo import vram_ring as V


class FakeRing:
    BPS = {"cu8": 2, "ci8": 2, "ci16": 4, "ci16q11": 4, "cf32": 8}

    def __init__(self, cap, fmt):
        self.cap, self.fmt, self.total = cap, fmt, 0
        self.buf = np.zeros(cap * self.BPS[fmt], np.uint8)

    def reset(self):
        self.total = 0

    def write(self, raw):
        b = np.asarray(raw).view(np.uint8).ravel()
        bps = self.BPS[self.fmt]
        for i in range(b.size // bps):
            pos = (self.total % self.cap) * bps
            self.buf[pos:pos + bps] = b[i * bps:(i + 1) * bps]
            self.total += 1
        return self.total

    def span(self):
        return max(0, self.total - self.cap), self.total

    def read(self, start, n):
        a, b = self.span()
        assert a <= start and start + n <= b
        bps = self.BPS[self.fmt]
        idx = (np.arange(start, start + n) % self.cap)
        raw = np.stack([self.buf[i * bps:(i + 1) * bps] for i in idx]).ravel()
        if self.fmt == "ci16q11":
            v = raw.view(np.int16).astype(np.float32) / 2048.0
        else:
            v = raw.view(np.float32)
        return (v[0::2] + 1j * v[1::2]).astype(np.complex64)

    def pfb_process(self, pfb, start, n, download=True):
        y = pfb.process(self.read(start, n))
        return y if download else y.shape[1]

    def close(self):
        pass


def _fake_rings(pfb, rings, start, n, download=True):
    y = pfb.process_n([r.read(start, n) for r in rings], len(rings)) if len(rings) > 1 else pfb.process(rings[0].read(start, n))[None]
    return y if download else y.shape[-1]


def _buf(seconds=1.0, fs=10_000.0, fmt="ci16q11", channels=1):
    return V.VramIqBuffer(seconds, fs, fmt, channels=channels, ring_factory=lambda cap, f: FakeRing(cap, f),
                          rings_processor=_fake_rings)


def _x(n, seed=1):
    r = np.random.default_rng(seed)
    return (np.round((r.uniform(-1, 1, n) + 1j * r.uniform(-1, 1, n)) * 2048) / 2048).astype(np.complex64)


def test_push_window_and_the_wrap():
    b = _buf()
    x = _x(25_000)
    for i in range(0, 25_000, 3_000):                       # 2.5 s into a 1 s ring
        blk = x[i:i + 3_000]
        b.push(blk, (i + blk.size) / 10_000.0)
    a, e = b.span()
    assert abs(a - 1.5) < 1e-9 and abs(e - 2.5) < 1e-9 and abs(b.seconds - 1.0) < 1e-9
    got, ts = b.window(1.7, 2.2)
    assert abs(ts - 1.7) < 1e-9 and np.array_equal(got, x[17_000:22_000])


def test_raw_push_is_the_radios_bytes():
    b = _buf()
    raw = np.random.default_rng(2).integers(-2048, 2048, size=2 * 5_000, dtype=np.int16)
    b.push_raw(raw.tobytes(), 0.5)
    got = b.get()
    ref = ((raw[0::2] + 1j * raw[1::2]) / 2048.0).astype(np.complex64)
    assert np.array_equal(got, ref)


def test_gap_and_retune_restart_it_in_words():
    b = _buf()
    b.push(_x(2_000), 0.2, center_hz=100e6)
    b.push(_x(2_000, 3), 0.7, center_hz=100e6)               # a 0.3 s gap
    assert "gap" in b.notes[-1] and abs(b.seconds - 0.2) < 1e-9
    b.push(_x(1_000, 4), 0.8, center_hz=101e6)
    assert "retuned" in b.notes[-1] and abs(b.seconds - 0.1) < 1e-9


def test_channelize_from_the_past():
    import atk_diffusion.cyclo.pfb as P
    b = _buf(seconds=2.0, fs=96_000.0, fmt="cf32")
    x = _x(4 * 96_000, 5)
    for i in range(0, x.size, 48_000):
        b.push(x[i:i + 48_000], (i + 48_000) / 96_000.0)
    pfb = P.NumpyPfb(96_000.0, 32, 2, 12, 80.0, 1)
    pfb.max_n = 20_000
    y, ts = b.channelize(pfb, 2.5, 3.5)
    ref = P.NumpyPfb(96_000.0, 32, 2, 12, 80.0, 1).process(x[240_000:336_000])
    assert abs(ts - 2.5) < 1e-9 and y.shape == ref.shape and np.max(np.abs(y - ref)) < 1e-5


def test_four_channels_like_an_x410():
    b = _buf(seconds=0.5, channels=4)
    x = np.stack([_x(8_000, s) for s in range(4)])
    for i in range(0, 8_000, 2_500):
        b.push(x[:, i:i + 2_500], (i + x[:, i:i + 2_500].shape[1]) / 10_000.0)
    got, ts = b.window(0.4, 0.7)
    assert got.shape == (4, 3_000) and abs(ts - 0.4) < 1e-9 and np.array_equal(got, x[:, 4_000:7_000])
    raws = [_to for _to in (V._to_raw(x[c, :100], "ci16q11") for c in range(4))]
    b.push_raw(raws, 0.81)
    assert np.array_equal(b.get(0.8, 0.81), x[:, :100])
    with pytest.raises(ValueError):
        b.push_raw(raws[:3], 0.82)


def test_make_iq_ring_falls_back_to_disk_in_words(tmp_path):
    with pytest.raises(RuntimeError):
        V.make_iq_ring(1.0, 1e6)                             # no card here, and no profile
    from atk_diffusion.paths import RfData
    rf = RfData(tmp_path / "rf_data")
    rf.ensure() if hasattr(rf, "ensure") else None
    import atk_diffusion.cyclo.ring as R
    old, R.MIN_FREE_BYTES = R.MIN_FREE_BYTES, 0
    buf, words = V.make_iq_ring(0.5, 1e5, "ci16q11", rf=rf, profile="bladerf_100000_ci16")
    try:
        assert "on disk" in words and buf.capacity == 50_000
    finally:
        buf.close()
        R.MIN_FREE_BYTES = old
