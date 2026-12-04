"""M6's independent receivers, end to end: two SEPARATE receivers (no shared
clock) aligned segment by segment by the delay × offset search, coherent
within a segment and incoherent across; the null on oversampled channel
data (the bug found 2026-12-04); the Dwell with a scripted independent pair.
numpy only."""

import numpy as np

from atk_diffusion.detect import xcorr as X


def _lowpass(x, keep=0.35):
    X_ = np.fft.fft(x)
    f = np.fft.fftfreq(x.size)
    X_[np.abs(f) > keep / 2] = 0
    return np.fft.ifft(X_).astype(np.complex64)


def _pair(fs, secs, snr_db, delay, off, seed=1, oversample=True):
    r = np.random.default_rng(seed)
    N = int(fs * secs)
    cn = lambda n: (r.standard_normal(n) + 1j * r.standard_normal(n)) / np.sqrt(2)  # noqa: E731
    sig = np.sqrt(10 ** (snr_db / 10)) * cn(N + 64)
    a = sig[64:64 + N] + cn(N)
    b = sig[64 - delay:64 - delay + N] * np.exp(2j * np.pi * off * np.arange(N) / fs) + cn(N)
    if oversample:                                   # what a channel cut looks like
        a, b = _lowpass(a), _lowpass(b)
    return a.astype(np.complex64), b.astype(np.complex64)


def test_finds_the_delay_and_the_clock_offset():
    fs = 20_000.0
    a, b = _pair(fs, 2.0, -4.0, 9, 37.0)
    ip = X.IndependentPair(fs, 0.25, 32, 200.0)
    sc = X.SegmentCoherence(fs, 128)
    for s in range(0, a.size, 3_000):
        for xa, xb in ip.push(a[s:s + 3_000], b[s:s + 3_000]):
            sc.push(xa, xb)
    good = [h for h in ip.history if h["significance"] >= 3]
    assert ip.S >= 5 and len(good) >= 5, ip.history
    assert all(abs(h["lag"] - 9) <= 1 for h in good)
    assert all(abs(h["doppler_hz"] - 37.0) <= 2 * ip.step for h in good)
    assert ip.significance > 10 and sc.significance().max() > 5
    assert "clock offset" in ip.words()


def test_oversampled_noise_does_not_align():
    fs = 20_000.0
    a, b = _pair(fs, 1.5, -300.0, 9, 37.0, seed=3)
    ip = X.IndependentPair(fs, 0.25, 32, 200.0)
    ip.push(a, b)
    assert ip.S == 0, ip.history
    assert max(h["significance"] for h in ip.history) < 3


def test_segment_coherence_null_is_calibrated():
    fs = 20_000.0
    r = np.random.default_rng(7)
    vals = []
    for _ in range(30):
        sc = X.SegmentCoherence(fs, 64)
        for _s in range(4):
            a = (r.standard_normal(4096) + 1j * r.standard_normal(4096)).astype(np.complex64)
            b = (r.standard_normal(4096) + 1j * r.standard_normal(4096)).astype(np.complex64)
            sc.push(a, b)
        vals.append(sc.significance())
    v = np.concatenate(vals)
    assert np.mean(v > 2.0) < 2.5 * 1e-2           # about 1 % above 2 on noise


def test_dwell_with_a_scripted_independent_pair(tmp_path):
    from atk_diffusion.cyclo import dwell as D
    spec = D.DwellSpec(profile="scripted_100000_cf32", center_hz=462.5625e6, bandwidth_hz=12_500.0,
                       input_fs=100_000.0, duration_s=4.0, source="scripted", fmt="cf32x2",
                       out_dir=str(tmp_path), record=False, snr_db=-6.0, pair=True,
                       pair_mode="independent", pair_delay_s=0.0003, pair_offset_hz=-73.0,
                       max_offset_hz=300.0)
    res = D.run(spec)
    ind = res["xcorr"]["independent"]
    assert ind["aligned"] >= 3, ind
    good = [h for h in ind["history"] if h["significance"] >= 3]
    assert all(abs(h["doppler_hz"] + 73.0) < 3.0 for h in good)
    assert "independent pair" in res["words"]
