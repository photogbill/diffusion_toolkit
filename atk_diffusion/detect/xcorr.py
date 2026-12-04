# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Cross-correlation — two receivers, one signal (ATK multi-waterfall plan, M6).

The signal is common to both receivers; each receiver's own noise is not,
and averages away in their cross product. What both antennas hear (the
environment, a common interferer, the other receiver's leakage) does NOT
average away — that is the limit, and the page says so.

  * COHERENT CHANNELS (a KrakenSDR: one clock, phase-calibrated):
    `CrossAccumulator` — the averaged cross spectrum S_xy and the coherence
    |S_xy|² / (S_xx·S_yy) per bin, accumulating (its own calming waterfall),
    with the magnitude-squared-coherence null (M0: (1 − γ²)^(K−1));
    `coherence_rows` — the stack's `xcorr` channel on the tile grid;
    `cross_slice` — the cross-SCF at one α, for cyclic features both share.
  * INDEPENDENT RECEIVERS (two SDRs; SpyServer or Kiwi through RF Hive;
    atk_client nodes): `align` — a delay × Doppler search with RF Hive's
    cross-ambiguity function (`atk.core.hive.caf.caf`, REUSED: passed in, or
    imported when ATK is importable; without it only a zero-Doppler delay
    search is possible, and the result says so), then `integrate_segments` —
    coherent within each gap-free segment, incoherent (magnitudes) across
    segments: every network gap starts a new segment. GPS time where a
    source has it narrows the delay search (`max_lag`); without it the
    search is wider and costs a higher threshold, said in the result.

THE MEASUREMENT (`simulate_pd`): two simulated receivers with independent
noise, a common (noise-like) signal and a stated fraction ρ of common
environmental noise: Pd against SNR at a fixed false-alarm rate for one
receiver (an energy detector with a known floor), the coherent pair
(Re Σ a·b* with the common noise's known bias removed) and the independent
pair (max over a delay × Doppler grid). Theory for the coherent pair
against one receiver, at equal per-receiver SNR:

        gain = 5·log10( 2 / (1 + ρ²) )  dB      (1.5 dB at ρ = 0, 0 at ρ = 1)

— the pair halves the variance of its statistic only as far as the noise
is independent. That is the honest size of the lever: two receivers do not
"cancel the noise floor"; they buy about 1.5 dB and, more usefully, a
statistic that needs no knowledge of either receiver's floor.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from atk_diffusion.detect import significance as _sig

log = logging.getLogger(__name__)


def theory_gain_db(rho: float) -> float:
    """The coherent pair's gain over one receiver for common-noise fraction ρ."""
    return 5.0 * math.log10(2.0 / (1.0 + float(rho) ** 2))


# ---------------------------------------------------------------------------
# coherent channels
# ---------------------------------------------------------------------------
class CrossAccumulator:
    """S_xy, S_xx, S_yy accumulated over frames; coherence and its
    significance per bin (fftshifted), the calming cross waterfall."""

    def __init__(self, fs: float, nfft: int = 256):
        self.fs = float(fs)
        self.nfft = int(nfft)
        self.win = np.hanning(self.nfft).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        n = self.nfft
        self.sxy = np.zeros(n, complex)
        self.sxx = np.zeros(n)
        self.syy = np.zeros(n)
        self.k = 0
        self._pa = np.zeros(0, np.complex64)
        self._pb = np.zeros(0, np.complex64)

    def push(self, a, b, carry: bool = True) -> int:
        """carry=False: a self-contained piece (an aligned segment of two
        separate receivers) — no frame may straddle its ends, or the steps
        where pieces join, the same in both, read as broadband coherence."""
        if not carry:
            self._pa = self._pa[:0]
            self._pb = self._pb[:0]
        a = np.concatenate([self._pa, np.asarray(a, np.complex64)])
        b = np.concatenate([self._pb, np.asarray(b, np.complex64)])
        m = min(a.size, b.size) // self.nfft
        if m:
            A = np.fft.fftshift(np.fft.fft(a[: m * self.nfft].reshape(m, -1) * self.win, axis=1), axes=1)
            B = np.fft.fftshift(np.fft.fft(b[: m * self.nfft].reshape(m, -1) * self.win, axis=1), axes=1)
            self.sxy += np.sum(A * np.conj(B), axis=0)
            self.sxx += np.sum(np.abs(A) ** 2, axis=0)
            self.syy += np.sum(np.abs(B) ** 2, axis=0)
            self.k += m
        self._pa = a[m * self.nfft:] if carry else a[:0]
        self._pb = b[m * self.nfft:] if carry else b[:0]
        return m

    def coherence(self) -> np.ndarray:
        return np.abs(self.sxy) / np.sqrt(np.maximum(self.sxx * self.syy, 1e-300))

    def significance(self) -> np.ndarray:
        """Per bin, the MSC null with K frames (non-overlapping Hann frames
        are close to independent)."""
        if self.k < 2:
            return np.zeros(self.nfft)
        return _sig.from_coherence(self.coherence(), self.k)

    def freqs(self) -> np.ndarray:
        return (np.arange(self.nfft) - self.nfft // 2) * self.fs / self.nfft


class SegmentCoherence:
    """Coherence for two SEPARATE receivers: coherent within each aligned
    segment, incoherent across (their clocks are not one clock, so the cross
    spectrum's phase is not the same from one segment to the next — summing
    it would cancel). Per segment and bin, −(K−1)·ln(1 − γ²) is exactly
    Exp(1) on noise (the MSC null, K frames); summed over S segments it is
    Gamma(S). The same face as CrossAccumulator (k, significance, freqs,
    push), so the Dwell draws either."""

    def __init__(self, fs: float, nfft: int = 256):
        self.fs = float(fs)
        self.nfft = int(nfft)
        self.win = np.hanning(self.nfft).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        self.sum = np.zeros(self.nfft)
        self.S = 0
        self.k = 0

    def push(self, a, b, carry: bool = False) -> int:
        """One aligned segment (carry is ignored: a segment never joins the next)."""
        a = np.asarray(a, np.complex64)
        b = np.asarray(b, np.complex64)
        m = min(a.size, b.size) // self.nfft
        if m < 2:
            return 0
        A = np.fft.fftshift(np.fft.fft(a[: m * self.nfft].reshape(m, -1) * self.win, axis=1), axes=1)
        B = np.fft.fftshift(np.fft.fft(b[: m * self.nfft].reshape(m, -1) * self.win, axis=1), axes=1)
        sxy = np.sum(A * np.conj(B), axis=0)
        sxx = np.sum(np.abs(A) ** 2, axis=0)
        syy = np.sum(np.abs(B) ** 2, axis=0)
        g2 = np.clip(np.abs(sxy) ** 2 / np.maximum(sxx * syy, 1e-300), 0.0, 1.0 - 1e-12)
        self.sum += -(m - 1) * np.log1p(-g2)
        self.S += 1
        self.k += m
        return m

    def significance(self) -> np.ndarray:
        if not self.S:
            return np.zeros(self.nfft)
        return _sig.from_known_floor(self.sum / self.S, float(self.S))

    def freqs(self) -> np.ndarray:
        return (np.arange(self.nfft) - self.nfft // 2) * self.fs / self.nfft


def coherence_rows(a, b, fs: float, rows: int, nfft: int) -> np.ndarray:
    """The stack's `xcorr` channel: [rows, nfft] significance of the
    coherence within each row (the tile grid's frequency bins)."""
    a = np.asarray(a, np.complex64)
    b = np.asarray(b, np.complex64)
    n = min(a.size, b.size)
    rs = n // int(rows)
    out = np.zeros((int(rows), int(nfft)))
    for r in range(int(rows)):
        ca = CrossAccumulator(fs, nfft)
        ca.push(a[r * rs:(r + 1) * rs], b[r * rs:(r + 1) * rs])
        out[r] = ca.significance()
    return out


def cross_slice(a, b, fs: float, alpha: float, nfft: int = 256) -> dict:
    """The cross-SCF at one α: mean A(f + α/2)·B*(f − α/2), its per-bin
    variance and Exp(1) statistic — a cyclic feature BOTH receivers hear."""
    a = np.asarray(a, np.complex64)
    b = np.asarray(b, np.complex64)
    n = min(a.size, b.size) // nfft * nfft
    t = np.arange(n) / float(fs)
    u = a[:n] * np.exp(-1j * np.pi * alpha * t)
    v = b[:n] * np.exp(1j * np.pi * alpha * t)
    U = np.fft.fftshift(np.fft.fft(u.reshape(-1, nfft), axis=1), axes=1)
    V = np.fft.fftshift(np.fft.fft(v.reshape(-1, nfft), axis=1), axes=1)
    M = U.shape[0]
    S = (U * np.conj(V)).mean(axis=0)
    var = (np.abs(U) ** 2).mean(axis=0) * (np.abs(V) ** 2).mean(axis=0) / M
    stat = np.abs(S) ** 2 / np.maximum(var, 1e-300)
    return {"S": S, "stat": stat, "significance": _sig.from_exponential(stat), "M": M}


# ---------------------------------------------------------------------------
# independent receivers
# ---------------------------------------------------------------------------
def _hive_caf():
    try:
        from atk.core.hive.caf import caf
        return caf
    except Exception:                                    # noqa: BLE001
        return None


def _delay_only(a, b, fs, dopplers, max_lag):
    """Zero-Doppler delay search (what is possible without RF Hive's CAF)."""
    n = min(a.size, b.size)
    N = 1 << int(np.ceil(np.log2(n + max_lag + 1)))
    r = np.fft.ifft(np.conj(np.fft.fft(a[:n], N)) * np.fft.fft(b[:n], N))
    idx = np.r_[np.arange(N - max_lag, N), np.arange(0, max_lag + 1)]
    return (np.abs(r[idx] / n) ** 2)[None, :].astype(np.float32), "numpy (delay only)"


def _caf_numpy(a, b, fs, dopplers, max_lag):
    """The delay × Doppler surface in numpy, RF Hive's convention (|r|²/n²,
    positive lag = b lags a; Doppler = b's frequency relative to a's): one
    FFT of a, then for every Doppler b de-rotated and correlated. For the
    worker process, which cannot import ATK's RF Hive."""
    n = min(a.size, b.size)
    N = 1 << int(np.ceil(np.log2(n + max_lag + 1)))
    A = np.conj(np.fft.fft(a[:n], N))
    idx = np.r_[np.arange(N - max_lag, N), np.arange(0, max_lag + 1)]
    t = np.arange(n) / float(fs)
    out = np.empty((len(dopplers), idx.size), np.float32)
    for k, d in enumerate(dopplers):
        bd = b[:n] * np.exp(-2j * np.pi * float(d) * t)
        r = np.fft.ifft(A * np.fft.fft(bd, N))
        out[k] = (np.abs(r[idx] / n) ** 2).astype(np.float32)
    return out, "numpy (delay × Doppler)"


def align(a, b, fs: float, max_lag: int, dopplers=(0.0,), caf_fn=None) -> dict:
    """{lag, doppler_hz, statistic, significance, trials, engine, words}:
    the delay × Doppler search. The statistic n·|r|²/(Pa·Pb) is Exp(1) per
    cell on noise; `significance` is corrected for every cell searched."""
    a = np.asarray(a, np.complex64)
    b = np.asarray(b, np.complex64)
    n = min(a.size, b.size)
    fn = caf_fn or _hive_caf()
    dop = [float(d) for d in dopplers]
    note = ""
    if fn is None:
        if len(dop) > 1 or dop[0] != 0.0:
            surf, eng = _caf_numpy(a[:n], b[:n], fs, dop, int(max_lag))
        else:
            surf, eng = _delay_only(a, b, fs, [0.0], int(max_lag))
    else:
        surf, eng = fn(a[:n], b[:n], fs, dop, int(max_lag))
    pa = float(np.mean(np.abs(a[:n]) ** 2)) or 1.0
    pb = float(np.mean(np.abs(b[:n]) ** 2)) or 1.0
    stat = np.asarray(surf, float) * n / (pa * pb)
    # n·|r|²/(Pa·Pb) is Exp(1) per cell only for independent samples; a
    # channel cut and oversampled (fs/bw ≈ 2.5–3 in the Dwell) inflates it by
    # about that factor — measured 2026-12-04: 9 of 11 noise-only segments
    # "aligned". The surface's own median (Exp(1)'s is ln 2) sets the scale;
    # never below 1, so white samples are unchanged.
    scale = 1.0
    if stat.size >= 64:
        scale = max(1.0, float(np.median(stat)) / math.log(2.0))
        stat = stat / scale
    k, j = np.unravel_index(int(np.argmax(stat)), stat.shape)
    trials = int(stat.size)
    s1 = float(_sig.from_exponential(stat[k, j]))
    sig = float(_sig.family(s1, trials))
    lag = int(j) - int(max_lag)
    words = (f"best lag {lag} samples ({lag / fs * 1e6:,.1f} µs), Doppler "
             f"{dop[k]:+,.2f} Hz, significance {sig:.1f} after searching {trials:,} cells"
             + (f" — {note}" if note else ""))
    return {"lag": lag, "doppler_hz": dop[k], "statistic": float(stat[k, j]),
            "significance": sig, "trials": trials, "engine": eng, "words": words,
            "note": note, "scale": scale}


def integrate_segments(segments, fs: float, lag: int = 0, doppler_hz: float = 0.0) -> dict:
    """Coherent within each gap-free segment, incoherent across: each
    segment's normalised |Σ a·b*|² is Exp(1) on noise; their sum over S
    segments is Gamma(S). `segments` = [(a, b), …] already aligned by `lag`
    (b delayed by lag samples relative to a) and corrected by `doppler_hz`."""
    tot = 0.0
    S = 0
    for a, b in segments:
        a = np.asarray(a, np.complex64)
        b = np.asarray(b, np.complex64)
        if lag > 0:
            a, b = a[: a.size - lag], b[lag:]
        elif lag < 0:
            a, b = a[-lag:], b[: b.size + lag]
        n = min(a.size, b.size)
        if n < 16:
            continue
        ph = np.exp(-2j * np.pi * doppler_hz * np.arange(n) / fs)
        r = np.sum(np.conj(a[:n]) * b[:n] * ph)
        pa, pb = np.mean(np.abs(a[:n]) ** 2), np.mean(np.abs(b[:n]) ** 2)
        tot += float(np.abs(r) ** 2 / (n * pa * pb))
        S += 1
    if S == 0:
        return {"segments": 0, "significance": 0.0, "words": "no usable segment"}
    sig = float(_sig.from_known_floor(tot / S, S))
    return {"segments": S, "mean_statistic": tot / S, "significance": sig,
            "words": f"{S} segment(s): coherent within, incoherent across — "
                     f"significance {sig:.1f}"}


class IndependentPair:
    """Two SEPARATE receivers on one frequency (two SDRs, no shared clock):
    every `seg_s` of both channels is aligned by the delay × Doppler search
    (the clock offset between the two LOs is the Doppler), then integrated
    coherently within the segment and incoherently across segments —
    Gamma(S) on noise. After the first segment that clears the line, the
    search narrows to the previous delay and offset (the clocks drift
    slowly); three misses in a row widen it again.

        ip = IndependentPair(fs_c, seg_s=0.5, max_lag=64, max_offset_hz=900)
        for a_seg, b_seg in ip.push(a, b): ...   # aligned pairs, per segment
        ip.words(), ip.history, ip.significance
    """

    def __init__(self, fs: float, seg_s: float = 0.5, max_lag: int = 64,
                 max_offset_hz: float = 500.0, pfa: float = 1e-3, caf_fn=None):
        self.fs = float(fs)
        self.n = max(256, int(round(seg_s * self.fs)))
        self.max_lag = int(max_lag)
        self.step = self.fs / (2.0 * self.n)          # half a bin of the segment
        m = max(1, int(np.ceil(float(max_offset_hz) / self.step)))
        self.full = np.arange(-m, m + 1) * self.step
        self.pfa = float(pfa)
        self.caf_fn = caf_fn
        self._a = np.zeros(0, np.complex64)
        self._b = np.zeros(0, np.complex64)
        self.track = None                              # (lag, doppler_hz)
        self._acq = None                               # (surface sum, pieces, segments)
        self.acq_max = 16
        self.misses = 0
        self.history: list = []                        # per segment
        self.tot = 0.0
        self.S = 0
        self.segments = 0

    @property
    def significance(self) -> float:
        return float(_sig.from_known_floor(self.tot / self.S, self.S)) if self.S else 0.0

    def _grid(self) -> np.ndarray:
        if self.track is None:
            return self.full
        return self.track[1] + np.arange(-4, 5) * self.step

    def _acquire(self, sa, sb, parts: int = 8):
        """Cheap acquisition: the delay × offset search on `parts` short
        pieces (an offset grid `parts` times coarser, each piece ~1/parts² of
        the full search's work), their median-normalised surfaces added
        incoherently — Gamma(parts) per cell on noise — and kept adding up
        from one segment to the next until something clears the line (the
        delay and the clock offset drift slowly; at most `acq_max` segments).
        Returns (lag, offset, significance, cells) of the best cell."""
        m = sa.size // parts
        step = self.fs / (2.0 * m)
        lim = float(self.full[-1])
        grid = np.arange(-np.ceil(lim / step), np.ceil(lim / step) + 1) * step
        fn = self.caf_fn or _hive_caf()
        tot = None
        for i in range(parts):
            a, b = sa[i * m:(i + 1) * m], sb[i * m:(i + 1) * m]
            if fn is None:
                surf, _eng = _caf_numpy(a, b, self.fs, grid, self.max_lag)
            else:
                surf, _eng = fn(a, b, self.fs, list(grid), self.max_lag)
            st = np.asarray(surf, float)
            st = st / max(float(np.median(st)), 1e-30) * math.log(2.0)
            tot = st if tot is None else tot + st
        if self._acq is not None and self._acq[0].shape == tot.shape and self._acq[2] < self.acq_max:
            tot, K, segs = self._acq[0] + tot, self._acq[1] + parts, self._acq[2] + 1
        else:
            K, segs = parts, 1
        self._acq = (tot, K, segs)
        k, j = np.unravel_index(int(np.argmax(tot)), tot.shape)
        cells = int(tot.size)
        sig = float(_sig.family(float(_sig.from_known_floor(tot[k, j] / K, K)), cells))
        return int(j) - self.max_lag, float(grid[k]), sig, cells

    def _shift(self, a, b, lag, dop):
        if lag > 0:
            a, b = a[: a.size - lag], b[lag:]
        elif lag < 0:
            a, b = a[-lag:], b[: b.size + lag]
        n = min(a.size, b.size)
        b = b[:n] * np.exp(-2j * np.pi * dop * np.arange(n) / self.fs)
        return a[:n].astype(np.complex64), b.astype(np.complex64)

    def push(self, a, b) -> list:
        self._a = np.concatenate([self._a, np.asarray(a, np.complex64)])
        self._b = np.concatenate([self._b, np.asarray(b, np.complex64)])
        out = []
        while self._a.size >= self.n and self._b.size >= self.n:
            sa, sb = self._a[: self.n], self._b[: self.n]
            self._a, self._b = self._a[self.n:], self._b[self.n:]
            thr = _sig.family_threshold(self.pfa, 1)
            self.segments += 1
            tracked = self.track is not None
            acq_cells = 0
            if not tracked:                           # acquire cheaply, then confirm
                lag0, dop0, asig, acq_cells = self._acquire(sa, sb)
                if asig < thr:
                    self.history.append({"segment": self.segments, "lag": lag0, "doppler_hz": dop0,
                                         "significance": asig, "tracked": False,
                                         "cells": acq_cells, "engine": "acquisition"})
                    self.misses += 1
                    continue
                self.track = (lag0, dop0)
                self._acq = None
            grid = self._grid() if tracked else (self.track[1] + np.arange(-8, 9) * self.step)
            res = align(sa, sb, self.fs, self.max_lag, grid, self.caf_fn)
            ok = res["significance"] >= thr
            rec = {"segment": self.segments, "lag": res["lag"], "doppler_hz": res["doppler_hz"],
                   "significance": res["significance"], "tracked": tracked,
                   "cells": res["trials"] + acq_cells, "engine": res["engine"]}
            self.history.append(rec)
            if ok:
                self.track = (res["lag"], res["doppler_hz"])
                self.misses = 0
                xa, xb = self._shift(sa, sb, res["lag"], res["doppler_hz"])
                nn = xa.size
                pa = float(np.mean(np.abs(xa) ** 2)) or 1.0
                pb = float(np.mean(np.abs(xb) ** 2)) or 1.0
                self.tot += float(np.abs(np.sum(np.conj(xa) * xb)) ** 2
                                  / (nn * pa * pb)) / float(res.get("scale", 1.0))
                self.S += 1
                out.append((xa, xb))
            else:
                self.misses += 1
                if not tracked or self.misses >= 3:
                    self.track = None
        return out

    def words(self) -> str:
        if not self.segments:
            return "independent pair: waiting for the first segment"
        if not self.S:
            last = self.history[-1]
            return (f"independent pair: {self.segments} segment(s) searched "
                    f"({last['cells']:,} delay × offset cells), nothing both receivers hear "
                    f"cleared the line yet (best {last['significance']:.1f})")
        good = [h for h in self.history if h["significance"] >= _sig.family_threshold(self.pfa, 1)]
        lag_us = good[-1]["lag"] / self.fs * 1e6
        drift = (good[-1]["doppler_hz"] - good[0]["doppler_hz"]) if len(good) > 1 else 0.0
        return (f"independent pair: aligned in {len(good)} of {self.segments} segments — "
                f"b lags a by {lag_us:,.1f} µs, clock offset {good[-1]['doppler_hz']:+,.1f} Hz"
                + (f" (drifted {drift:+,.1f} Hz)" if len(good) > 1 else "")
                + f"; coherent within {self.n / self.fs:g} s, incoherent across: "
                  f"significance {self.significance:.1f}")


# ---------------------------------------------------------------------------
# the measurement
# ---------------------------------------------------------------------------
@dataclass
class PairSim:
    n: int = 4096                 # samples a window
    rho: float = 0.0              # fraction of the noise POWER both receivers share
    pfa: float = 0.01
    lag_search: int = 32          # the independent pair's delay search (± samples)
    dopplers: tuple = (-2.0, -1.0, 0.0, 1.0, 2.0)
    fs: float = 48_000.0


def _pair(rng, sim: PairSim, snr: float, delay: int = 0):
    n = sim.n
    s = (rng.standard_normal(n + 64) + 1j * rng.standard_normal(n + 64)) / math.sqrt(2)
    c = (rng.standard_normal(n + 64) + 1j * rng.standard_normal(n + 64)) / math.sqrt(2)

    def rx(shift):
        own = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
        noise = math.sqrt(sim.rho) * c[32 + shift:32 + shift + n] + math.sqrt(1 - sim.rho) * own
        return math.sqrt(snr) * s[32 + shift:32 + shift + n] + noise
    return rx(0), rx(delay)


def simulate_pd(snrs_db, sim: PairSim | None = None, trials: int = 200,
                noise_trials: int = 400, seed: int = 0, independent: bool = True) -> dict:
    """Pd against SNR (per-receiver, per sample) at `sim.pfa` for: one
    receiver (energy, known floor), the coherent pair (Re Σ a·b*, the common
    noise's ρ bias removed), and the independent pair (max over a delay ×
    Doppler grid, Doppler-free truth at a 7-sample delay). Thresholds from
    noise trials of each statistic. Returns curves, SNR at Pd 0.5, the
    measured gain and the theory."""
    sim = sim or PairSim()
    rng = np.random.default_rng(seed)
    n = sim.n
    lags = np.arange(-sim.lag_search, sim.lag_search + 1)

    def stats(rng_, snr_):
        a, b = _pair(rng_, sim, snr_, 0)             # coherent: same instant
        out = {"single": float(np.mean(np.abs(a) ** 2)),
               "coherent": float(np.real(np.mean(a * np.conj(b)))) - sim.rho}
        if independent:
            a, b = _pair(rng_, sim, snr_, 7)         # independent: an unknown delay
            best = 0.0
            N = 1 << int(np.ceil(np.log2(2 * n)))
            A = np.conj(np.fft.fft(a, N))
            for f in sim.dopplers:
                bb = b * np.exp(-2j * np.pi * f * np.arange(n) / sim.fs)
                r = np.fft.ifft(A * np.fft.fft(bb, N))
                best = max(best, float((np.abs(r[lags % N]) ** 2 / n).max()))
            out["independent"] = best
        return out

    methods = ["single", "coherent"] + (["independent"] if independent else [])
    null = {m: [] for m in methods}
    for _ in range(int(noise_trials)):
        for m, v in stats(rng, 0.0).items():
            null[m].append(v)
    thr = {m: float(np.quantile(null[m], 1 - sim.pfa)) for m in methods}
    curves = {m: [] for m in methods}
    for snr_db in snrs_db:
        snr = 10 ** (snr_db / 10)
        hits = {m: 0 for m in methods}
        for _ in range(int(trials)):
            for m, v in stats(rng, snr).items():
                hits[m] += int(v > thr[m])
        for m in methods:
            curves[m].append(hits[m] / trials)
    from atk_diffusion.experiments.weak_burst import snr_at_pd
    snrs = [float(s) for s in snrs_db]
    at = {}
    for m in methods:
        r = snr_at_pd(snrs, curves[m], 0.5)
        at[m] = (r.get("snr_db") if isinstance(r, dict) else r)
    gain = (at["single"] - at["coherent"]) if None not in (at["single"], at["coherent"]) else None
    th = theory_gain_db(sim.rho)
    words = (f"ρ = {sim.rho:g}: the coherent pair needs {gain:.2f} dB less SNR than one "
             f"receiver at Pd 0.5 (theory {th:.2f} dB)" if gain is not None
             else "a curve did not reach Pd 0.5 in the SNRs tried")
    if independent and at.get("independent") is not None and at.get("coherent") is not None:
        words += (f"; the independent pair (searching {lags.size * len(sim.dopplers)} delay × "
                  f"Doppler cells) pays {at['independent'] - at['coherent']:.2f} dB for not "
                  "knowing the delay")
    return {"snrs_db": snrs, "curves": curves, "snr_at_pd50": at, "gain_db": gain,
            "theory_db": th, "rho": sim.rho, "pfa": sim.pfa, "n": n,
            "thresholds": thr, "words": words,
            "colour": _sig.METHOD_COLOURS["xcorr"]}
