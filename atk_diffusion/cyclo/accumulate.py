# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The calming cyclic waterfall — the accumulator (ATK multi-waterfall plan,
M1), with its integration pyramid and the coarse-then-zoom refinement (M2).

Bill, 2026-12-03: *"When you average, the spectrum calms down. What if we
make the waterfall … for the cyclic detector be like that."*

WHY IT CALMS. Noise has no cycle features. Every block of IQ gives, for each
cycle frequency α, a lag-product spectrum value that is exponential on noise
(mean 1 once normalised). Add blocks and the noise cells' spread shrinks as
1/√K while a real clock stays put — so a display that shows the ACCUMULATED
picture starts as speckle and grows clean, and a symbol-rate line appears and
sharpens. The colours are significance (M0, −log₁₀ p): the colour bar means
the same thing at the first row and the thousandth.

    acc = CyclicAccumulator(fs, AccumulatorGeometry(), mode="cumulative")
    acc.push(iq)                  # any length; whole segments are used
    st = acc.state()              # profile, significance, floor, gain …
    row = acc.display_row()       # one waterfall row, significance per column

  * MODES. "cumulative" — everything since the dwell began (the survey);
    "exponential" — a time constant `tau_s` (follows a signal that comes and
    goes); "per_burst" — `push_burst(burst)` adds one burst's magnitudes
    (TDMA: each DMR 27.5 ms burst adds a little; a hundred add a lot).
  * CHANNELS. Every array carries a channel axis: one accumulator holds C
    narrow channels at once (`cyclo.proposer.channelise` first — M2), which
    is what the all-channel survey (MG) runs.

HOW EACH BLOCK IS MEASURED. A segment of `geometry.segment` samples; for
every lag d in `geometry.lags`, the lag product x[n+d]·x*[n] (non-conjugate;
lag 0 is the squared envelope, mean removed) and x[n+d]·x[n] (conjugate),
Blackman-Harris windowed, FFT, |·|². Each row is divided by its own LOCAL
median in α (CFAR in α: the self-noise of an oversampled channel is not
white in α) and by ln 2, so noise cells are Exp(1). Segments do not overlap,
so they are independent.

WHAT ACCUMULATES. The mean of those normalised rows: on noise, a mean of K
independent Exp(1) is Gamma(K, 1/K) — a KNOWN null — so each cell's
significance is exact (M0 `from_known_floor`), the best of the lags is
corrected for the lags searched (`family`), and "the best α in the channel"
for the α bins searched. Exponential mode uses the effective number of
averages K_eff = (Σw)²/Σw².

THE GAIN, SAID PLAINLY. `gain_db` = 5·log₁₀(K_eff): the statistic's
deflection grows as √K — 5 dB per decade of time on channel, the plan's
number. That is a gain in the STATISTIC. Because the accumulation adds
MAGNITUDES (incoherent), the equivalent gain in input SNR is half of it
(2.5 dB a decade); a coherent estimate gains the full 5 dB a decade in input
SNR, which is what `refine` (the zoom) gives a candidate it is pointed at:
its resolution is 1/T of the whole record. The page says both.

M2 — THE PYRAMID. `Pyramid` holds the same channel at several integration
times (default 62.5 ms, 250 ms, 1 s, 4 s, 16 s), each an exponential
accumulator fed from ONE computation per segment: short rows catch bursts,
long rows catch weak continuous signals.

M2 — COARSE THEN ZOOM. The accumulator's α grid is fs/segment (coarse,
cheap, fixed). `refine(x, fs, alpha0, …)` zooms one candidate over the
whole record (`probes.zoom_dft`, resolution 1/T, oversampled) and confirms
it with an order-statistic test against its own neighbouring bins — a
derived false-alarm rate, Šidák-corrected for the fine bins searched.

COST (measured by `benchmark`, printed by the tests): about L·2 FFTs of
`segment` points a segment per channel — at a 30 kS/s channel and the
default geometry, a few milliseconds a second of signal on one core.

LIMITS. A feature finer than fs/segment is pooled into one coarse bin until
`refine` looks at it. Very short bursts (fewer than ~32 symbols in a
segment) give little per segment; per-burst mode adds them up, it cannot
make one burst say more than it holds. Combining across gaps or retunes is
not done: `reset()` (the dwell page calls it on a retune).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np

from atk_diffusion.cyclo import scf as _scf
from atk_diffusion.detect import significance as _sig

log = logging.getLogger(__name__)

LN2 = math.log(2.0)

MODES = ("cumulative", "exponential", "per_burst")

#: Per-geometry median-bias calibration, shared by every channel and every
#: accumulator in the process (measured once on seeded noise).
_CALIBRATION: dict = {}


@dataclass
class AccumulatorGeometry:
    """How each segment is measured. Part of the dwell recording's metadata
    and of any model trained on the accumulated picture."""
    segment: int = 2048                 # samples a segment, at the channel rate
    lags: tuple = (0, 1, 2, 4, 8)       # lag products tried (samples)
    window: str = "blackmanharris"
    conj: bool = True                   # also the conjugate (x·x) products
    span: int = 64                      # local-median span in α bins
    alpha_min_bins: int = 4             # |α| below this many bins: skipped
    display_cols: int = 128             # columns per channel in a display row

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["lags"] = [int(v) for v in self.lags]
        return d

    @classmethod
    def from_json(cls, d: dict | None) -> "AccumulatorGeometry":
        d = dict(d or {})
        keep = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        if "lags" in keep:
            keep["lags"] = tuple(int(v) for v in keep["lags"])
        return cls(**keep)


# ---------------------------------------------------------------------------
# One segment → normalised lag-product spectra
# ---------------------------------------------------------------------------
def _median_weights(n: int, span: int) -> tuple:
    """Block layout and linear-interpolation weights for a local median along
    an axis of n bins (the same for every row, so done once)."""
    span = max(8, min(int(span), n))
    nb = max(1, n // span)
    span = n // nb
    centres = (np.arange(nb) + 0.5) * span - 0.5
    x = np.arange(n, dtype=np.float64)
    hi = np.clip(np.searchsorted(centres, x), 1, max(1, nb - 1))
    lo = hi - 1
    if nb == 1:
        return span, nb, np.zeros(n, int), np.zeros(n, int), np.ones(n)
    w = np.clip((x - centres[lo]) / (centres[hi] - centres[lo]), 0.0, 1.0)
    return span, nb, lo, hi, w


class SegmentStats:
    """Turns segments [C, segment] into normalised spectra
    [C, P, L, segment] float32 (P = 2 with the conjugate products, else 1):
    every noise cell Exp(1), every α on `alphas` (Hz, fftshifted)."""

    def __init__(self, fs: float, geometry: AccumulatorGeometry):
        self.fs = float(fs)
        self.g = geometry
        n = int(geometry.segment)
        if n < 64:
            raise ValueError("a segment needs at least 64 samples")
        self.lags = [int(d) for d in geometry.lags if 0 <= int(d) < n // 4]
        if not self.lags:
            raise ValueError("no usable lag for this segment length")
        self.P = 2 if geometry.conj else 1
        self.alphas = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / self.fs))
        self._win = {d: _scf.window(geometry.window, n - d).astype(np.float32)
                     for d in self.lags}
        self._span, self._nb, self._lo, self._hi, self._w = _median_weights(
            n, geometry.span)
        self.valid = np.abs(self.alphas) >= geometry.alpha_min_bins * self.fs / n
        self._scale = np.ones((self.P, len(self.lags), 1), np.float32)
        self.var_cell = 1.0
        self._scale, self.var_cell = self._calibrate()

    def _calibrate(self, cells: int = 1_000_000) -> np.ndarray:
        """The local median of a windowed spectrum is a slightly biased
        estimate of ln 2 × the mean (finite span, correlated neighbours —
        about 1–3 %, which matters once K is large: at K = 1000 the noise
        cells spread only ±3 %). Measured once per geometry on seeded white
        noise and divided out, per product kind and lag, so noise cells come
        out with mean 1."""
        key = (self.n, tuple(self.lags), self.g.window, int(self.g.span),
               self.P, int(self.g.alpha_min_bins))
        if key in _CALIBRATION:
            return _CALIBRATION[key]
        rng = np.random.default_rng(0xACC + self.n)
        segments = int(max(16, min(2000, cells // self.n)))
        tot = np.zeros((self.P, len(self.lags)))
        tot2 = np.zeros((self.P, len(self.lags)))
        done = 0
        while done < segments:
            b = min(64, segments - done)
            z = ((rng.standard_normal((b, self.n))
                  + 1j * rng.standard_normal((b, self.n))) / math.sqrt(2.0))
            s = self.compute(z.astype(np.complex64)).astype(np.float64)
            v = s[..., self.valid]                          # [b, P, L, m]
            tot += v.mean(axis=3).sum(axis=0)
            tot2 += (v * v).mean(axis=3).sum(axis=0)
            done += b
        m = tot / segments
        var = tot2 / segments / (m * m) - 1.0               # of a mean-1 cell
        out = (self._scale / np.maximum(m, 1e-6)[:, :, None]).astype(np.float32)
        # Exp(1) has variance 1; the per-segment median's own randomness
        # adds a little. The accumulated mean of K cells then has variance
        # var/K: the null is Gamma with K/var averages (moment-matched).
        vc = float(max(1.0, np.max(var)))
        _CALIBRATION[key] = (out, vc)
        log.debug("segment-stats calibration %s: mean %s, cell variance %.4f",
                  key, m.round(4).tolist(), vc)
        return out, vc

    @property
    def n(self) -> int:
        return int(self.g.segment)

    @property
    def seconds(self) -> float:
        return self.n / self.fs

    def _normalise(self, p: np.ndarray) -> np.ndarray:
        """p [..., n] → p / (local median / ln 2) — noise cells Exp(1)."""
        n = p.shape[-1]
        use = self._nb * self._span
        blocks = p[..., :use].reshape(p.shape[:-1] + (self._nb, self._span))
        med = np.median(blocks, axis=-1)                       # [..., nb]
        if self._nb == 1:
            floor = np.repeat(med, n, axis=-1)
        else:
            floor = (med[..., self._lo] * (1.0 - self._w)
                     + med[..., self._hi] * self._w)
        return p * (LN2 / np.maximum(floor, 1e-30))

    def compute(self, seg) -> np.ndarray:
        """seg [C, n] complex → [C, P, L, n] float32."""
        y = np.atleast_2d(np.asarray(seg)).astype(np.complex64, copy=False)
        C, n = y.shape
        if n != self.n:
            raise ValueError(f"a segment is {self.n} samples; got {n}")
        L = len(self.lags)
        out = np.empty((C, self.P, L, n), np.float32)
        for li, d in enumerate(self.lags):
            w = self._win[d]
            if d == 0:
                env = (y.real ** 2 + y.imag ** 2)
                prod_nc = (env - env.mean(axis=1, keepdims=True)).astype(
                    np.complex64)
            else:
                prod_nc = y[:, d:] * np.conj(y[:, : n - d])
            F = np.fft.fft(prod_nc * w[None, :], n, axis=1)
            out[:, 0, li] = np.fft.fftshift(np.abs(F) ** 2, axes=1)
            if self.P == 2:
                prod_c = y[:, d:] * y[:, : n - d] if d else y * y
                F = np.fft.fft(prod_c * w[None, :], n, axis=1)
                out[:, 1, li] = np.fft.fftshift(np.abs(F) ** 2, axes=1)
        return (self._normalise(out) * self._scale[None]).astype(np.float32)


# ---------------------------------------------------------------------------
# The accumulator
# ---------------------------------------------------------------------------
@dataclass
class AccState:
    """What the accumulator holds now. Arrays carry [C, P, …]: channel,
    then 0 = non-conjugate, 1 = conjugate."""
    alphas: np.ndarray            # Hz, [n] (fftshifted segment grid)
    profile: np.ndarray           # [C, P, n] best-lag normalised mean (noise → 1)
    best_lag: np.ndarray          # [C, P, n] the lag index giving `profile`
    significance: np.ndarray      # [C, P, n] −log10 p per α, lags corrected
    floor_spread: np.ndarray      # [C, P] measured spread of the lag-0 cells
    expected_spread: float        # 1/√K_eff — what noise alone gives
    k_eff: float                  # effective number of segments averaged
    segments: int                 # segments pushed since the reset
    seconds: float                # signal time integrated (effective, s)
    gain_db: float                # 5·log10(K_eff): the statistic's gain
    input_gain_db: float          # 2.5·log10(K_eff): its input-SNR equivalent
    mode: str = "cumulative"
    lags: tuple = ()
    features: list = field(default_factory=list)   # per channel: list of dicts

    def words(self, channel: int = 0) -> str:
        f = self.features[channel] if self.features else []
        head = (f"{self.seconds:,.1f} s integrated ({self.k_eff:,.0f} "
                f"segments) — the cyclic statistic has gained "
                f"{self.gain_db:.1f} dB (≈ {self.input_gain_db:.1f} dB of "
                f"input SNR); noise cells now spread ±{self.expected_spread:.3f}")
        if not f:
            return head + ". No cycle feature clears the false-alarm line yet."
        bits = [f"{d['alpha_hz']:,.1f} Hz {'conj' if d['conj'] else 'α'} "
                f"(sig {d['significance']:.1f})" for d in f[:4]]
        return head + ". Features: " + ", ".join(bits) + "."


class CyclicAccumulator:
    """A calming cyclic accumulator for C channels at sample rate `fs`."""

    def __init__(self, fs: float, geometry: AccumulatorGeometry | None = None,
                 mode: str = "cumulative", tau_s: float = 4.0,
                 channels: int = 1, pfa: float = 1e-3, engine=None):
        if mode not in MODES:
            raise ValueError(f"mode is one of {', '.join(MODES)}; got {mode!r}")
        self.fs = float(fs)
        self.g = geometry or AccumulatorGeometry()
        self.mode = mode
        self.tau_s = float(tau_s)
        self.C = int(channels)
        self.pfa = float(pfa)
        self.stats = (engine.segment_stats(self.fs, self.g) if engine
                      else SegmentStats(self.fs, self.g))
        self._pending = np.zeros((self.C, 0), np.complex64)
        self.reset()

    # -- state ---------------------------------------------------------------
    def reset(self, why: str = "") -> None:
        n = self.stats.n
        shape = (self.C, self.stats.P, len(self.stats.lags), n)
        self._S = np.zeros(shape, np.float64)
        self._W = 0.0
        self._W2 = 0.0
        self.segments = 0
        self._pending = np.zeros((self.C, 0), np.complex64)
        if why:
            log.info("accumulator reset: %s", why)

    @property
    def k_eff(self) -> float:
        return (self._W * self._W / self._W2) if self._W2 > 0 else 0.0

    @property
    def seconds(self) -> float:
        return self.k_eff * self.stats.seconds

    # -- feeding -------------------------------------------------------------
    def update_stats(self, s: np.ndarray, weight: float = 1.0) -> None:
        """Add one segment's normalised spectra [C, P, L, n]."""
        if self.mode == "exponential":
            a = -math.expm1(-self.stats.seconds / max(self.tau_s, 1e-9))
            keep = 1.0 - a
            self._S *= keep
            self._W *= keep
            self._W2 *= keep * keep
        self._S += float(weight) * s
        self._W += float(weight)
        self._W2 += float(weight) ** 2
        self.segments += 1

    def push(self, iq) -> int:
        """Append IQ ([C, n] or 1-D for one channel); every whole segment is
        measured and added. Returns the segments added."""
        x = np.atleast_2d(np.asarray(iq)).astype(np.complex64, copy=False)
        if x.shape[0] != self.C:
            raise ValueError(f"this accumulator holds {self.C} channel(s); "
                             f"got {x.shape[0]}")
        if self.mode == "per_burst":
            raise ValueError("per-burst mode is fed with push_burst()")
        buf = np.concatenate([self._pending, x], axis=1) if self._pending.size \
            else x
        n = self.stats.n
        k = buf.shape[1] // n
        for i in range(k):
            self.update_stats(self.stats.compute(buf[:, i * n:(i + 1) * n]))
        self._pending = buf[:, k * n:].copy()
        return k

    def push_burst(self, burst) -> None:
        """Per-burst mode: one burst = one segment (zero-padded, or its first
        `segment` samples). Each burst is normalised on its own, so a short
        burst and a long one each add a mean-1 noise floor."""
        x = np.atleast_2d(np.asarray(burst)).astype(np.complex64, copy=False)
        n = self.stats.n
        if x.shape[1] < 64:
            log.debug("burst of %d samples ignored (fewer than 64)", x.shape[1])
            return
        seg = np.zeros((x.shape[0], n), np.complex64)
        m = min(n, x.shape[1])
        # centre the burst so the window keeps its middle
        o = (n - m) // 2
        seg[:, o:o + m] = x[:, :m]
        self.update_stats(self.stats.compute(seg))

    # -- reading -------------------------------------------------------------
    def state(self, features: bool = True, max_features: int = 6) -> AccState:
        K = self.k_eff
        n = self.stats.n
        P = self.stats.P
        L = len(self.stats.lags)
        if K <= 0:
            z = np.zeros((self.C, P, n))
            return AccState(self.stats.alphas, z + 1.0, z.astype(int), z,
                            np.zeros((self.C, P)), 1.0, 0.0, 0, 0.0, 0.0, 0.0,
                            self.mode, tuple(self.stats.lags),
                            [[] for _ in range(self.C)])
        prof, best, lag0_all = self._reduced()
        sig = _sig.family(_sig.from_known_floor(
            prof, K / getattr(self.stats, "var_cell", 1.0)), L)
        sig = np.where(self.stats.valid[None, None, :], sig, 0.0)
        lag0 = lag0_all[..., self.stats.valid]
        med = np.median(lag0, axis=-1, keepdims=True)
        spread = 1.4826 * np.median(np.abs(lag0 - med), axis=-1)
        st = AccState(
            alphas=self.stats.alphas, profile=prof, best_lag=best,
            significance=sig, floor_spread=spread,
            expected_spread=1.0 / math.sqrt(K), k_eff=K,
            segments=self.segments, seconds=K * self.stats.seconds,
            gain_db=5.0 * math.log10(max(K, 1.0)),
            input_gain_db=2.5 * math.log10(max(K, 1.0)),
            mode=self.mode, lags=tuple(self.stats.lags))
        if features:
            st.features = [self._features(st, c, max_features)
                           for c in range(self.C)]
        return st

    def trials(self) -> int:
        """Independent α cells searched per channel: the positive half of
        the non-conjugate axis (it is symmetric in α) plus, with the
        conjugate products, the whole conjugate axis (it is not)."""
        v = self.stats.valid
        t = int(np.count_nonzero(v & (self.stats.alphas > 0)))
        if self.stats.P == 2:
            t += int(np.count_nonzero(v))
        return max(1, t)

    def _reduced(self) -> tuple:
        """(best-lag mean [C,P,n], best-lag index [C,P,n], lag-0 mean
        [C,P,n]) — computed here from the host sums; the card's accumulator
        (`cyclo.gpu.CardAccumulator`) reads the same three from VRAM."""
        mean = self._S / self._W                                # [C,P,L,n]
        best = np.argmax(mean, axis=2)
        prof = np.take_along_axis(mean, best[:, :, None, :], axis=2)[:, :, 0]
        return prof, best, mean[:, :, 0, :]

    def threshold(self) -> float:
        """The per-α significance that keeps the channel's false-alarm rate
        at `pfa` over every α cell searched."""
        return _sig.family_threshold(self.pfa, self.trials())

    def _features(self, st: AccState, c: int, count: int) -> list:
        thr = self.threshold()
        trials = self.trials()
        out = []
        for p in range(self.stats.P):
            s = st.significance[c, p].copy()
            if p == 0:
                s[self.stats.alphas < 0] = 0.0      # symmetric: keep α > 0
            min_sep = 3.0 * self.fs / self.stats.n
            for a, v in _scf.profile_peaks(self.stats.alphas, s, thr,
                                           min_sep_hz=min_sep, count=count):
                i = int(np.argmin(np.abs(self.stats.alphas - a)))
                out.append({"alpha_hz": float(a), "conj": bool(p == 1),
                            "significance": float(_sig.family(v, trials)),
                            "cell_significance": float(v),
                            "lag": int(self.stats.lags[int(st.best_lag[c, p, i])]),
                            "profile": float(st.profile[c, p, i])})
        out.sort(key=lambda d: -d["significance"])
        if out:
            nc = [(d["alpha_hz"], d["significance"]) for d in out if not d["conj"]]
            base, orders = _scf.fold_harmonics(nc) if nc else (0.0, [])
            for d in out:
                if not d["conj"] and base and orders and max(orders) > 1:
                    k = round(d["alpha_hz"] / base)
                    d["harmonic_of_hz"] = float(base) if k > 1 else None
        return out[:count]

    def display_row(self, kind: str = "significance") -> np.ndarray:
        """One waterfall row: [C, P, display_cols] max-pooled onto the
        picture's axes — non-conjugate on a LOG α axis (α_min … fs/2, the
        `cyclo.picture` convention), conjugate on a linear axis over
        [−fs/2, fs/2). `kind` "significance" (default) or "profile"."""
        st = self.state(features=False)
        v = st.significance if kind == "significance" else st.profile
        e_nc, e_c = display_edges(self.fs, self.stats.n, self.g)
        cols = int(self.g.display_cols)
        out = np.zeros((self.C, self.stats.P, cols), np.float32)
        a = self.stats.alphas
        ok = self.stats.valid
        for p in range(self.stats.P):
            edges = e_nc if p == 0 else e_c
            idx = np.searchsorted(edges, a, side="right") - 1
            good = ok & (idx >= 0) & (idx < cols)
            for c in range(self.C):
                np.maximum.at(out[c, p], idx[good], v[c, p][good])
        return out


def display_edges(fs: float, segment: int, g: AccumulatorGeometry) -> tuple:
    """(non-conjugate log edges, conjugate linear edges), display_cols + 1
    each."""
    fs = float(fs)
    lo = max(g.alpha_min_bins * fs / segment, 1.0)
    e_nc = np.geomspace(lo, fs / 2.0, int(g.display_cols) + 1)
    e_c = np.linspace(-fs / 2.0, fs / 2.0, int(g.display_cols) + 1)
    return e_nc, e_c


def display_axes(fs: float, segment: int, g: AccumulatorGeometry) -> dict:
    e_nc, e_c = display_edges(fs, segment, g)
    return {"nc": np.sqrt(e_nc[:-1] * e_nc[1:]), "c": 0.5 * (e_c[:-1] + e_c[1:]),
            "nc_edges": e_nc, "c_edges": e_c}


# ---------------------------------------------------------------------------
# M2 — the integration pyramid
# ---------------------------------------------------------------------------
PYRAMID_LEVELS_S = (0.0625, 0.25, 1.0, 4.0, 16.0)


def pyramid_segment(fs: float, shortest_s: float, minimum: int = 256) -> int:
    """The largest power-of-two segment no longer than the shortest level."""
    n = int(max(minimum, 2 ** math.floor(math.log2(max(2.0, shortest_s * fs)))))
    return n


class Pyramid:
    """The same channel(s) at several integration times — one computation
    per segment feeds every level (each an exponential accumulator with its
    own time constant)."""

    def __init__(self, fs: float, levels_s=PYRAMID_LEVELS_S,
                 geometry: AccumulatorGeometry | None = None, channels: int = 1,
                 pfa: float = 1e-3, engine=None):
        self.fs = float(fs)
        self.levels = tuple(float(v) for v in levels_s)
        g = geometry or AccumulatorGeometry()
        if geometry is None:
            g.segment = pyramid_segment(self.fs, min(self.levels))
        self.g = g
        self.acc = {lv: CyclicAccumulator(self.fs, g, "exponential", lv,
                                          channels, pfa, engine)
                    for lv in self.levels}
        self.stats = next(iter(self.acc.values())).stats
        self.C = int(channels)
        self._pending = np.zeros((self.C, 0), np.complex64)

    def push(self, iq) -> int:
        x = np.atleast_2d(np.asarray(iq)).astype(np.complex64, copy=False)
        buf = np.concatenate([self._pending, x], axis=1) if self._pending.size \
            else x
        n = self.stats.n
        k = buf.shape[1] // n
        for i in range(k):
            s = self.stats.compute(buf[:, i * n:(i + 1) * n])
            for a in self.acc.values():
                a.update_stats(s)
        self._pending = buf[:, k * n:].copy()
        return k

    def state(self) -> dict:
        return {lv: a.state() for lv, a in self.acc.items()}

    def rows(self) -> dict:
        return {lv: a.display_row() for lv, a in self.acc.items()}

    def reset(self, why: str = "") -> None:
        for a in self.acc.values():
            a.reset(why)
        self._pending = np.zeros((self.C, 0), np.complex64)


# ---------------------------------------------------------------------------
# M2 — coarse then zoom
# ---------------------------------------------------------------------------
def refine(x, fs: float, alpha0: float, coarse_bin_hz: float | None = None,
           lag: int = 0, conj: bool = False, pfa: float = 1e-3,
           oversample: int = 8, K: int = 32, guard: int = 4) -> dict:
    """Zoom one candidate α (from the accumulator's coarse grid) over the
    WHOLE record `x`: the lag product's DFT at fine spacing 1/(oversample·T)
    over ±coarse_bin_hz around alpha0, the peak interpolated, then an
    order-statistic test against K reference bins beyond the searched span
    (a derived false-alarm rate, Šidák over the fine bins searched).

    Returns {alpha_hz, resolution_hz (1/T), statistic, threshold, p_value,
    significance, detected, integration_s, words}."""
    from atk_diffusion.cyclo import probes as _pr
    y = np.asarray(x).astype(np.complex64, copy=False)
    fs = float(fs)
    d = int(lag)
    if d == 0 and not conj:
        env = y.real.astype(np.float64) ** 2 + y.imag.astype(np.float64) ** 2
        prod = (env - env.mean()).astype(np.complex64)
    elif conj:
        prod = (y[d:] * y[: y.size - d]) if d else y * y
    else:
        prod = y[d:] * np.conj(y[: y.size - d])
    N = prod.size
    T = N / fs
    span = float(coarse_bin_hz or fs / 2048.0)
    step = 1.0 / (oversample * T)
    search = np.arange(-span, span + step / 2, step)
    j = np.arange(1, K // 2 + 1)
    edge = span + guard / T
    refs = np.concatenate([-(edge + j / T), edge + j / T])
    v = _pr.zoom_dft(prod, fs, float(alpha0), np.concatenate([search, refs]))
    p = np.abs(v) ** 2
    ps, pr = p[: search.size], p[search.size:]
    i = int(np.argmax(ps))
    off = search[i]
    if 0 < i < search.size - 1:                    # parabolic interpolation
        y0, y1, y2 = np.log(ps[i - 1:i + 2] + 1e-300)
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            off += 0.5 * (y0 - y2) / den * step
    k = K // 2
    ref = float(np.sort(pr)[k - 1])
    stat = float(ps[i] / max(ref, 1e-300))
    # independent fine bins searched: the span holds 2·span·T independent ones
    trials = max(1, int(round(2 * span * T)))
    pv1 = float(_pr.os_pvalue(stat, K, k, 1))
    pfam = float(-math.expm1(trials * math.log1p(-min(pv1, 1 - 1e-16))))
    pfam = max(pfam, pv1)
    thr = float(_pr.os_threshold(_pr.sidak(pfa, trials), K, k, 1))
    alpha = float(alpha0) + off
    sig = float(_sig.from_p(np.array([pfam]))[0])
    det = stat > thr
    words = (f"zoomed to {alpha:,.2f} Hz over {T:,.1f} s (resolution "
             f"{1.0 / T:,.3f} Hz); statistic {stat:,.1f} against "
             f"{thr:,.1f} — {'CONFIRMED' if det else 'not confirmed'} "
             f"(significance {sig:.1f}, {trials} fine bins searched)")
    return {"alpha_hz": alpha, "resolution_hz": 1.0 / T, "statistic": stat,
            "threshold": thr, "p_value": pfam, "significance": sig,
            "detected": bool(det), "integration_s": T, "lag": d,
            "conj": bool(conj), "words": words}


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------
def benchmark(fs: float, seconds: float = 2.0, channels: int = 1,
              geometry: AccumulatorGeometry | None = None, seed: int = 0) -> dict:
    """Measure the accumulator's cost per channel per second of signal on
    this machine (numpy, one core). Returns {fs, channels, seconds,
    wall_s, cost_per_channel_s, realtime_channels, words}."""
    g = geometry or AccumulatorGeometry()
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    x = (rng.standard_normal((channels, n))
         + 1j * rng.standard_normal((channels, n))).astype(np.complex64)
    acc = CyclicAccumulator(fs, g, channels=channels)
    t = time.perf_counter()
    acc.push(x)
    acc.state(features=False)
    wall = time.perf_counter() - t
    per = wall / max(seconds, 1e-9) / max(channels, 1)
    rt = (1.0 / per) if per > 0 else float("inf")
    words = (f"{per * 1e3:,.2f} ms of CPU per channel per second of signal at "
             f"{fs:,.0f} S/s (segment {g.segment}, {len(g.lags)} lags"
             f"{', conjugate too' if g.conj else ''}) — about {rt:,.0f} such "
             "channels in real time on one core")
    log.info("accumulator benchmark: %s", words)
    return {"fs": float(fs), "channels": int(channels), "seconds": float(seconds),
            "wall_s": wall, "cost_per_channel_s": per,
            "realtime_channels": rt, "words": words}
