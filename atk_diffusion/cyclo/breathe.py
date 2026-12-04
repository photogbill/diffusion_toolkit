# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Breathing bandwidths — where the clock lives (ATK multi-waterfall plan, MB).

Bill, 2026-12-03: *"Can we make the bandwidths breathe?"*

A cyclic feature dies when the receive window cuts the signal's band edges —
that is where a PSK/QAM symbol-rate line comes from: X(f + α/2) and
X(f − α/2) both have to be inside the window, and for α = the symbol rate R
they overlap only in the excess band (|f − fc| ≤ βR/2 for a root-raised-
cosine with roll-off β). It drowns when the window adds empty band (more
noise cells, no more feature). So, swept in and out, the feature's
significance PEAKS near the true occupied bandwidth (1 + β)·R, first appears
when the window passes R, and rises as fast as the excess band fills.

THE SWEEP IS NEARLY FREE. One spectral-correlation slice S^α(f) (complex,
averaged over the record) holds every spectral frequency, and the cyclic
statistic of any window [c − w/2, c + w/2] is a SUM of S^α(f) over the f
where both shifted components lie inside it — a difference of running sums,
so every window is a lookup, not a recomputation:

        stat(c, w) = |Σ S^α(f)|² / Σ Var S^α(f)      (Exp(1) on noise)

and its significance (M0) is exact; raw sizes are never compared, because a
wider window has more cells and more chances of a noise peak.

    b = breathe(x, fs, alpha)                     # non-conjugate (symbol rate)
    b = breathe(x, fs, 2 * fc, conj=True)         # conjugate (BPSK carrier)
    b.best → {centre_hz, width_hz, significance, interval_hz, rolloff, …}
    b.signals → one entry per distinct local maximum (adjacent signals)
    b.words()

WHAT IT GIVES, per candidate:
  1. the OPTIMAL BANDWIDTH (where significance peaks) — for the cut, the
     classifier and the box on the waterfall;
  2. the ROLL-OFF: `rolloff = width/α − 1` for a symbol-rate feature, and the
     width at which the feature first appears (`onset_hz`) — it separates
     look-alikes that share a symbol rate;
  3. the TRUE CENTRE (the window's centre breathes too; for BPSK-class
     signals the conjugate line gives the carrier directly);
  4. NEIGHBOUR SEPARATION: every distinct local maximum in (centre, width) is
     reported — two adjacent signals with the same rate are two maxima;
  5. BOXES FROM WHERE THE CLOCK LIVES — below the floor, where energy cannot
     draw one.

The estimator: the record is shifted by ∓α/2 (so U(f) = X(f + α/2),
V(f) = X(f − α/2) exactly, for ANY α, on the absolute time axis), cut into
non-overlapping rectangular segments (independent bins on noise), and
S^α(f) = mean U·V* (non-conjugate) or mean U(f)·U(−f) (conjugate, where
V(f) = X(α/2 − f)). The variance of each bin is mean|U|²·mean|V|²/M.

FALLBACK, said. Signals with weak or no cyclic feature (analog FM voice,
noise-like spread) fall back to the energy bandwidth (`energy_bandwidth`:
the band holding 99 % of the power ABOVE the floor), and `method` says so.
Hoppers and bursts are breathed per time window (`breathe` on that window),
not over the whole dwell. The interval is the range of widths whose
significance is within 1 of the peak (a factor of ten in p): wide early,
narrowing with integration time.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from atk_diffusion.detect import significance as _sig

log = logging.getLogger(__name__)


@dataclass
class Breath:
    alpha_hz: float
    conj: bool
    centres: np.ndarray            # Hz, window centres searched
    widths: np.ndarray             # Hz, window widths searched
    significance: np.ndarray       # [centres, widths], per window
    best: dict
    signals: list = field(default_factory=list)
    method: str = "cyclic"
    integration_s: float = 0.0
    segments: int = 0
    threshold: float = 0.0

    def curve(self, centre_hz: float | None = None) -> tuple:
        """(widths, significance) at one centre (default: the best)."""
        c = self.best.get("centre_hz", 0.0) if centre_hz is None else centre_hz
        i = int(np.argmin(np.abs(self.centres - c)))
        return self.widths, self.significance[i]

    def words(self) -> str:
        b = self.best
        if self.method != "cyclic":
            return (f"no cyclic feature at {self.alpha_hz:,.1f} Hz clears the line — "
                    f"energy bandwidth {b.get('width_hz', 0):,.0f} Hz centred at "
                    f"{b.get('centre_hz', 0):,.0f} Hz (from power above the floor, not "
                    "from the clock)")
        lo, hi = b["interval_hz"]
        s = (f"breathing at α {self.alpha_hz:,.1f} Hz{' (conjugate)' if self.conj else ''}: "
             f"optimal bandwidth {b['width_hz']:,.0f} Hz ({lo:,.0f}–{hi:,.0f}) centred at "
             f"{b['centre_hz']:,.0f} Hz, significance {b['significance']:.1f} after "
             f"{self.integration_s:,.1f} s")
        if b.get("rolloff") is not None:
            s += (f"; roll-off ≈ {b['rolloff']:.2f} from the feature's shape, so the "
                  f"occupied bandwidth ≈ {b['occupied_hz']:,.0f} Hz (the feature "
                  f"appears at {b['onset_hz']:,.0f} Hz)")
        if len(self.signals) > 1:
            s += f"; {len(self.signals)} separate signals at this rate"
        return s


def _segments(y: np.ndarray, nfft: int) -> np.ndarray:
    m = y.size // nfft
    return y[: m * nfft].reshape(m, nfft)


def slice_at(x, fs: float, alpha: float, conj: bool = False, nfft: int = 256) -> dict:
    """{f, S (complex), V (variance), M}: the time-averaged spectral
    correlation at one α, fftshifted, with each bin's variance."""
    x = np.asarray(x, np.complex64).ravel()
    fs = float(fs)
    t = np.arange(x.size) / fs
    u = x * np.exp(-1j * np.pi * float(alpha) * t).astype(np.complex64)
    U = np.fft.fftshift(np.fft.fft(_segments(u, nfft), axis=1), axes=1) / math.sqrt(nfft)
    M = U.shape[0]
    if M < 2:
        raise ValueError("a breathing slice needs at least two segments")
    if conj:
        Vc = U[:, ((nfft - np.arange(nfft)) % nfft)]      # U(−f) on the shifted grid
        # fftshifted index k ↔ f = (k − n/2)·df; −f ↔ (n − k) mod n
        prod = U * Vc
        pv = np.mean(np.abs(Vc) ** 2, axis=0)
    else:
        v = x * np.exp(1j * np.pi * float(alpha) * t).astype(np.complex64)
        V = np.fft.fftshift(np.fft.fft(_segments(v, nfft), axis=1), axes=1) / math.sqrt(nfft)
        prod = U * np.conj(V)
        pv = np.mean(np.abs(V) ** 2, axis=0)
    S = prod.mean(axis=0)
    pu = np.mean(np.abs(U) ** 2, axis=0)
    var = pu * pv / M
    f = (np.arange(nfft) - nfft // 2) * fs / nfft
    return {"f": f, "S": S, "V": var, "M": M, "df": fs / nfft}


def rolloff_from_shape(sl: dict, centre_hz: float, alpha: float) -> tuple | None:
    """The roll-off from the FEATURE'S SHAPE across f (not from where the
    significance peaks, which narrows at low SNR because the excess band's
    tapered edges add more noise than feature). The noise-debiased power
    profile P(f) = |S(f)|² − Var S(f) within ±α/2 of the centre is fitted, by
    least squares over a grid of roll-offs and centres, with the root-raised-
    cosine overlap power cos²(π(f − c)/(βR)) on |f − c| ≤ βR/2 (each bin's
    model averaged over the bin). Returns (β, fitted centre Hz), or None
    when nothing positive is there."""
    f, S, V, df = sl["f"], sl["S"], sl["V"], sl["df"]
    m = np.abs(f - centre_hz) <= 0.5 * alpha + 2 * df
    if np.count_nonzero(m) < 4:
        return None
    P = np.abs(S[m]) ** 2 - V[m]
    if float(P.sum()) <= 0:
        return None
    w = 1.0 / np.maximum(V[m], 1e-300) ** 2
    fm = f[m]
    sub = (np.arange(8) + 0.5) / 8 - 0.5                     # sub-bin points
    best = (np.inf, None, centre_hz)
    for c in centre_hz + np.arange(-2.0, 2.01, 0.25) * df:
        d = (fm[:, None] + sub[None, :] * df) - c            # [bins, sub]
        for beta in np.linspace(0.04, 1.0, 97):
            half = 0.5 * beta * alpha
            mod = np.where(np.abs(d) <= half, np.cos(np.pi * d / (beta * alpha)) ** 2,
                           0.0).mean(axis=1)
            den = float((w * mod * mod).sum())
            if den <= 0:
                continue
            A = float((w * P * mod).sum()) / den
            if A <= 0:
                continue
            r = float((w * (P - A * mod) ** 2).sum())
            if r < best[0]:
                best = (r, beta, float(c))
    return None if best[1] is None else (float(best[1]), best[2])


def energy_bandwidth(x, fs: float, nfft: int = 1024, frac: float = 0.99) -> dict:
    """{centre_hz, width_hz}: the band holding `frac` of the power ABOVE the
    floor (the floor is the median bin) — the fallback when no clock is
    found."""
    x = np.asarray(x, np.complex64).ravel()
    seg = _segments(x, nfft)
    if seg.shape[0] < 1:
        return {"centre_hz": 0.0, "width_hz": 0.0}
    p = np.fft.fftshift(np.mean(np.abs(np.fft.fft(seg * np.hanning(nfft), axis=1)) ** 2,
                                axis=0))
    ex = np.maximum(p - np.median(p), 0.0)
    if ex.sum() <= 0:
        return {"centre_hz": 0.0, "width_hz": 0.0}
    cum = np.cumsum(ex) / ex.sum()
    q = (1 - frac) / 2
    f = (np.arange(nfft) - nfft // 2) * fs / nfft
    lo, hi = f[np.searchsorted(cum, q)], f[min(nfft - 1, np.searchsorted(cum, 1 - q))]
    return {"centre_hz": 0.5 * (lo + hi), "width_hz": float(hi - lo + fs / nfft)}


def breathe(x, fs: float, alpha: float, conj: bool = False, nfft: int = 256,
            centre_hz: float | None = None, centre_span_hz: float | None = None,
            widths_hz=None, pfa: float = 1e-3, max_signals: int = 4) -> Breath:
    """Sweep every window [c ± w/2] at cycle frequency `alpha` and find where
    the clock lives. `centre_hz` / `centre_span_hz` limit the centres
    searched (default: the whole band); `widths_hz` the widths (default:
    from 2 bins to the full band)."""
    fs = float(fs)
    sl = slice_at(x, fs, alpha, conj, nfft)
    f, S, V, df = sl["f"], sl["S"], sl["V"], sl["df"]
    cs = np.concatenate([[0.0 + 0j], np.cumsum(S)])
    cv = np.concatenate([[0.0], np.cumsum(V)])
    n = f.size
    if centre_hz is None:
        centres = f.copy()
    else:
        span = float(centre_span_hz or fs / 4)
        centres = f[np.abs(f - centre_hz) <= span / 2]
    widths = (np.asarray(widths_hz, float) if widths_hz is not None
              else np.arange(2, n + 1) * df)
    a = float(alpha)
    C, W = np.meshgrid(centres, widths, indexing="ij")
    lo_w, hi_w = C - W / 2, C + W / 2
    if conj:
        # f + α/2 ∈ window and α/2 − f ∈ window
        lo = np.maximum(lo_w - a / 2, a / 2 - hi_w)
        hi = np.minimum(hi_w - a / 2, a / 2 - lo_w)
    else:
        lo = lo_w + a / 2
        hi = hi_w - a / 2
    # bins whose centres lie in [lo, hi]
    i0 = np.clip(np.ceil((lo - f[0]) / df - 1e-9).astype(int), 0, n)
    i1 = np.clip(np.floor((hi - f[0]) / df + 1e-9).astype(int) + 1, 0, n)
    ok = i1 > i0
    num = np.abs(np.where(ok, cs[i1] - cs[i0], 0)) ** 2
    den = np.where(ok, cv[i1] - cv[i0], 1.0)
    stat = np.where(ok, num / np.maximum(den, 1e-300), 0.0)
    rank = stat / math.log(10.0)          # unclipped −log10 p, for choosing
    sig = _sig.from_exponential(stat)
    trials = max(1, int(centres.size * widths.size))
    thr = _sig.family_threshold(pfa, trials)
    seconds = sl["M"] * nfft / fs
    br = Breath(a, bool(conj), centres, widths, sig, {}, [], "cyclic", seconds,
                sl["M"], thr)
    # distinct local maxima in (centre, width): non-maximum suppression
    # many windows can share one valid f-range (for the conjugate feature
    # only one window edge binds on each side); prefer the tightest
    work = rank - 1e-9 * W
    sigs = []
    for _ in range(int(max_signals)):
        k = np.unravel_index(int(np.argmax(work)), work.shape)
        v = float(work[k])
        if v <= thr:
            break
        ci, wi = k
        c0, w0 = float(centres[ci]), float(widths[wi])
        # the TIGHT window that gives this window's valid range
        fl, fh = f[i0[k]] - df / 2, f[i1[k] - 1] + df / 2
        if conj:
            tl, th = min(fl + a / 2, a / 2 - fh), max(fh + a / 2, a / 2 - fl)
        else:
            tl, th = fl - a / 2, fh + a / 2
        c0, w0 = 0.5 * (tl + th), th - tl
        row = rank[ci]
        within = np.flatnonzero(row >= v - 1.0)
        interval = (float(widths[within.min()]), float(widths[within.max()]))
        onset = row > min(3.0, 0.25 * v)
        onset_w = float(widths[np.argmax(onset)]) if onset.any() else w0
        vs = min(v, _sig.SIG_MAX)
        d = {"centre_hz": c0, "width_hz": w0, "significance": vs,
             "family_significance": float(_sig.family(vs, trials)),
             "interval_hz": interval, "onset_hz": onset_w, "rolloff": None,
             "occupied_hz": None}
        if not conj and a > 0:
            fit = rolloff_from_shape(sl, c0, a)
            if fit is not None:
                d["rolloff"], d["centre_fit_hz"] = fit
                d["occupied_hz"] = a * (1.0 + fit[0])
        sigs.append(d)
        # suppress every window that holds this signal's centre, or is
        # centred inside its window: a second maximum is a second signal
        work[(np.abs(C - c0) <= W / 2) | (np.abs(C - c0) <= w0 / 2)] = -np.inf
    if sigs:
        br.best = sigs[0]
        br.signals = sigs
        return br
    e = energy_bandwidth(x, fs)
    br.method = "energy"
    br.best = {"centre_hz": e["centre_hz"], "width_hz": e["width_hz"],
               "significance": float(sig.max()) if sig.size else 0.0,
               "interval_hz": (e["width_hz"], e["width_hz"]), "onset_hz": None,
               "rolloff": None}
    log.info("breathe: no feature at %.1f Hz cleared %.2f — energy fallback", a, thr)
    return br


def to_box(b: Breath, t0: float, t1: float, center_hz: float = 0.0) -> dict:
    """A box from where the clock lives: absolute Hz, the method that drew it
    (the `breathe` colour), and the measurements a detection carries."""
    c = center_hz + b.best.get("centre_hz", 0.0)
    w = b.best.get("width_hz", 0.0)
    return {"t0": float(t0), "t1": float(t1), "f_lo": c - w / 2, "f_hi": c + w / 2,
            "method": "breathe" if b.method == "cyclic" else "energy",
            "colour": _sig.METHOD_COLOURS["breathe" if b.method == "cyclic" else "energy"],
            "measurements": {"alpha_hz": b.alpha_hz, "conj": b.conj,
                             "bandwidth_hz": w, "bandwidth_interval_hz": b.best.get("interval_hz"),
                             "rolloff": b.best.get("rolloff"),
                             "significance": b.best.get("significance"),
                             "bandwidth_method": b.method}}
