# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Following a hopper, and dehopping it (ATK multi-waterfall plan, MH).

Bill, 2026-12-03: *"Can this also help dehop a broadband signal?"*

The non-conjugate symbol-rate line does not care where the carrier is, so
every hop of a frequency hopper draws the SAME α line, in whichever channel
it lands. Three steps, on the all-channel survey's channel grid:

  1. LEARN THE RATE SLOWLY (`learn_rate`). Every channel's normalised
     lag-product spectra are accumulated over the whole record and averaged
     ACROSS channels: on noise that average is Gamma(K·C) (a known null, M0),
     and every hop adds to the same α wherever it landed. Integration across
     all hops finds the symbol rate even when one hop alone is too short or
     too weak. (A parked receiver sees 1/N of the hops; the survey sees all.)
  2. FOLLOW IT FAST (`follow`). With the rate known no α resolution is
     needed: in short windows, on every channel at once, the line's power at
     exactly α = R (and the window's energy over that channel's own typical
     level) says which channel holds the signal in each slice. Consecutive
     slices in one channel make a hop: the hop sequence (time, frequency),
     the hop rate, the dwell, the hopset.
  3. DEHOP (`dehop`). Each dwell is already at baseband in its channel; the
     dwells are stitched in time order into one record — a dehopped signal
     the accumulator, the classifier and the decoders can use as if it never
     hopped. Integration then gains across ALL hops.

    rep = hop_survey(x, fs, channel_hz=25_000, center_hz=…)
    rep.rate_hz, rep.hops, rep.hop_rate_hz, rep.dwell_s, rep.hopset_hz
    rep.dehopped, rep.fs_dehop, rep.dehop_significance, rep.words()

LIMITS, said on the page: the hopset must lie inside the span (a 2.4 MS/s
receiver sees part of most hopsets); a hop must hold enough symbols for the
short-window probe — fast hoppers with few symbols per hop are followed
mostly by their energy plus the rate, less sensitively; symbol timing is not
continuous across hops, so combining across hops is incoherent (magnitudes),
not coherent; carriers off the channel grid are dehopped to their channel
centre (a residual offset stays in the record, which the conjugate line
measures).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from atk_diffusion.cyclo import accumulate as _acc
from atk_diffusion.cyclo.proposer import probe_decimation
from atk_diffusion.cyclo.survey import StreamChannelizer
from atk_diffusion.detect import significance as _sig

log = logging.getLogger(__name__)


@dataclass
class HopReport:
    rate_hz: float
    rate_significance: float
    hops: list                       # [{t0, t1, centre_hz, channel, significance}]
    hop_rate_hz: float
    dwell_s: float
    hopset_hz: list
    dehopped: np.ndarray
    fs_dehop: float
    dehop_significance: float
    best_single_hop_significance: float
    channels: int
    window_s: float
    colour: str = _sig.METHOD_COLOURS["hops"]
    notes: list = field(default_factory=list)

    def words(self) -> str:
        if not self.rate_hz:
            return "no symbol rate common to the channels cleared the line — no hopper followed"
        s = (f"symbol rate {self.rate_hz:,.1f} Hz learned across {self.channels} channels "
             f"(significance {self.rate_significance:.1f}); {len(self.hops)} hops followed "
             f"over {len(self.hopset_hz)} frequencies")
        if self.hop_rate_hz:
            s += f", about {self.hop_rate_hz:,.1f} hops/s (dwell ≈ {self.dwell_s * 1e3:,.1f} ms)"
        if self.dehopped.size:
            s += (f"; dehopped record {self.dehopped.size / self.fs_dehop:,.1f} s — its cyclic "
                  f"significance {self.dehop_significance:.1f} against {self.best_single_hop_significance:.1f} "
                  "for the best single hop")
        return s + "."


def _channelise(x, fs, channel_hz, usable=0.45, signal_bw_hz=None):
    """Channels on the hop grid (spacing `channel_hz`), each filtered to the
    signal's own width (`signal_bw_hz`, default the spacing) and decimated
    to ~2.5× it: noise outside the signal never reaches the lag products."""
    bw = float(signal_bw_hz or channel_hz)
    chz = StreamChannelizer(fs, channel_hz, bw, probe_decimation(fs, bw), usable)
    Y = chz.push(np.asarray(x, np.complex64))
    return Y, chz


def learn_rate(Y, fs_c: float, segment: int = 1024, alpha_min_hz: float = 300.0,
               pfa: float = 1e-3, alpha_max_hz: float | None = None) -> dict:
    """{rate_hz, significance, threshold, profile, alphas}: the symbol rate
    common to the channels.

    Every segment's normalised lag-product spectra (noise cells Exp(1)) are
    combined ACROSS channels with weights from each channel's excess energy
    in that segment (Σ_c w = 1): the hop's channel carries most of the
    weight even a little below the floor, and the empty channels add little
    noise. On noise the weighted cells still have mean 1 and variance
    Σ w² (the energy at α = 0 is independent of the cells at α ≠ 0), so the
    accumulated mean is moment-matched to a Gamma with K² / (var·Σ_k Σ_c w²)
    averages — a known null (M0). Uniform weights reduce it to the plain
    cross-channel mean."""
    Y = np.atleast_2d(Y)
    C, N = Y.shape
    g = _acc.AccumulatorGeometry(segment=int(segment), conj=False)
    stats = _acc.SegmentStats(fs_c, g)
    n = stats.n
    K = N // n
    if K < 1:
        return {"rate_hz": 0.0, "significance": 0.0, "threshold": float("inf")}
    E = np.stack([np.mean(np.abs(Y[:, k * n:(k + 1) * n]) ** 2, axis=1) for k in range(K)])
    floor = np.median(E, axis=0, keepdims=True)              # each channel's own level
    ex = np.clip(E / np.maximum(floor, 1e-30) - 1.0, 0.0, None) ** 2
    wsum = ex.sum(axis=1, keepdims=True)
    Wt = np.where(wsum > 0, ex / np.maximum(wsum, 1e-30), 1.0 / C)   # [K, C]
    acc = np.zeros((len(stats.lags), n))
    w2 = 0.0
    for k in range(K):
        sk = stats.compute(Y[:, k * n:(k + 1) * n])[:, 0]          # [C, L, n]
        acc += np.tensordot(Wt[k], sk, axes=(0, 0))
        w2 += float(np.sum(Wt[k] ** 2))
    cross = acc / K
    best = cross.max(axis=0)
    shape = K * K / max(w2 * stats.var_cell, 1e-30)
    L = len(stats.lags)
    sig = _sig.family(_sig.from_known_floor(best, shape), L)
    a = stats.alphas
    ok = stats.valid & (a >= alpha_min_hz)
    if alpha_max_hz:
        ok &= a <= float(alpha_max_hz)       # a symbol rate is below the band it fills
    trials = int(np.count_nonzero(ok))
    thr = _sig.family_threshold(pfa, trials)
    if not ok.any():
        return {"rate_hz": 0.0, "significance": 0.0, "threshold": thr}
    s = np.where(ok, sig, 0.0)
    i = int(np.argmax(s))
    rate = float(a[i])
    if 0 < i < a.size - 1 and best[i - 1] > 0 and best[i + 1] > 0:
        y0, y1, y2 = np.log(best[i - 1:i + 2])
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            rate += 0.5 * (y0 - y2) / den * (a[1] - a[0])
    # fold to the fundamental (a clock also lights its harmonics)
    for k in (2, 3, 4):
        j = int(np.argmin(np.abs(a - rate / k)))
        if a[j] >= alpha_min_hz and s[j] > thr and s[j] > 0.3 * s[i]:
            rate = float(a[j])
    return {"rate_hz": rate if s[i] > thr else 0.0, "significance": float(s[i]),
            "threshold": thr, "profile": s, "alphas": a, "segments": K,
            "averages": shape}


def _line_power(y: np.ndarray, fs: float, alpha: float) -> np.ndarray:
    """|Σ (|y|² − mean)·e^{−j2παn/fs}|² over the last axis."""
    env = (y.real ** 2 + y.imag ** 2).astype(np.float64)
    env = env - env.mean(axis=-1, keepdims=True)
    n = env.shape[-1]
    ph = np.exp(-2j * np.pi * float(alpha) * np.arange(n) / fs)
    return np.abs(env @ ph) ** 2


def follow(Y, fs_c: float, centres_hz, rate_hz: float, window_s: float = 0.01,
           pfa: float = 1e-3) -> dict:
    """{table [W, C] significance, energy_sig, line_sig, best [W], accepted [W],
    t [W], threshold} — for every short window and every channel, how strongly
    it holds the signal: the window's energy over that channel's own typical
    level (an empirical gamma, since the hopper is absent most of the time)
    plus the line's power at α = R over its typical level (Exp(1) on noise).
    The two are independent on noise, so their significances add (Fisher)."""
    Y = np.atleast_2d(Y)
    C, N = Y.shape
    w = max(16, int(round(window_s * fs_c)))
    W = N // w
    blk = Y[:, : W * w].reshape(C, W, w)
    E = np.mean(blk.real ** 2 + blk.imag ** 2, axis=2).T          # [W, C]
    med = np.median(E, axis=0, keepdims=True)
    mad = np.median(np.abs(E - med), axis=0, keepdims=True) * 1.4826
    n_eff = np.clip((med / np.maximum(mad, 1e-30)) ** 2, 1.0, 1e6)
    e_sig = np.zeros_like(E)
    for c in range(C):
        e_sig[:, c] = _sig.from_known_floor(E[:, c] / med[0, c], float(n_eff[0, c]))
    Lp = np.stack([_line_power(blk[c], fs_c, rate_hz) for c in range(C)], axis=1)  # [W, C]
    lmed = np.median(Lp, axis=0, keepdims=True)
    l_sig = _sig.from_exponential(Lp / np.maximum(lmed, 1e-30) * math.log(2.0))
    # Fisher: −2 Σ ln p ~ χ²₄ on noise → its survival, in significance
    tot = (e_sig + l_sig) * math.log(10.0)                         # −ln p1 − ln p2
    comb = _sig.from_logp(-tot + np.log1p(tot))                    # χ²₄ sf: e^{−x}(1 + x)
    best = np.argmax(comb, axis=1)
    bval = comb[np.arange(W), best]
    thr = _sig.family_threshold(pfa, C)
    return {"table": comb, "energy_sig": e_sig, "line_sig": l_sig, "best": best,
            "best_sig": bval, "accepted": bval > thr, "threshold": thr,
            "t": (np.arange(W) + 0.5) * w / fs_c, "window_samples": w,
            "centres_hz": np.asarray(centres_hz, float)}


def hops_from(fw: dict, fs_c: float, max_gap: int = 2) -> list:
    """Consecutive accepted windows in one channel → hops (a window or two of
    disagreement inside a hop is bridged)."""
    w = fw["window_samples"]
    out = []
    cur = None
    for i, (ok, c, s) in enumerate(zip(fw["accepted"], fw["best"], fw["best_sig"])):
        if not ok:
            continue
        if cur and c == cur["channel"] and i - cur["last"] <= max_gap + 1:
            cur["last"] = i
            cur["significance"] = max(cur["significance"], float(s))
            continue
        if cur:
            out.append(cur)
        cur = {"channel": int(c), "first": i, "last": i, "significance": float(s)}
    if cur:
        out.append(cur)
    for h in out:
        h["t0"] = h["first"] * w / fs_c
        h["t1"] = (h["last"] + 1) * w / fs_c
        h["centre_hz"] = float(fw["centres_hz"][h["channel"]])
    return out


def dehop(Y, fs_c: float, hops: list) -> np.ndarray:
    """The dwells, each at baseband in its own channel, stitched in time
    order (an incoherent join: symbol timing restarts at every hop)."""
    Y = np.atleast_2d(Y)
    parts = []
    for h in sorted(hops, key=lambda d: d["t0"]):
        a, b = int(round(h["t0"] * fs_c)), int(round(h["t1"] * fs_c))
        parts.append(Y[h["channel"], a:b])
    return np.concatenate(parts).astype(np.complex64) if parts else np.zeros(0, np.complex64)


def _rate_sig(y: np.ndarray, fs: float, rate: float, segment: int) -> float:
    """Accumulated significance at the rate (per-burst: every piece a
    segment), for comparing a dehopped record with a single hop."""
    if y.size < 64:
        return 0.0
    acc = _acc.CyclicAccumulator(fs, _acc.AccumulatorGeometry(segment=segment, conj=False),
                                 mode="per_burst")
    for i in range(0, y.size, segment):
        acc.push_burst(y[i:i + segment])
    st = acc.state(features=False)
    j = int(np.argmin(np.abs(st.alphas - rate)))
    return float(st.significance[0, 0, max(0, j - 1):j + 2].max())


def hop_survey(x, fs: float, channel_hz: float = 25_000.0, center_hz: float = 0.0,
               window_s: float = 0.01, segment: int = 1024, pfa: float = 1e-3,
               usable: float = 0.45, signal_bw_hz: float | None = None) -> HopReport:
    """Learn the rate across the channels, follow the hops, dehop.
    `signal_bw_hz`: the hopper's own width if known (breathing gives it);
    default half the channel spacing."""
    bw = float(signal_bw_hz or 0.5 * channel_hz)
    Y, chz = _channelise(x, fs, channel_hz, usable, bw)
    fs_c = chz.fs_out
    lr = learn_rate(Y, fs_c, segment, pfa=pfa, alpha_max_hz=bw)
    rate = lr["rate_hz"]
    if not rate:
        return HopReport(0.0, lr["significance"], [], 0.0, 0.0, [], np.zeros(0, np.complex64),
                         fs_c, 0.0, 0.0, Y.shape[0], window_s,
                         notes=["no common symbol rate cleared the line"])
    fw = follow(Y, fs_c, center_hz + chz.centres, rate, window_s, pfa)
    hops = hops_from(fw, fs_c)
    dur = np.array([h["t1"] - h["t0"] for h in hops]) if hops else np.zeros(0)
    starts = np.array([h["t0"] for h in hops])
    dwell = float(np.median(dur)) if dur.size else 0.0
    hop_rate = (float(1.0 / np.median(np.diff(starts))) if starts.size > 2 else 0.0)
    rec = dehop(Y, fs_c, hops)
    seg = int(min(segment, 2 ** int(math.log2(max(64, int(dwell * fs_c)))))) if dwell else segment
    d_sig = _rate_sig(rec, fs_c, rate, seg)
    single = 0.0
    for h in sorted(hops, key=lambda d: -d["significance"])[:5]:
        a, b = int(round(h["t0"] * fs_c)), int(round(h["t1"] * fs_c))
        single = max(single, _rate_sig(Y[h["channel"], a:b], fs_c, rate, seg))
    hopset = sorted({round(h["centre_hz"], 1) for h in hops})
    rep = HopReport(rate, lr["significance"], hops, hop_rate, dwell, hopset, rec, fs_c,
                    d_sig, single, Y.shape[0], window_s)
    log.info("hop survey: %s", rep.words())
    return rep


def hop_accuracy(hops: list, truth: list) -> dict:
    """{hit_rate, seen_rate, false_rate}: a truth hop (t0, t1, centre_hz) is
    HIT when a followed hop in its channel covers more than half of it, SEEN
    when one overlaps it at all; a followed hop overlapping no truth hop in
    its channel is false."""
    hit = 0
    for t0, t1, fc in truth:
        for h in hops:
            if abs(h["centre_hz"] - fc) < 1.0:
                ov = min(t1, h["t1"]) - max(t0, h["t0"])
                if ov > 0.5 * (t1 - t0):
                    hit += 1
                    break
    seen = sum(1 for t0, t1, fc in truth
               if any(abs(h["centre_hz"] - fc) < 1.0 and min(t1, h["t1"]) > max(t0, h["t0"])
                      for h in hops))
    false = 0
    for h in hops:
        if not any(abs(h["centre_hz"] - fc) < 1.0 and min(t1, h["t1"]) > max(t0, h["t0"])
                   for t0, t1, fc in truth):
            false += 1
    return {"hit_rate": hit / max(1, len(truth)), "seen_rate": seen / max(1, len(truth)),
            "false_rate": false / max(1, len(hops)),
            "hits": hit, "seen": seen, "truth": len(truth), "followed": len(hops)}


#: one colour per emitter, all in the hops family (method colour first), so a
#: result still says how it was produced.
EMITTER_COLOURS = (_sig.METHOD_COLOURS["hops"], "#3dffc8", "#d4ff3d", "#3dff7a")


def emitter_rates(lr: dict, max_emitters: int = 3) -> list:
    """[(rate_hz, significance)] — the learned rate first, then any other
    rate whose cross-channel line clears the same false-alarm line and is
    not a harmonic or sub-harmonic (×/÷ 2, 3, 4) of one already taken:
    several hoppers with different symbol rates sharing the band. (Two
    hoppers with the SAME rate read as one here; the hop table then shows
    two hops at once in different channels.)"""
    out = []
    if not lr.get("rate_hz"):
        return out
    out.append((float(lr["rate_hz"]), float(lr["significance"])))
    s, a, thr = lr.get("profile"), lr.get("alphas"), float(lr.get("threshold", math.inf))
    if s is None or a is None or len(a) < 3:
        return out
    s = np.array(s, float)
    da = float(a[1] - a[0])
    while len(out) < max_emitters:
        for r, _ in out:
            for k in (1, 2, 3, 4):
                for f in (r * k, r / k):
                    s[np.abs(a - f) <= 3 * da] = 0.0
        i = int(np.argmax(s))
        if s[i] <= thr:
            break
        out.append((float(a[i]), float(s[i])))
    return out
