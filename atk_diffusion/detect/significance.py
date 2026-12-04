# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Significance — the ONE unit every waterfall speaks
(ATK multi-waterfall plan, M0).

Every channel of every waterfall in the multi-waterfall plan (energy, CFAR,
spectral kurtosis, the cyclic α-slices, the calming cyclic accumulator,
cross-correlation) is turned into the same number:

        significance = −log₁₀ p

where p is the probability that NOISE ALONE would give a value at least
this large. 1 means one chance in ten, 3 one in a thousand, 6 one in a
million. A person reading any of these waterfalls reads the same number,
and a network fed this unit cannot be fooled by one channel's scaling.

WHERE THE NULL IS KNOWN, IT IS COMPUTED EXACTLY (no constant anybody typed):

  * `from_exponential`       a cell that is Exp(1) under noise (a
                             periodogram cell over a known floor, the
                             lag-domain α statistic at one lag).
  * `from_lag_statistic`     the lag profile's statistic (`cyclo.scf.
                             lag_profile`): the maximum of L Exp(1)
                             variates.
  * `from_known_floor`       a cell that is the MEAN of n exponentials over
                             a known floor (an averaged spectrum):
                             Gamma(n, 1/n).
  * `from_db_above_floor`    the same, for the spectrogram tile's dB above
                             the floor.
  * `from_cfar_ratio`        a cell over the mean of N training cells (cell-
                             averaging CFAR), max of `pool` frames — the
                             exact formula `dsp.cfar.pfa_of_alpha` uses.
  * `from_os_cfar`           order-statistic CFAR (`cyclo.probes.os_ccdf`).
  * `from_coherence`         magnitude-squared coherence with K independent
                             averages: P(γ² > c) = (1 − c)^(K−1) — the
                             spectral coherence and the cross-spectral
                             coherence of two receivers (M6).
  * `from_spectral_kurtosis` the generalised spectral kurtosis estimator
                             (Nita & Gary) over M frames: Gaussian noise
                             gives mean 1, variance 4M²/((M−1)(M+2)(M+3))
                             ≈ 4/M; two-sided (bursts push it up, steady
                             tones push it down); its null is simulated
                             once per M (seeded, exact to 1/200,000) and
                             continued by fitted tails, because SK is
                             skewed and no closed form fits both tails.

WHERE IT IS NOT KNOWN, IT IS MEASURED: `EmpiricalNull` — the statistic's
values on a terminated capture or on the receiver's own quiet stretches,
stored with the receiver profile (under rf_data) and DATED, so a stale null
says it is stale. Its p-value is (1 + #values ≥ x) / (n + 1); it cannot
claim more significance than log₁₀(n + 1), and says so.

SEARCHING MANY CELLS COSTS SIGNIFICANCE. The largest of a thousand noise
cells is about 3 on this scale by construction; `family` applies the exact
Šidák correction for the number of cells searched, so "the best α in this
channel" is reported honestly.

The unit is numpy only (no scipy): the regularised incomplete gamma it needs
is computed here, in log space, so a significance of 40 is a number, not an
underflow.
"""

from __future__ import annotations

import datetime as _dt
import functools
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

LN10 = math.log(10.0)

#: Significance is clipped here: beyond it the null's own approximations
#: (independence, Gaussianity of the noise) are the limit, not the number.
SIG_MAX = 300.0

#: The colours of how a result was produced, the same on every page
#: (Bill's rule: bright, colour-coded by method). energy / cyclic / learned
#: are `detect.boxes`' own; the rest are the multi-waterfall plan's.
METHOD_COLOURS = {
    "energy": "#e0e0e0",        # boxes.ENERGY_COLOUR
    "cfar": "#b8c4d6",
    "kurtosis": "#ffb000",
    "cyclic": "#ff5400",        # boxes.CYCLIC_COLOUR (vermilion)
    "accumulated": "#ff8a3d",   # the calming cyclic waterfall
    "breathe": "#ffe066",
    "hops": "#7dff4f",
    "learned": "#ff00dd",       # boxes.AI_COLOUR (magenta)
    "stack": "#c58cff",
    "xcorr": "#26d9ff",
    "fused": "#ffd23f",         # the fuser: gold, drawn brightest
}

METHOD_WORDS = {
    "energy": "energy above the floor",
    "cfar": "CFAR (power over the local floor)",
    "kurtosis": "spectral kurtosis (non-Gaussian structure)",
    "cyclic": "cyclostationary (a cycle frequency)",
    "accumulated": "cyclic, accumulated over the dwell",
    "breathe": "breathing bandwidth (where the clock lives)",
    "hops": "hop following",
    "learned": "learned detector",
    "stack": "stack finder (every detector at once)",
    "xcorr": "cross-correlation (two receivers)",
    "fused": "fused (all of them)",
}


# ---------------------------------------------------------------------------
# From log p to significance
# ---------------------------------------------------------------------------
def from_logp(logp) -> np.ndarray:
    """Significance from natural-log p-values (≤ 0)."""
    lp = np.minimum(np.asarray(logp, dtype=np.float64), 0.0)
    return np.clip(-lp / LN10, 0.0, SIG_MAX)


def from_p(p) -> np.ndarray:
    """Significance from p-values."""
    p = np.asarray(p, dtype=np.float64)
    with np.errstate(divide="ignore"):
        lp = np.log(np.clip(p, 0.0, 1.0))
    return from_logp(np.where(np.isfinite(lp), lp, -SIG_MAX * LN10))


def to_p(sig) -> np.ndarray:
    return np.power(10.0, -np.asarray(sig, dtype=np.float64))


def words(sig: float) -> str:
    """"3.0 — one in 1,000 by noise alone"."""
    s = float(sig)
    if not math.isfinite(s) or s <= 0:
        return "0.0 — what noise gives all the time"
    if s >= 15:
        return f"{s:.1f} — beyond one in 10^{int(s)} by noise alone"
    return f"{s:.1f} — one in {10 ** s:,.0f} by noise alone"


def family(sig, trials: int) -> np.ndarray:
    """Šidák: the significance of the best of `trials` independent cells,
    p_family = 1 − (1 − p)^trials. Tiny p → p·trials, done in logs."""
    m = max(1, int(trials))
    s = np.asarray(sig, dtype=np.float64)
    if m == 1:
        return s.copy()
    lp = -s * LN10
    p = np.exp(lp)
    with np.errstate(divide="ignore", invalid="ignore"):
        exact = np.log(-np.expm1(m * np.log1p(-np.minimum(p, 1 - 1e-16))))
    approx = lp + math.log(m)
    lpf = np.where(p < 1e-8, approx, exact)
    return from_logp(lpf)


def family_threshold(pfa: float, trials: int) -> float:
    """The per-cell significance a cell must clear so that the best of
    `trials` noise cells exceeds it with probability `pfa`."""
    m = max(1, int(trials))
    p_cell = -math.expm1(math.log1p(-float(pfa)) / m)
    return float(-math.log10(max(p_cell, 1e-300)))


# ---------------------------------------------------------------------------
# Regularised incomplete gamma, in logs (numpy only)
# ---------------------------------------------------------------------------
def _lgamma(a):
    return np.vectorize(math.lgamma, otypes=[float])(a)


def log_gammaincc(a, x, iters: int = 400) -> np.ndarray:
    """log Q(a, x) = log Γ(a, x)/Γ(a), vectorised, stable far into the tail.
    Series for P when x < a + 1, Lentz continued fraction for Q otherwise
    (Numerical Recipes §6.2)."""
    a = np.asarray(a, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    a, x = np.broadcast_arrays(a, x)
    a = a.astype(np.float64).copy()
    x = np.maximum(x.astype(np.float64), 0.0)
    out = np.zeros(a.shape)
    lg = _lgamma(a) if a.size else a
    pre = np.where(x > 0, a * np.log(np.maximum(x, 1e-300)) - x - lg, -np.inf)
    ser = x < a + 1.0
    # series: P = e^pre · Σ x^n / (a (a+1) … (a+n))
    if np.any(ser):
        aa, xx, pp = a[ser], x[ser], pre[ser]
        ap = aa.copy()
        term = 1.0 / aa
        tot = term.copy()
        for _ in range(iters):
            ap = ap + 1.0
            term = term * xx / ap
            tot = tot + term
            if np.all(np.abs(term) < np.abs(tot) * 1e-15):
                break
        P = np.exp(pp) * tot
        P = np.clip(P, 0.0, 1.0)
        with np.errstate(divide="ignore"):
            out[ser] = np.where(P < 1.0, np.log1p(-P), -np.inf)
    cf = ~ser
    if np.any(cf):
        aa, xx, pp = a[cf], x[cf], pre[cf]
        tiny = 1e-300
        b = xx + 1.0 - aa
        c = np.full(aa.shape, 1.0 / tiny)
        d = 1.0 / b
        h = d.copy()
        for i in range(1, iters + 1):
            an = -i * (i - aa)
            b = b + 2.0
            d = an * d + b
            d = np.where(np.abs(d) < tiny, tiny, d)
            c = b + an / c
            c = np.where(np.abs(c) < tiny, tiny, c)
            d = 1.0 / d
            delta = d * c
            h = h * delta
            if np.all(np.abs(delta - 1.0) < 1e-15):
                break
        out[cf] = pp + np.log(np.maximum(h, 1e-300))
    return np.minimum(out, 0.0)


def log_gammainc(a, x) -> np.ndarray:
    """log P(a, x) (the lower tail), from Q."""
    lq = log_gammaincc(a, x)
    with np.errstate(divide="ignore"):
        return np.log(np.maximum(-np.expm1(lq), 1e-300))


def _erfc(x) -> np.ndarray:
    """erfc for x ≥ 0, vectorised (Numerical Recipes erfcc, relative error
    < 1.2e-7) — numpy has no erfc and scipy may be absent."""
    z = np.abs(np.asarray(x, dtype=np.float64))
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (
        0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
        + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    return t * np.exp(poly)


def log_norm_sf(z) -> np.ndarray:
    """log P(Z > z) for a standard normal, vectorised and stable far into
    the upper tail."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty(z.shape)
    pos = z >= 0
    zp = z[pos]
    t = 1.0 / (1.0 + 0.5 * zp / math.sqrt(2.0))
    zz = zp / math.sqrt(2.0)
    poly = (-zz * zz - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (
        0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398
        + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    out[pos] = np.log(0.5 * t) + poly
    zn = z[~pos]
    out[~pos] = np.log1p(-0.5 * _erfc(-zn / math.sqrt(2.0)))
    return out


def log_norm_cdf(z) -> np.ndarray:
    return log_norm_sf(-np.asarray(z, dtype=np.float64))


#: Above this many averages the known-floor null uses the Wilson–Hilferty
#: cube-root normal form of the gamma (fast, and within a few per cent of
#: the exact tail out to 10⁻⁶ — checked in the tests); at or below it, the
#: exact incomplete gamma.
WH_ABOVE = 64.0


# ---------------------------------------------------------------------------
# Known nulls
# ---------------------------------------------------------------------------
def from_exponential(stat, mean: float = 1.0) -> np.ndarray:
    """A cell that is exponential with `mean` under noise: p = e^(−x/mean)."""
    x = np.asarray(stat, dtype=np.float64) / float(mean)
    return from_logp(-np.maximum(x, 0.0))


def _log_max_exp(t, L: int) -> np.ndarray:
    """log P(max of L Exp(1) > t) = log(1 − (1 − e^−t)^L)."""
    t = np.maximum(np.asarray(t, dtype=np.float64), 0.0)
    L = max(1, int(L))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = L * np.log1p(-np.exp(-np.maximum(t, 1e-12)))
        exact = np.log(-np.expm1(q))
    return np.where(t > 30.0, math.log(L) - t, exact)


def from_lag_statistic(stat, n_lags: int = 1) -> np.ndarray:
    """The lag profile's statistic N·|R(α,τ)|²/R(0,0)² maximised over
    `n_lags` lags: the max of L Exp(1) variates under a stationary null
    (`cyclo.scf.lag_profile`'s own derivation)."""
    return from_logp(_log_max_exp(stat, n_lags))


def max_exp_median(n_lags: int) -> float:
    """Median of the max of L Exp(1) variates: −ln(1 − 0.5^(1/L)) (2.96 for
    the lag profile's 13 lags — `cyclo.scf._MAX_L_MEDIAN`)."""
    L = max(1, int(n_lags))
    return float(-math.log(-math.expm1(math.log(0.5) / L)))


def from_lag_ratio(ratio, n_lags: int = 13) -> np.ndarray:
    """`cyclo.scf.local_ratio` of a lag profile → significance. The ratio is
    the statistic over its local median, so multiplying by the median of
    the max of L exponentials puts it back on the exact scale — and makes
    the answer independent of the window's energy factor (verified on noise
    in the M0 tests)."""
    r = np.maximum(np.asarray(ratio, dtype=np.float64), 0.0)
    return from_lag_statistic(r * max_exp_median(n_lags), n_lags)


def from_known_floor(x_over_floor, n_avg: float = 1.0) -> np.ndarray:
    """A cell that is the mean of `n_avg` independent exponentials, in units
    of a KNOWN floor: x ~ Gamma(n, 1/n), p = Q(n, n·x)."""
    n = max(1.0, float(n_avg))
    x = np.asarray(x_over_floor, dtype=np.float64)
    if n == 1.0:
        return from_exponential(x)
    if n > WH_ABOVE:
        c = 1.0 / (9.0 * n)
        z = (np.cbrt(np.maximum(x, 0.0)) - (1.0 - c)) / math.sqrt(c)
        return from_logp(log_norm_sf(z))
    return from_logp(log_gammaincc(n, n * np.maximum(x, 0.0)))


def from_db_above_floor(db, n_avg: float = 1.0) -> np.ndarray:
    """The spectrogram tile's dB above the floor → significance."""
    return from_known_floor(np.power(10.0, np.asarray(db, np.float64) / 10.0),
                            n_avg)


def from_cfar_ratio(ratio, n_eff: float, pool: int = 1) -> np.ndarray:
    """Cell over the mean of `n_eff` training cells, each a max of `pool`
    exponentials (cell-averaging CFAR). The exact formula of
    `dsp.cfar.pfa_of_alpha`, vectorised:
        P = Σ_k (−1)^(k+1) C(p,k) Π_{i≤p} (i/(i + k·a))^N,  a = ratio/N."""
    r = np.maximum(np.asarray(ratio, dtype=np.float64), 0.0)
    N = float(n_eff)
    p = max(1, int(pool))
    a = r / N
    if p == 1:
        return from_logp(-N * np.log1p(a))
    i = np.arange(1, p + 1, dtype=np.float64)
    tot = np.zeros(r.shape)
    for k in range(1, p + 1):
        lg = N * np.sum(np.log(i[None, :] / (i[None, :] + k * a.reshape(-1, 1))),
                        axis=1).reshape(r.shape)
        tot = tot + (-1.0) ** (k + 1) * math.comb(p, k) * np.exp(lg)
    return from_p(np.clip(tot, 1e-300, 1.0))


def from_os_cfar(ratio, K: int, k: int | None = None) -> np.ndarray:
    """Order-statistic CFAR: cell over the k-th smallest of K references."""
    from atk_diffusion.cyclo.probes import os_ccdf
    r = np.asarray(ratio, dtype=np.float64)
    return from_p(os_ccdf(r.ravel(), int(K), k).reshape(r.shape))


def from_coherence(gamma, n_avg: float) -> np.ndarray:
    """Magnitude coherence |γ| (0..1) from K independent averages:
    P(|γ|² > c) = (1 − c)^(K−1) under independence."""
    g2 = np.clip(np.abs(np.asarray(gamma, dtype=np.float64)) ** 2, 0.0,
                 1.0 - 1e-16)
    K = max(2.0, float(n_avg))
    return from_logp((K - 1.0) * np.log1p(-g2))


def sk_moments(M: int) -> tuple:
    """(mean, variance, third central moment) of the generalised SK
    estimator on complex Gaussian noise (one-frame cells, M frames). The
    third moment is the Nita–Gary form with the factor measured here on
    noise (16, not 8, for |X|² of complex samples — the M0 test checks it)."""
    M = float(M)
    var = 4.0 * M * M / ((M - 1.0) * (M + 2.0) * (M + 3.0))
    mu3 = (16.0 * M ** 3 * (5.0 * M - 7.0)
           / ((M - 1.0) ** 2 * (M + 2.0) * (M + 3.0) * (M + 4.0) * (M + 5.0)))
    return 1.0, var, mu3


def spectral_kurtosis(power_frames) -> np.ndarray:
    """The generalised spectral kurtosis estimator (Nita & Gary 2010) over
    the first axis: SK = (M+1)/(M−1) · (M·ΣP²/(ΣP)² − 1). Gaussian noise → 1;
    a steady tone → about 0; a burst that fills part of the frames → above 1.
    `power_frames` [M, …] are |X|² of M frames."""
    P = np.asarray(power_frames, dtype=np.float64)
    M = P.shape[0]
    if M < 4:
        raise ValueError("spectral kurtosis needs at least four frames")
    s1 = P.sum(axis=0)
    s2 = (P * P).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sk = (M + 1.0) / (M - 1.0) * (M * s2 / np.maximum(s1 * s1, 1e-300)
                                      - 1.0)
    return sk


#: Draws in the simulated SK null (per M, cached in-process; seeded, so the
#: null is the same on every run). Its tails are exact down to ~1/n; beyond
#: that a fitted tail continues them, scaled to meet the simulation.
SK_NULL_DRAWS = 200_000
_SK_TAIL_MIN = 20


@functools.lru_cache(maxsize=16)
def _sk_null(M: int) -> np.ndarray:
    rng = np.random.default_rng(0x5C0FFEE + int(M))
    out = []
    left = SK_NULL_DRAWS
    chunk = max(1000, int(4_000_000 // max(1, M)))
    while left > 0:
        n = min(chunk, left)
        P = rng.exponential(1.0, (int(M), n))
        out.append(spectral_kurtosis(P))
        left -= n
    return np.sort(np.concatenate(out))


def _sk_upper_fit(x, M) -> np.ndarray:
    mean, var, mu3 = sk_moments(M)
    skew = mu3 / var ** 1.5
    shape = 4.0 / (skew * skew)
    scale = math.sqrt(var / shape)
    shift = mean - shape * scale
    return log_gammaincc(shape, np.maximum((x - shift) / scale, 0.0))


def _sk_lower_fit(x, M) -> np.ndarray:
    _mean, var, _mu3 = sk_moments(M)
    s2 = math.log1p(var)
    z = (np.log(np.maximum(x, 1e-300)) + 0.5 * s2) / math.sqrt(s2)
    return _log_norm_cdf(z)


def _log_norm_cdf(z) -> np.ndarray:
    return log_norm_cdf(z)


def _sk_logp_tail(x, M, upper: bool) -> np.ndarray:
    tab = _sk_null(int(M))
    n = tab.size
    x = np.asarray(x, dtype=np.float64)
    if upper:
        cnt = n - np.searchsorted(tab, x, side="left")
        x0 = tab[n - _SK_TAIL_MIN]
        fit, fit0 = _sk_upper_fit(x, M), _sk_upper_fit(np.array([x0]), M)[0]
    else:
        cnt = np.searchsorted(tab, x, side="right")
        x0 = tab[_SK_TAIL_MIN - 1]
        fit, fit0 = _sk_lower_fit(x, M), _sk_lower_fit(np.array([x0]), M)[0]
    mc = np.log((1.0 + cnt) / (n + 1.0))
    p0 = math.log((1.0 + _SK_TAIL_MIN) / (n + 1.0))
    ext = np.minimum(fit - fit0 + p0, p0)
    return np.where(cnt >= _SK_TAIL_MIN, mc, ext)


def from_spectral_kurtosis(sk, M: int, sided: str = "two") -> np.ndarray:
    """SK over M frames → significance. SK is visibly skewed for small M and
    no closed form fits both tails (measured: a normal or a two-moment gamma
    misstates them by up to fifty times at 10⁻³). So the null is SIMULATED
    once per M (seeded, cached — exact in both tails down to 1/200,000) and
    continued beyond that by a fitted tail scaled to meet the simulation:
    Pearson III above (mean, variance and skew matched), log-normal below.
    `sided` "two" (default), "upper" (bursts) or "lower" (tones)."""
    M = int(M)
    x = np.asarray(sk, dtype=np.float64)
    if sided == "upper":
        return from_logp(_sk_logp_tail(x, M, True))
    if sided == "lower":
        return from_logp(_sk_logp_tail(x, M, False))
    lq = _sk_logp_tail(x, M, True)
    lp = _sk_logp_tail(x, M, False)
    return from_logp(np.minimum(np.minimum(lq, lp) + math.log(2.0), 0.0))


# ---------------------------------------------------------------------------
# Measured nulls
# ---------------------------------------------------------------------------
#: An empirical null older than this says so (receivers drift, antennas move).
NULL_STALE_DAYS = 90

#: Values kept in a stored null (sorted; the tail is what matters).
NULL_MAX_VALUES = 200_000


@dataclass
class EmpiricalNull:
    """A statistic's distribution on noise, measured, stored and dated.

    `values` are sorted ascending. `source` says where they came from
    ("terminated capture", "quiet stretches of <file>"). Saved under the
    receiver profile: `rf_data\\profiles\\<profile>\\nulls\\<statistic>.npz`
    (`path_for`)."""
    statistic: str
    values: np.ndarray
    source: str = ""
    profile: str = ""
    created: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        v = np.asarray(self.values, dtype=np.float64).ravel()
        v = v[np.isfinite(v)]
        if v.size > NULL_MAX_VALUES:
            # keep every value of the upper tail, thin the bulk evenly
            v = np.sort(v)
            keep_tail = NULL_MAX_VALUES // 2
            bulk = v[:-keep_tail]
            idx = np.linspace(0, bulk.size - 1, NULL_MAX_VALUES - keep_tail
                              ).astype(np.int64)
            self.meta = dict(self.meta, thinned_from=int(v.size))
            v = np.concatenate([bulk[idx], v[-keep_tail:]])
        self.values = np.sort(v)
        if not self.created:
            self.created = _dt.date.today().isoformat()

    @property
    def n(self) -> int:
        return int(self.values.size)

    @property
    def max_significance(self) -> float:
        """The most this null can say: log₁₀(n + 1)."""
        return math.log10(self.n + 1)

    def age_days(self, today: _dt.date | None = None) -> int:
        try:
            d = _dt.date.fromisoformat(self.created[:10])
        except ValueError:
            return 10 ** 6
        return ((today or _dt.date.today()) - d).days

    def stale(self) -> bool:
        return self.age_days() > NULL_STALE_DAYS

    def pvalue(self, x) -> np.ndarray:
        """(1 + #values ≥ x) / (n + 1) — never zero, never over-claimed."""
        x = np.asarray(x, dtype=np.float64)
        ge = self.n - np.searchsorted(self.values, x, side="left")
        return (1.0 + ge) / (self.n + 1.0)

    def significance(self, x) -> np.ndarray:
        return from_p(self.pvalue(x))

    def describe(self) -> str:
        bits = [f"{self.statistic}: an empirical null of {self.n:,} values",
                f"from {self.source or 'an unstated source'}",
                f"measured {self.created}"]
        if self.stale():
            bits.append(f"STALE ({self.age_days()} days old — measure it "
                        "again on a terminated capture)")
        bits.append(f"it can say at most {self.max_significance:.1f}")
        return ", ".join(bits)

    # -- storage ---------------------------------------------------------------
    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        head = json.dumps({"statistic": self.statistic, "source": self.source,
                           "profile": self.profile, "created": self.created,
                           "meta": self.meta})
        tmp = path.with_suffix(".tmp.npz")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, values=self.values,
                                head=np.array(head))
        tmp.replace(path)
        log.info("empirical null saved: %s (%d values)", path, self.n)
        return path

    @classmethod
    def load(cls, path) -> "EmpiricalNull":
        path = Path(path)
        try:
            with np.load(path, allow_pickle=False) as z:
                head = json.loads(str(z["head"]))
                vals = np.asarray(z["values"], dtype=np.float64)
        except Exception:
            log.error("could not read the empirical null %s", path,
                      exc_info=True)
            raise
        return cls(head.get("statistic", path.stem), vals,
                   head.get("source", ""), head.get("profile", ""),
                   head.get("created", ""), head.get("meta", {}) or {})


def path_for(rf, profile: str, statistic: str) -> Path:
    """Where a profile's null for `statistic` lives (under rf_data)."""
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_"
                   for ch in str(statistic))
    return Path(rf.profile_dir(profile)) / "nulls" / f"{safe}.npz"


# ---------------------------------------------------------------------------
# Checks (used by the tests and by a page that wants to show its null holds)
# ---------------------------------------------------------------------------
def ks_uniform(p) -> tuple:
    """(D, approx_p) — Kolmogorov–Smirnov distance of p-values from
    uniform(0, 1), and its asymptotic p-value. A null that holds gives a
    small D; the tests use it to check every known null on noise."""
    p = np.sort(np.clip(np.asarray(p, dtype=np.float64).ravel(), 0.0, 1.0))
    n = p.size
    if n == 0:
        return 0.0, 1.0
    i = np.arange(1, n + 1)
    d = float(max(np.max(i / n - p), np.max(p - (i - 1) / n)))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    j = np.arange(1, 101)
    q = float(2.0 * np.sum((-1.0) ** (j - 1) * np.exp(-2.0 * j * j * lam * lam)))
    return d, float(min(1.0, max(0.0, q)))


def tail_check(sig, levels=(1.0, 2.0)) -> dict:
    """The fraction of cells above each significance level, against what
    the level promises (10^−level)."""
    s = np.asarray(sig, dtype=np.float64).ravel()
    return {float(lv): (float(np.mean(s >= lv)), 10.0 ** -lv) for lv in levels}
