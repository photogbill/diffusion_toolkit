# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Every detector as a waterfall — the stack (ATK multi-waterfall plan, M3).

From one span, a tensor C × time × frequency: every channel on the
spectrogram tile's own frequency grid (its FFT size) and time span, every
channel in the ONE unit of M0 (significance, −log₁₀ p), so a network fed the
stack cannot be fooled by one channel's scaling and a person reads the same
number in every channel ("3 = one in a thousand").

    st = stack_tile(x, fs, StackGeometry(rows=32, nfft=1024), groups=…)
    st.image        float32 [C, rows, nfft]   (significance, clipped at 30)
    st.channels     ["energy", "cfar", "kurtosis", "alpha_voice_8300", …]
    st.meta         geometry, groups, each channel's null, what is missing
    st.upsampled(512)   rows repeated onto a tile of 512 rows (pixel-aligned)

| channel       | statistic (per row, per bin)                  | null (M0)          |
|---------------|-----------------------------------------------|--------------------|
| energy        | mean of M sub-frame powers / the bin's floor  | Gamma(M, 1/M)      |
| cfar          | the same cell / its 2×16 training cells       | Gamma, Satterthwaite-adjusted for the training mean |
| kurtosis      | spectral kurtosis over the M sub-frames       | simulated per M (two-sided) |
| alpha_<group> | the α-SLICE: |mean U·V*|² / (mean|U|²·mean|V|²/M) at each of the group's symbol rates (U, V = the row shifted by ∓α/2) — the cyclic feature put ON the frequency axis | Exp(1), Šidák over the group's rates |

The α-slices are the point: they turn the cyclic domain into something that
lines up pixel for pixel with the waterfall. The class table's symbol rates
are grouped by the band they need (`cyclo.proposer._rate_groups`), so the
channel count stays small; the groups go into the metadata.

NOT HERE (said in `meta["missing"]`): the cyclic-prefix channel (OFDM's
prefix is a wideband time-domain correlation; putting it on the frequency
axis needs a per-channel cut — `cyclo.probes.cp_probe` remains the OFDM
detector); `denoised` (needs a trained denoiser — added by whoever has one);
`xcorr` (M6, from a second receiver, `detect.xcorr.coherence_rows`).

The floor of each bin is the median over the rows, opened across frequency
(a continuous signal lifts the median at its own bins and must not lift its
own floor); its estimation noise is small for 32+ rows and is folded into
the energy null. Rows hold M = row_samples // nfft sub-frames; kurtosis needs
M ≥ 8 and is left at zero (and said) below that.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from atk_diffusion.detect import significance as _sig

log = logging.getLogger(__name__)

SIG_CLIP = 30.0
BASE_CHANNELS = ("energy", "cfar", "kurtosis")


@dataclass
class StackGeometry:
    rows: int = 32                 # stack rows per tile (each M sub-frames)
    nfft: int = 1024               # = the spectrogram tile's fft_size
    guard: int = 2
    train: int = 16
    clip: float = SIG_CLIP

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict | None) -> "StackGeometry":
        d = dict(d or {})
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class StackTile:
    image: np.ndarray
    channels: list
    t0: float
    t1: float
    fs: float
    meta: dict = field(default_factory=dict)

    def upsampled(self, tile_rows: int) -> np.ndarray:
        """[C, tile_rows, nfft]: each stack row repeated over the tile rows it
        covers, so the stack lines up pixel for pixel with the tile."""
        r = self.image.shape[1]
        idx = np.minimum((np.arange(int(tile_rows)) * r) // int(tile_rows), r - 1)
        return self.image[:, idx, :]

    def channel(self, name: str) -> np.ndarray:
        return self.image[self.channels.index(name)]


def rate_groups(fs: float, classes=None, family: str = "rtlsdr") -> list:
    """[{name, bw, rates, classes}] — the class table's symbol rates grouped
    by the band they need (the cyclic proposer's grouping)."""
    from atk_diffusion.cyclo import proposer as _pr
    cl = _pr._class_list(classes, family)
    out = []
    for g in _pr._rate_groups(cl, fs):
        name = f"alpha_{int(round(g['bw'] / 100.0)) * 100}"
        rates = sorted(float(r) for r in g["rates"] if r < 0.45 * fs)
        if rates:
            out.append({"name": name, "bw": float(g["bw"]), "rates": rates,
                        "classes": sorted({c for r in rates for c in g["classes"][r]})})
    return out


def _cfar_ratio(P: np.ndarray, guard: int, train: int) -> tuple:
    """Each cell over the mean of `train` cells each side beyond `guard`
    (along frequency), edges with fewer cells; returns (ratio, n_cells)."""
    R, B = P.shape
    cs = np.concatenate([np.zeros((R, 1)), np.cumsum(P, axis=1)], axis=1)
    i = np.arange(B)

    def win(lo, hi):
        lo = np.clip(lo, 0, B)
        hi = np.clip(hi, 0, B)
        return cs[:, hi] - cs[:, lo], (hi - lo)

    sl, nl = win(i - guard - train, i - guard)
    sr, nr = win(i + guard + 1, i + guard + 1 + train)
    n = np.maximum(nl + nr, 1)
    return P / np.maximum((sl + sr) / n, 1e-30), n


def _opening(v: np.ndarray, width: int) -> np.ndarray:
    """Morphological opening along frequency (min then max filter, numpy
    only): removes bumps narrower than `width` bins — a CONTINUOUS signal
    lifts the row-median at its bins, and must not lift its own floor."""
    from numpy.lib.stride_tricks import sliding_window_view
    w = int(width) | 1
    h = w // 2
    pad = np.pad(v, h, mode="edge")
    mn = sliding_window_view(pad, w).min(axis=1)
    pad = np.pad(mn, h, mode="edge")
    return sliding_window_view(pad, w).max(axis=1)


def stack_tile(x, fs: float, geom: StackGeometry | None = None, groups=None,
               t0: float = 0.0, extra: dict | None = None) -> StackTile:
    """The stack of one span `x` (complex IQ at `fs`). `groups` from
    `rate_groups` (None: the class table's, for this rate). `extra`:
    {name: [rows, nfft] significance} channels made elsewhere (xcorr)."""
    geom = geom or StackGeometry()
    x = np.asarray(x, np.complex64).ravel()
    fs = float(fs)
    R, B = int(geom.rows), int(geom.nfft)
    rs = x.size // R
    M = rs // B
    if M < 2:
        raise ValueError(f"a {x.size:,}-sample span in {R} rows of {B}-point frames gives "
                         f"{M} frame(s) a row; the stack needs at least 2 — use a longer "
                         "span or fewer rows")
    groups = rate_groups(fs) if groups is None else groups
    win = np.hanning(B).astype(np.float32)
    t_row = np.arange(M * B) / fs
    P = np.empty((R, M, B), np.float64)
    alpha_stats = {g["name"]: np.zeros((R, B)) for g in groups}
    for r in range(R):
        seg = x[r * rs: r * rs + M * B]
        fr = seg.reshape(M, B) * win
        F = np.fft.fftshift(np.fft.fft(fr, axis=1), axes=1)
        P[r] = np.abs(F) ** 2
        for g in groups:
            best = np.zeros(B)
            for a in g["rates"]:
                ph = np.exp(-1j * np.pi * a * t_row).astype(np.complex64)
                U = np.fft.fftshift(np.fft.fft((seg * ph).reshape(M, B) * win, axis=1), axes=1)
                V = np.fft.fftshift(np.fft.fft((seg * np.conj(ph)).reshape(M, B) * win, axis=1),
                                    axes=1)
                S = (U * np.conj(V)).mean(axis=0)
                var = (np.abs(U) ** 2).mean(axis=0) * (np.abs(V) ** 2).mean(axis=0) / M
                best = np.maximum(best, np.abs(S) ** 2 / np.maximum(var, 1e-30))
            alpha_stats[g["name"]][r] = best
    mean = P.mean(axis=1)                                     # [R, B]
    # the bin's floor: median over rows, rescaled from the median of a
    # Gamma(M, 1/M) to its mean (≈ 1 − 1/(3M))
    gmed = 1.0 - 1.0 / (3.0 * M)
    floor = _opening(np.median(mean, axis=0) / gmed, max(5, B // 8))[None, :]
    n_floor = R
    m_eff = 1.0 / (1.0 / M + 1.0 / (M * n_floor))             # the floor's own noise
    # the opening's min filter sits a little under a noisy floor: put the
    # median cell back where a Gamma(m_eff) median belongs (most cells are noise)
    floor = floor * (float(np.median(mean / floor)) / (1.0 - 1.0 / (3.0 * m_eff)))
    chans, imgs = [], []
    chans.append("energy")
    imgs.append(_sig.from_known_floor(mean / floor, m_eff))
    ratio, ncell = _cfar_ratio(mean, int(geom.guard), int(geom.train))
    m_cfar = 1.0 / (1.0 / M + 1.0 / (M * ncell))
    cf = np.zeros_like(ratio)
    for k in np.unique(ncell):
        sel = ncell == k
        cf[:, sel] = _sig.from_known_floor(ratio[:, sel], float(1.0 / (1.0 / M + 1.0 / (M * k))))
    chans.append("cfar")
    imgs.append(cf)
    chans.append("kurtosis")
    missing = {}
    if M >= 8:
        imgs.append(_sig.from_spectral_kurtosis(_sig.spectral_kurtosis(P.transpose(1, 0, 2)), M))
    else:
        imgs.append(np.zeros((R, B)))
        missing["kurtosis"] = f"{M} frames a row — spectral kurtosis needs at least 8"
    # Hann-windowed frames overlap in frequency: neighbouring bins correlate,
    # which leaves each bin's Exp(1) null intact (marginal) — per cell exact
    for g in groups:
        chans.append(g["name"])
        imgs.append(_sig.family(_sig.from_exponential(alpha_stats[g["name"]]),
                                len(g["rates"])))
    for name, arr in (extra or {}).items():
        chans.append(str(name))
        imgs.append(np.asarray(arr, np.float64))
    missing.setdefault("cp", "the cyclic-prefix channel is not built here (cp_probe is "
                             "the OFDM detector)")
    missing.setdefault("denoised", "needs a trained diffusion denoiser")
    if "xcorr" not in (extra or {}):
        missing["xcorr"] = "needs a second receiver (M6)"
    image = np.clip(np.stack(imgs).astype(np.float32), 0.0, float(geom.clip))
    meta = {"picture": "stack", "geometry": geom.to_json(), "channels": chans,
            "frames_per_row": int(M), "row_seconds": rs / fs,
            "groups": [{k: g[k] for k in ("name", "bw", "rates", "classes")} for g in groups],
            "nulls": {"energy": f"Gamma({m_eff:.2f}) over the bin's median floor",
                      "cfar": "Gamma, Satterthwaite-adjusted for the training mean",
                      "kurtosis": f"simulated SK null for M = {M}",
                      **{g["name"]: "Exp(1) per bin, Šidák over the group's rates"
                         for g in groups}},
            "unit": "significance (−log10 p), clipped at %g" % geom.clip,
            "missing": missing,
            "colour": _sig.METHOD_COLOURS["stack"]}
    return StackTile(image, chans, float(t0), float(t0) + R * rs / fs, fs, meta)
