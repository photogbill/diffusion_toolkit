# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The cyclic picture: a waterfall of the cyclic domain
(ATK Model Training plan, P5 step 1).

Bill, 2026-10-28: *"what prevents a waterfall being generated for
cyclostationary measurements? ... what stops a cyclostationary detector from
triggering and helping pull the transmission from the noise?"*

Nothing prevents it. This module makes one. A spectrogram tile has time
down the side and frequency across; the cyclic picture has time down the
side and CYCLE FREQUENCY (α) across. Each row is the cyclic domain profile
(`cyclo.scf.cyclic_profile`: the maximum over spectral frequency of the
spectral correlation |S(f, α)|) of one time slice of the span. A signal with
a clock draws a vertical line at its symbol rate for as long as it is on;
noise draws nothing. That is what lets a finder look for structure where a
waterfall shows only noise.

TWO CHANNELS, stored as `image[0]` and `image[1]`:

  0  non-conjugate (x·x*): lines at the symbol rate, chip rate, hop rate and
     OFDM symbol rate. Symmetric in α, so only α > 0 is kept, on a
     LOGARITHMIC axis from `alpha_min` to fs/2: symbol rates run from a few
     hundred Hz (pagers) to a MHz (ADS-B) and a linear axis would spend
     almost every column on rates nothing uses.
  1  conjugate (x·x): lines at twice the carrier offset of BPSK-, AM- and
     MSK-class signals (proper QPSK / QAM have none — itself a measurement).
     The carrier can sit anywhere in the span, so this axis is LINEAR over
     [−fs, fs).

Values are dB above the tile's median cyclic level, per channel, so a model
is fed something on the same footing as a spectrogram tile (dB above the
floor) and the proposer's own clip and normalisation apply unchanged.

WHAT EVERY TILE SAYS ABOUT ITSELF (`CyclicTile.meta`): the integration time
of each row, the α resolution that integration gives (Δα ≈ 1 / row time),
the spectral resolution of the channelizer (Δf), the α axes and their
scales, and the sentence about time resolution below.

TIME RESOLUTION IS COARSE BY NATURE. A cycle frequency needs many symbols
to resolve: the α resolution of a row is about one over the row's length.
Short rows give a sharp picture in time and a blurred one in α; long rows
the reverse. The default (16 rows a tile, ~60 ms a row on a one-second tile)
resolves α to ~16 Hz and time to the row. A burst shorter than a row is
diluted by the rest of the row. That is the price of the picture, not a
fault in it.

COST, measured on the build machine (numpy, one core): about 0.8 s a row for
both channels at 2.4 MS/s with the default geometry — ~13 s for a 16-row
one-second tile. Every row is independent, so the dataset builder spends it
once and caches the tile.

Numpy only. Boxes for the dataset (`boxes_for`) map each signal's KNOWN
symbol rate, and for conjugate classes twice its carrier offset, into
(row, column) — synthetic data knows both exactly.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from atk_diffusion.cyclo import scf as _scf

log = logging.getLogger(__name__)

PICTURE = "cyclic"

TIME_NOTE = ("time resolution is coarse by nature: a cycle frequency needs "
             "many symbols, so each row integrates {row_s:.3g} s and resolves "
             "α to about {da:.3g} Hz; a burst shorter than a row is diluted "
             "by the rest of the row")


class PictureRefusal(ValueError):
    """The span cannot give a cyclic picture of this geometry; the message
    says why, in words."""


@dataclass
class CyclicGeometry:
    """How a cyclic tile is made. Part of every dataset manifest and every
    proposer_cyclic card: a finder never meets a picture of another
    geometry."""
    rows: int = 16              # time slices a tile
    alpha_cols: int = 128       # columns per channel
    channel_fft: int = 32       # FAM channels (Δf = fs / channel_fft)
    hop: int = 32               # FAM hop; = channel_fft keeps the cost down
    window: str = "hamming"
    alpha_min_hz: float = 0.0   # 0 = automatic: 16 Δα, at least 100 Hz

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict | None) -> "CyclicGeometry":
        d = dict(d or {})
        keep = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**keep)


def _lo_alpha(geom: CyclicGeometry, dalpha: float) -> float:
    if geom.alpha_min_hz and geom.alpha_min_hz > 0:
        return float(geom.alpha_min_hz)
    return max(16.0 * float(dalpha), 100.0)


def axes(fs: float, row_seconds: float, geom: CyclicGeometry) -> dict:
    """The two α axes (column centres) and their edges, for a row length."""
    fs = float(fs)
    da = 1.0 / max(float(row_seconds), 1e-12)
    lo = _lo_alpha(geom, da)
    hi = fs / 2.0
    if lo >= hi:
        raise PictureRefusal(f"the lowest cycle frequency ({lo:,.0f} Hz) is not "
                             f"below fs/2 ({hi:,.0f} Hz): the rows are too short "
                             "for this sample rate")
    a = int(geom.alpha_cols)
    e_nc = np.geomspace(lo, hi, a + 1)
    e_c = np.linspace(-fs, fs, a + 1)
    return {"nc_edges": e_nc, "c_edges": e_c,
            "nc": np.sqrt(e_nc[:-1] * e_nc[1:]),
            "c": 0.5 * (e_c[:-1] + e_c[1:]),
            "dalpha_hz": da, "alpha_min_hz": lo}


@dataclass
class CyclicTile:
    image: np.ndarray            # float32 [2, rows, alpha_cols], dB above median
    alpha_nc: np.ndarray         # Hz, column centres, channel 0 (log)
    alpha_c: np.ndarray          # Hz, column centres, channel 1 (linear)
    t0: float
    t1: float
    row_seconds: float
    meta: dict = field(default_factory=dict)

    @property
    def rows(self) -> int:
        return int(self.image.shape[1])

    def side_by_side(self) -> np.ndarray:
        """[rows, 2 · alpha_cols]: non-conjugate on the left, conjugate on the
        right — the single-channel picture the FCOS finder is trained on."""
        return np.concatenate([self.image[0], self.image[1]], axis=1
                              ).astype(np.float32)


def _pool(values: np.ndarray, alphas: np.ndarray, edges: np.ndarray,
          out: np.ndarray) -> None:
    idx = np.searchsorted(edges, alphas, side="right") - 1
    ok = (idx >= 0) & (idx < out.size)
    if np.any(ok):
        np.maximum.at(out, idx[ok], values[ok])


def _to_db(img: np.ndarray) -> np.ndarray:
    pos = img[img > 0]
    floor = float(np.median(pos)) if pos.size else 1.0
    floor = floor if floor > 0 else 1.0
    out = 10.0 * np.log10(np.maximum(img, floor * 1e-3) / floor)
    out[img <= 0] = 0.0
    return out


def row_samples_needed(geom: CyclicGeometry) -> int:
    """The shortest row FAM accepts (eight blocks)."""
    return int(geom.channel_fft) + 8 * int(geom.hop)


def cyclic_tile(x, fs: float, geom: CyclicGeometry | None = None,
                t0: float = 0.0) -> CyclicTile:
    """The cyclic picture of one span `x` (complex IQ at `fs`), `geom.rows`
    rows tall. Refuses, in words, a span too short for the geometry."""
    geom = geom or CyclicGeometry()
    x = np.asarray(x)
    if not np.iscomplexobj(x):
        x = x.astype(np.complex64)
    fs = float(fs)
    rows = int(geom.rows)
    n = int(x.size)
    row_n = n // max(rows, 1)
    need = row_samples_needed(geom)
    if rows < 1 or row_n < need:
        raise PictureRefusal(
            f"a {n:,}-sample span cut into {rows} rows gives {row_n:,} samples "
            f"a row; the cyclic picture needs at least {need:,} a row "
            f"(channel_fft {geom.channel_fft} + 8 blocks of hop {geom.hop}). "
            "Use a longer span or fewer rows.")
    row_s = row_n / fs
    ax = axes(fs, row_s, geom)
    a = int(geom.alpha_cols)
    img = np.zeros((2, rows, a), np.float64)
    plan = _scf.fam_plan(row_n, fs, int(geom.channel_fft), int(geom.hop))
    n_fine_nc = int(min(1 << 16, max(a, math.ceil(fs / max(plan["dalpha_hz"], 1e-9)))))
    n_fine_c = int(min(1 << 17, max(a, math.ceil(2 * fs / max(plan["dalpha_hz"], 1e-9)))))
    for r in range(rows):
        seg = x[r * row_n:(r + 1) * row_n]
        al, pr = _scf.cyclic_profile(seg, fs, conj=False, alpha_max=fs / 2.0,
                                     channel_fft=int(geom.channel_fft),
                                     hop=int(geom.hop), win=geom.window,
                                     n_alpha=n_fine_nc)
        if al.size:
            _pool(pr, al, ax["nc_edges"], img[0, r])
        al, pr = _scf.cyclic_profile(seg, fs, conj=True, alpha_max=fs,
                                     channel_fft=int(geom.channel_fft),
                                     hop=int(geom.hop), win=geom.window,
                                     n_alpha=n_fine_c)
        if al.size:
            _pool(pr, al, ax["c_edges"], img[1, r])
    out = np.stack([_to_db(img[0]), _to_db(img[1])]).astype(np.float32)
    meta = picture_meta(fs, row_s, geom, plan["df_hz"], ax)
    return CyclicTile(out, ax["nc"], ax["c"], float(t0),
                      float(t0) + rows * row_s, row_s, meta)


def picture_meta(fs: float, row_seconds: float, geom: CyclicGeometry,
                 df_hz: float | None = None, ax: dict | None = None) -> dict:
    """What a tile (and a manifest, and a card) says about the picture."""
    ax = ax or axes(fs, row_seconds, geom)
    da = float(ax["dalpha_hz"])
    df = float(df_hz if df_hz is not None else fs / float(geom.channel_fft))
    return {"picture": PICTURE, "geometry": geom.to_json(),
            "sample_rate": float(fs),
            "rows": int(geom.rows), "row_seconds": float(row_seconds),
            "integration_s_per_row": float(row_seconds),
            "dalpha_hz": da, "df_hz": df,
            "channels": ["non-conjugate (x·x*)", "conjugate (x·x)"],
            "layout": "side by side: columns [0, A) non-conjugate, "
                      "[A, 2A) conjugate",
            "alpha_nc": {"scale": "log", "lo_hz": float(ax["nc_edges"][0]),
                         "hi_hz": float(ax["nc_edges"][-1]),
                         "cols": int(geom.alpha_cols)},
            "alpha_c": {"scale": "linear", "lo_hz": float(ax["c_edges"][0]),
                        "hi_hz": float(ax["c_edges"][-1]),
                        "cols": int(geom.alpha_cols)},
            "units": "dB above the tile's median cyclic level, per channel",
            "time_note": TIME_NOTE.format(row_s=row_seconds, da=da)}


# ---------------------------------------------------------------------------
# Columns and boxes
# ---------------------------------------------------------------------------
def col_of(alpha_hz: float, conj: bool, fs: float, row_seconds: float,
           geom: CyclicGeometry) -> float | None:
    """The (fractional) column of α in the side-by-side picture, or None
    when α is off the axis."""
    ax = axes(fs, row_seconds, geom)
    a = int(geom.alpha_cols)
    v = float(alpha_hz)
    if not conj:
        lo, hi = ax["nc_edges"][0], ax["nc_edges"][-1]
        if v <= 0 or v < lo or v >= hi:
            return None
        return a * math.log(v / lo) / math.log(hi / lo)
    lo, hi = ax["c_edges"][0], ax["c_edges"][-1]
    if v < lo or v >= hi:
        return None
    return a + a * (v - lo) / (hi - lo)


def alpha_of(col: float, fs: float, row_seconds: float,
             geom: CyclicGeometry) -> tuple[float, bool]:
    """(α Hz, conjugate?) for a side-by-side column — the inverse of col_of."""
    ax = axes(fs, row_seconds, geom)
    a = int(geom.alpha_cols)
    c = float(col)
    if c < a:
        lo, hi = ax["nc_edges"][0], ax["nc_edges"][-1]
        return float(lo * (hi / lo) ** (max(c, 0.0) / a)), False
    lo, hi = ax["c_edges"][0], ax["c_edges"][-1]
    return float(lo + (hi - lo) * (min(c, 2 * a) - a) / a), True


def features_of(symbol_rate_hz: float, carrier_offset_hz: float,
                conjugate: bool) -> list[tuple[float, bool]]:
    """The cycle frequencies a signal draws: (α, conjugate?)."""
    out = []
    rs = float(symbol_rate_hz or 0.0)
    if rs > 0:
        out.append((rs, False))
    if conjugate:
        out.append((2.0 * float(carrier_offset_hz or 0.0), True))
    return out


def boxes_for(signals, tile_t0: float, rows: int, row_seconds: float,
              fs: float, geom: CyclicGeometry, families: list | None = None,
              classes: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Ground-truth boxes in a side-by-side cyclic tile.

    `signals`: dicts with t0, t1 (stream seconds), symbol_rate_hz,
    carrier_offset_hz (relative to the capture centre), cls, family, and
    optionally conjugate (else read from the class table). Returns
    (boxes (M, 5) [row0, col0, row1, col1, family_index], class_index (M,)),
    edges one past the last row / column covered. A signal with no clock
    (analog FM, a tone) draws no box: there is nothing in this picture to
    find, and the dataset says so by leaving it out."""
    from atk_diffusion.detect import classes as _classes
    from atk_diffusion.synth import labels as _labels
    a = int(geom.alpha_cols)
    ax = axes(fs, row_seconds, geom)
    out, cls_idx = [], []
    for s in signals:
        t0, t1 = float(s["t0"]), float(s["t1"])
        r0 = math.floor((t0 - tile_t0) / row_seconds)
        r1 = math.ceil((t1 - tile_t0) / row_seconds)
        r0, r1 = max(0, r0), min(int(rows), r1)
        if r1 - r0 <= 0:
            continue
        c = _classes.get(str(s.get("cls", "")))
        conj = s.get("conjugate")
        if conj is None:
            conj = bool(c.conjugate) if c is not None else False
        fam = s.get("family") or (c.family if c else "unknown")
        try:
            fi = _labels.family_index(fam)
        except Exception:                                   # noqa: BLE001
            fi = (families or []).index(fam) if fam in (families or []) else 0
        for alpha, cj in features_of(s.get("symbol_rate_hz", 0.0),
                                     s.get("carrier_offset_hz", 0.0), conj):
            col = col_of(alpha, cj, fs, row_seconds, geom)
            if col is None:
                continue
            if not cj:
                # ±3 % of α on the log axis, at least 1.5 columns
                lo, hi = ax["nc_edges"][0], ax["nc_edges"][-1]
                hw = max(1.5, a * math.log(1.03) / math.log(hi / lo))
                c0, c1 = max(0.0, col - hw), min(float(a), col + hw)
            else:
                hw = max(1.5, a * 4.0 * ax["dalpha_hz"] / (2.0 * fs))
                c0, c1 = max(float(a), col - hw), min(2.0 * a, col + hw)
            if c1 - c0 <= 0:
                continue
            out.append([r0, c0, r1, c1, fi])
            name = str(s.get("cls", ""))
            cls_idx.append(classes.index(name) if classes and name in classes else -1)
    return (np.asarray(out, np.float32).reshape(-1, 5),
            np.asarray(cls_idx, np.int32))
