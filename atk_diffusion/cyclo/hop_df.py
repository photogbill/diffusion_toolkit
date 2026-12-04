# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""DF Hopper — direction finding on a frequency hopper with a coherent array
(the KrakenSDR's five channels).

Bill, 2026-12-04: *"we should have a DF hopper option. If the hop order is
predictable, df becomes way more accurate. But if its not, the DF Hopper
should df every burst between two frequencies. It should auto-detect the
burst bandwidth."*

ONE PASS over the element streams through Bill's polyphase filterbank (the
same atkdsp_pfb the DF-everything grid uses, all elements on one block
clock), keeping for every short window × channel between the two
frequencies only two things: the mean power and the nel × nel covariance.
That is small enough to hold for minutes, and every bearing below is a sum
of those cells.

UNPREDICTABLE ORDER — every burst. A cell is BUSY when its power over that
channel's own floor clears the known null (Gamma with the window's
independent snapshots × elements, family-corrected over the channels — the
M0 rule). Busy cells that touch in time or frequency are one BURST. Its
BANDWIDTH is measured, never assumed: the floor-subtracted energy summed
over the burst, per channel, and the width holding 90 % of it, interpolated
inside the channels (resolution a fraction of the spacing). Its covariance
is the sum over its cells; its bearing comes from atkdf's `doa.estimate`
(Bartlett by default — robust, no source count), with atkdf's sigma. Bursts
are then grouped into EMITTERS by bearing (within 3 σ, at least 8°) and
bandwidth.

PREDICTABLE ORDER — every hop counts. With a learned pattern
(`hop_predict`) the hop's cells are known in advance — including hops too
weak to clear the busy test on their own — so their covariances are summed
over EVERY hop. When the hopset is narrow beside the carrier (under 1 % —
the array cannot tell its frequencies apart) the covariance is summed
outright: N hops' snapshots in one bearing, σ falling as 1/√N. Wider, each
hop's Bartlett spectrum is taken at its own frequency and the spectra are
summed. Each hop's own bearing is kept too: their spread is the honest
check on the integrated σ.

BEARINGS are relative to the array's forward axis (atkdf's convention).
Without atkdf importable, a built-in Bartlett for an ideal uniform circle
runs and says so.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from atk_diffusion.cyclo import pfb as _pfb
from atk_diffusion.detect import significance as _sig

log = logging.getLogger(__name__)

SPACING_HZ = 6_250.0
OVERSAMPLE = 2
WINDOW_S = 0.005
NARROW_FRACTION = 0.01
GRID_STEP = 0.5

_df: dict = {"tried": False, "doa": None, "manifold": None, "why": ""}


# ---------------------------------------------------------------------------
# atkdf (the bearing math is atkdf's), else an ideal circle
# ---------------------------------------------------------------------------
def atkdf_modules() -> tuple:
    if _df["tried"]:
        return _df["doa"], _df["manifold"], _df["why"]
    _df["tried"] = True
    homes = []
    env = os.environ.get("ATKDF_HOME")
    if env:
        homes.append(Path(env))
    try:
        from atk_diffusion.paths import toolkit_root
        base = toolkit_root().parent
        homes += [base / "ATK" / "vendor" / "atkdf", base / "atkdf"]
    except Exception:                                   # noqa: BLE001
        log.debug("toolkit_root unavailable", exc_info=True)
    if "atkdf" not in sys.modules:
        for h in homes:
            if (h / "atkdf" / "__init__.py").exists():
                if str(h) not in sys.path:
                    sys.path.insert(0, str(h))
                break
    try:
        from atkdf import doa, manifold
        _df["doa"], _df["manifold"] = doa, manifold
    except Exception as exc:                            # noqa: BLE001
        _df["why"] = f"atkdf is not importable here ({exc}) — a built-in ideal-circle Bartlett runs"
        log.info("DF Hopper: %s", _df["why"])
    return _df["doa"], _df["manifold"], _df["why"]


class _Circle:
    """An ideal uniform circle: element n at angle 2πn/N, bearings clockwise
    from the forward axis — the fallback when atkdf is not there."""

    def __init__(self, n: int, radius_m: float):
        self.n, self.r = int(n), float(radius_m)

    def response(self, theta_deg, f_hz: float) -> np.ndarray:
        th = np.radians(np.atleast_1d(np.asarray(theta_deg, float)))
        phi = 2 * np.pi * np.arange(self.n) / self.n
        k = 2 * np.pi * f_hz / 299_792_458.0
        return np.exp(1j * k * self.r * np.cos(th[None, :] - phi[:, None]))


class _Line:
    """An ideal uniform line (the fallback for a ULA): element n at n·d along
    the array's left–right axis, bearings from its forward axis."""

    def __init__(self, n: int, spacing_m: float):
        self.n, self.d = int(n), float(spacing_m)

    def response(self, theta_deg, f_hz: float) -> np.ndarray:
        th = np.radians(np.atleast_1d(np.asarray(theta_deg, float)))
        k = 2 * np.pi * f_hz / 299_792_458.0
        x = (np.arange(self.n) - (self.n - 1) / 2) * self.d
        return np.exp(1j * k * x[:, None] * np.sin(th)[None, :])


def element_order(geometry: dict) -> list:
    """channel_of_element: element e is fed by receiver channel cmap[e] (ATK's
    DF settings, numbering already folded in). Identity when not given."""
    n = int(geometry.get("n", 5))
    cmap = geometry.get("channel_of_element") or list(range(n))
    return [int(c) for c in cmap][:n]


def make_array(geometry: dict) -> tuple:
    """(manifold, geometry, engine words). geometry: {"kind": "uca"|"ula",
    "n": 5, "radius_m": 0.18, "spacing_m": 0.30, "channel_of_element": […]}
    — ATK's settings["df"] (hops_host.array_spec)."""
    doa, man, why = atkdf_modules()
    n = int(geometry.get("n", 5))
    kind = str(geometry.get("kind", "uca")).lower()
    r = float(geometry.get("radius_m", 0.18))
    d = float(geometry.get("spacing_m", 0.30))
    cmap = tuple(element_order(geometry))
    if man is not None:
        try:
            g = (man.ula(n, d, channel_of_element=cmap) if kind == "ula"
                 else man.uca(n, r, channel_of_element=cmap))
            what = f"line, d = {d:g} m" if kind == "ula" else f"circle, r = {r:g} m"
            return man.IdealManifold(g), g, f"atkdf (ideal {n}-element {what})"
        except Exception:                               # noqa: BLE001
            log.warning("atkdf manifold failed — the built-in array runs", exc_info=True)
    if kind == "ula":
        return _Line(n, d), None, f"built-in ideal line ({n} elements, d = {d:g} m) — {why}"
    return _Circle(n, r), None, f"built-in ideal circle ({n} elements, r = {r:g} m) — {why}"


def bearing(R: np.ndarray, snapshots: int, f_hz: float, bw_hz: float, manifold, geometry,
            method: str = "bartlett") -> dict:
    """{theta_deg, sigma_deg, spectrum, grid_deg, engine} from a covariance."""
    doa, _man, _why = atkdf_modules()
    if doa is not None and geometry is not None:
        try:
            cov = doa.Covariance(R=np.asarray(R, np.complex128), snapshots=int(max(1, snapshots)),
                                 f_hz=float(f_hz), bw_hz=float(bw_hz))
            res = doa.estimate(cov, manifold, float(f_hz), method=method, geometry=geometry)
            return {"theta_deg": float(res.theta_deg) % 360.0, "sigma_deg": float(res.sigma_deg),
                    "spectrum": None if res.spectrum is None else np.asarray(res.spectrum, float),
                    "grid_deg": None if res.grid_deg is None else np.asarray(res.grid_deg, float),
                    "engine": f"atkdf {method}"}
        except Exception:                               # noqa: BLE001
            log.warning("atkdf estimate failed — the built-in Bartlett runs", exc_info=True)
    grid = np.arange(0.0, 360.0, GRID_STEP)
    A = manifold.response(grid, f_hz)
    A = A / np.linalg.norm(A, axis=0, keepdims=True)
    spec = np.real(np.einsum("ik,ij,jk->k", A.conj(), R, A))
    i = int(np.argmax(spec))
    # a crude σ: the half-power beamwidth over √(snapshots · SNR)
    lam = spec / max(float(np.max(spec)), 1e-30)
    half = int(np.sum(lam >= 0.5)) * GRID_STEP
    ev = np.linalg.eigvalsh(R)
    snr = max((ev[-1] - np.mean(ev[:-1])) / max(np.mean(ev[:-1]), 1e-30), 1e-6)
    sig = half / 2.0 / math.sqrt(max(1.0, snapshots * snr))
    return {"theta_deg": float(grid[i]), "sigma_deg": float(max(sig, 0.1)), "spectrum": spec,
            "grid_deg": grid, "engine": "built-in Bartlett"}


# ---------------------------------------------------------------------------
# One pass: power and covariance per window × channel
# ---------------------------------------------------------------------------
@dataclass
class CellMap:
    fs: float
    center_hz: float
    spacing: float
    fs_c: float
    window_s: float
    chans: np.ndarray                 # the PFB bins kept
    offsets: np.ndarray               # their offsets from the centre (Hz)
    power: np.ndarray                 # [W, C] mean |y|² over elements and the window
    R: np.ndarray | None              # [W, C, nel, nel] summed y·yᴴ (dense: the CPU path)
    hops_per_window: int
    nel: int
    R_cells: dict | None = None       # {(w, c): [nel, nel]} — the card path keeps only gated cells
    engine: str = "cpu"
    words: str = ""

    def cov_sum(self, w0: int, w1: int, cols) -> np.ndarray:
        """Σ y·yᴴ over windows w0..w1 (inclusive) and cell columns `cols`. On
        the card path, cells under the gate hold no covariance and add
        nothing (they were noise, well under the busy threshold)."""
        cols = np.atleast_1d(np.asarray(cols, int))
        if self.R is not None:
            return self.R[w0:w1 + 1][:, cols].sum(axis=(0, 1))
        acc = np.zeros((self.nel, self.nel), np.complex64)
        for w in range(int(w0), int(w1) + 1):
            for c in cols:
                v = self.R_cells.get((w, int(c)))
                if v is not None:
                    acc += v
        return acc

    @property
    def freqs(self) -> np.ndarray:
        return self.center_hz + self.offsets

    @property
    def t(self) -> np.ndarray:
        return (np.arange(self.power.shape[0]) + 0.5) * self.window_s


#: the card path keeps a cell's covariance only when its power is past this
#: fraction of the way (in excess over the floor) to the busy threshold
GATE_FRACTION = 0.5


def _ratio_for(pfa: float, cells: int, n_eff: float) -> float:
    """The power/floor ratio at which `busy` calls a cell (bisection on the
    same significance the busy test uses)."""
    thr = _sig.family_threshold(pfa, cells)
    lo, hi = 1.0, 2.0
    while float(np.asarray(_sig.from_known_floor(np.array([hi]), n_eff))[0]) < thr and hi < 1e6:
        hi *= 2.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if float(np.asarray(_sig.from_known_floor(np.array([mid]), n_eff))[0]) < thr:
            lo = mid
        else:
            hi = mid
    return hi


def _cell_map_card(X, fs, nel, plan, chans, w, gate_pfa, engine):
    """The cell map on the card: one PFB call per window (exactly w hops),
    the power line from channel_power, the covariance for only the cells past
    the gate (cov_get_bins). (power [W, C], {(w, c): R}, words) or None."""
    try:
        from atk_diffusion.cyclo import gpu as _gpu
        _gpu._load()
        import atk_gpu                                       # noqa: PLC0415
        ok, why = atk_gpu.available()
        if not ok or not hasattr(atk_gpu.load(), "atkgpu_pfb_cov_get_bins"):
            log.info("DF cell map stays on the CPU: %s", why or "atk_gpu built before ABI 5")
            return None
        tier = _gpu.read_tier()["tier"]
        if tier == "cpu" and engine != "gpu":
            log.info("DF cell map stays on the CPU: the RF tier is cpu (the Cognitive Core has the card)")
            return None
        budget = _gpu.tier_budget_mb(tier if tier != "cpu" else "floor")
        hop = plan["hop"]
        per = w * hop
        pf = atk_gpu.Pfb(fs, plan["nchan"], OVERSAMPLE, _pfb.TAPS_PER_POLY, _pfb.ATTEN_DB, nel, max_n=per,
                         ctx=_gpu._ctx(budget))
    except Exception:                                       # noqa: BLE001
        log.warning("the DF cell map would not open on the card — the CPU runs", exc_info=True)
        return None
    try:
        n_eff = max(1.0, w / OVERSAMPLE * nel)
        r_gate = 1.0 + GATE_FRACTION * (_ratio_for(gate_pfa, chans.size, n_eff) - 1.0)
        powers, cells, hist = [], {}, []
        floor = None
        n = X.shape[1]
        kept = 0
        for wi, s0 in enumerate(range(0, n - per + 1, per)):
            pf.process_raw_n([np.ascontiguousarray(X[e, s0:s0 + per]) for e in range(nel)], "cf32", nel,
                             download=False)
            _p, mp = pf.channel_power(nel, mean_only=True)
            row = mp[chans].astype(np.float64)
            powers.append(row)
            hist.append(row)
            if len(hist) > 32:
                hist.pop(0)
            if len(hist) >= 8 and (floor is None or wi % 8 == 0):
                floor = np.maximum(np.median(np.asarray(hist), axis=0), 1e-30)
            fl = floor if floor is not None else max(float(np.median(row)), 1e-30)
            gated = np.flatnonzero(row > r_gate * fl)
            if gated.size:
                pf.cov_reset()
                pf.cov_accumulate()
                Rg = pf.cov_get_bins(nel, chans[gated])
                for j, c in enumerate(gated):
                    cells[(wi, int(c))] = Rg[j]
                kept += gated.size
        if not powers:
            return None
        W = len(powers)
        words = (f"the cell map on the card (atk_gpu): {W} windows × {chans.size} cells; the covariance of "
                 f"{kept} cells past the gate ({100.0 * kept / max(1, W * chans.size):.2f} %) came back")
        log.info(words)
        return np.asarray(powers), cells, words
    except Exception:                                       # noqa: BLE001
        log.warning("the DF cell map failed on the card — the CPU runs", exc_info=True)
        return None
    finally:
        pf.close()


def cell_map(X: np.ndarray, fs: float, center_hz: float, f_lo: float = 0.0, f_hi: float = 0.0,
             spacing: float = SPACING_HZ, window_s: float = WINDOW_S, block_s: float = 0.25,
             engine: str = "auto", gate_pfa: float = 1e-3) -> CellMap:
    """X (nel, n) element streams → the cell map between f_lo and f_hi
    (absolute Hz; both 0 = the usable span).

    engine "auto" runs it ON THE CARD when the input rate (all elements) is
    at least TargetChannel's CARD_MIN_RATE — a wideband array (an X410's 4
    channels at 491.52 MS/s is ~78 600 cells of 6.25 kHz, 10 MB of
    covariance every 5 ms) swamps the CPU's dense map — keeping only the
    covariance of cells past the gate; "gpu" forces it, "atkdsp"/"numpy"
    keep the dense CPU map."""
    X = np.atleast_2d(np.asarray(X, np.complex64))
    nel, n = X.shape
    plan = _pfb.plan_grid(fs, spacing, OVERSAMPLE)
    nchan = plan["nchan"]
    pf = None
    if engine in ("auto", "atkdsp"):
        mod, _ref, _why = _pfb.atkdsp_modules()
        if mod is not None:
            try:
                pf = mod.Pfb(fs, nchan, OVERSAMPLE, _pfb.TAPS_PER_POLY, _pfb.ATTEN_DB, nel)
            except Exception:                           # noqa: BLE001
                log.warning("atkdsp Pfb would not open — the numpy twin runs", exc_info=True)
    if pf is None:
        pf = _pfb.NumpyPfb(fs, nchan, OVERSAMPLE, _pfb.TAPS_PER_POLY, _pfb.ATTEN_DB, nel)
    k = np.arange(nchan)
    off = np.where(k < nchan / 2, k, k - nchan) * plan["spacing"]
    lim = 0.45 * fs
    keep = np.abs(off) + 0.5 * plan["spacing"] <= lim
    if f_lo or f_hi:
        lo, hi = (f_lo or center_hz - lim) - center_hz, (f_hi or center_hz + lim) - center_hz
        keep &= (off + 0.5 * plan["spacing"] >= lo) & (off - 0.5 * plan["spacing"] <= hi)
    chans = np.flatnonzero(keep)
    chans = chans[np.argsort(off[chans])]
    if chans.size == 0:
        raise ValueError("no channel lies between those two frequencies inside the span")
    w = max(4, int(round(window_s * plan["fs_out"])))
    if engine == "gpu" or (engine == "auto" and fs * nel >= _pfb.CARD_MIN_RATE):
        got = _cell_map_card(X, fs, nel, plan, chans, w, gate_pfa, engine)
        if got is not None:
            pw, cells, words = got
            return CellMap(fs, center_hz, plan["spacing"], plan["fs_out"], w / plan["fs_out"], chans, off[chans],
                           pw, None, w, nel, R_cells=cells, engine="gpu", words=words)
    powers, covs = [], []
    carry = np.zeros((nel, chans.size, 0), np.complex64)
    blk = max(plan["hop"], int(block_s * fs))
    for s in range(0, n, blk):
        Yb = np.asarray(pf.process_n([X[e, s:s + blk] for e in range(nel)], nel), np.complex64)
        if Yb.shape[2] == 0:
            continue
        Yb = np.concatenate([carry, Yb[:, chans, :]], axis=2)
        W = Yb.shape[2] // w
        if W:
            Z = Yb[:, :, : W * w].reshape(nel, chans.size, W, w)
            powers.append(np.mean(np.abs(Z) ** 2, axis=(0, 3)).T)             # [W, C]
            covs.append(np.einsum("ecwt,fcwt->wcef", Z, Z.conj()))            # [W, C, nel, nel]
        carry = Yb[:, :, W * w:]
    if not powers:
        raise ValueError("the record is shorter than one DF window")
    return CellMap(fs, center_hz, plan["spacing"], plan["fs_out"], w / plan["fs_out"], chans, off[chans],
                   np.concatenate(powers), np.concatenate(covs), w, nel)


def busy(cm: CellMap, pfa: float = 1e-3) -> tuple:
    """(busy [W, C] bool, significance [W, C], floor [C])."""
    floor = np.maximum(np.median(cm.power, axis=0), 1e-30)
    n_eff = max(1.0, cm.hops_per_window / OVERSAMPLE * cm.nel)
    sig = _sig.from_known_floor(cm.power / floor[None, :], n_eff)
    thr = _sig.family_threshold(pfa, cm.power.shape[1])
    return sig >= thr, sig, floor


def _components(mask: np.ndarray) -> list:
    """Busy cells that touch (time or frequency, 8-neighbour) → [(rows, cols)]."""
    W, C = mask.shape
    seen = np.zeros_like(mask, bool)
    out = []
    for w0, c0 in zip(*np.nonzero(mask)):
        if seen[w0, c0]:
            continue
        stack, cells = [(w0, c0)], []
        seen[w0, c0] = True
        while stack:
            a, b = stack.pop()
            cells.append((a, b))
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    x, y = a + da, b + db
                    if 0 <= x < W and 0 <= y < C and mask[x, y] and not seen[x, y]:
                        seen[x, y] = True
                        stack.append((x, y))
        rr, cc = zip(*cells)
        out.append((np.array(rr), np.array(cc)))
    return out


def occupied_bw(energy: np.ndarray, spacing: float, frac: float = 0.9) -> tuple:
    """(width Hz, centre index) holding `frac` of the floor-subtracted energy
    across channels, interpolated inside the channels."""
    # NOT clipped at zero: near the floor, clipping the channels where noise
    # came out below its median biases the width up (measured 7.4 kHz for a
    # 5.7 kHz burst at −4 dB); the running sum is made monotone instead
    e = np.asarray(energy, float)
    tot = float(e.sum())
    if tot <= 0:
        return spacing, float(np.argmax(energy))
    cs = np.maximum.accumulate(np.concatenate([[0.0], np.cumsum(e)]) / tot)
    cs = np.minimum(cs, 1.0)
    pos = np.arange(cs.size, dtype=float)
    lo = float(np.interp((1 - frac) / 2, cs, pos))
    hi = float(np.interp(1 - (1 - frac) / 2, cs, pos))
    ep = np.clip(e, 0.0, None)
    centre = float(np.sum(ep * (np.arange(e.size) + 0.5)) / max(float(ep.sum()), 1e-30))
    return max(hi - lo, 0.25) * spacing, centre


@dataclass
class Burst:
    t0: float
    t1: float
    f_hz: float
    bw_hz: float
    theta_deg: float
    sigma_deg: float
    significance: float
    snapshots: int
    emitter: int = -1
    engine: str = ""
    w0: int = 0
    w1: int = 0
    c_centre: float = 0.0             # centre, in kept-channel index units


def _split_hops(rr: np.ndarray, cc: np.ndarray, power: np.ndarray, jump: float = 1.5) -> list:
    """One joined region → hops: where the power-weighted centre channel jumps
    by more than `jump` channels from one window to the next, a new hop began
    (consecutive hops in neighbouring channels touch and would read as one
    wide burst — measured)."""
    ws = np.unique(rr)
    cent = {}
    for w in ws:
        m = rr == w
        pw = power[w, cc[m]]
        cent[int(w)] = float(np.sum(pw * cc[m]) / max(float(np.sum(pw)), 1e-30))
    runs, cur = [], [int(ws[0])]
    for w in ws[1:]:
        w = int(w)
        if w - cur[-1] > 1 or abs(cent[w] - cent[cur[-1]]) > jump:
            runs.append(cur)
            cur = [w]
        else:
            cur.append(w)
    runs.append(cur)
    out = []
    for run in runs:
        m = np.isin(rr, run)
        sub_r, sub_c = rr[m], cc[m]
        c0 = np.median(sub_c)                    # cells of that hop: near its own centre
        keep = np.abs(sub_c - c0) <= max(2.0, 0.5 * np.ptp(sub_c) + 1)
        out.append((sub_r[keep], sub_c[keep]))
    return out


def df_bursts(cm: CellMap, manifold, geometry, pfa: float = 1e-3, min_cells: int = 2,
              method: str = "bartlett") -> list:
    """Every burst between the two frequencies, its bandwidth measured, its bearing."""
    mask, sig, floor = busy(cm, pfa)
    out = []
    pieces = []
    for rr, cc in _components(mask):
        pieces += _split_hops(rr, cc, cm.power)
    for rr, cc in pieces:
        if rr.size < min_cells:
            continue
        w0, w1 = int(rr.min()), int(rr.max())
        c0, c1 = max(0, int(cc.min()) - 1), min(cm.power.shape[1] - 1, int(cc.max()) + 1)
        e = (cm.power[w0:w1 + 1, c0:c1 + 1] - floor[None, c0:c1 + 1]).sum(axis=0)
        bw, ci = occupied_bw(e, cm.spacing)
        f = float(cm.freqs[c0] - 0.5 * cm.spacing + ci * cm.spacing)
        cols = np.unique(cc)
        R = cm.cov_sum(w0, w1, cols)
        hops = (w1 - w0 + 1) * cols.size * cm.hops_per_window
        snaps = max(1, hops // OVERSAMPLE)
        b = bearing(R / max(hops, 1), snaps, f, bw, manifold, geometry, method)
        out.append(Burst(t0=w0 * cm.window_s, t1=(w1 + 1) * cm.window_s, f_hz=f, bw_hz=bw,
                         theta_deg=b["theta_deg"], sigma_deg=b["sigma_deg"],
                         significance=float(sig[rr, cc].max()), snapshots=snaps, engine=b["engine"],
                         w0=w0, w1=w1, c_centre=c0 + ci - 0.5))
    return sorted(out, key=lambda b: b.t0)


def emitter_bandwidth(cm: CellMap, bursts: list, half: int = 8) -> float:
    """An emitter's burst bandwidth from ALL its bursts: each burst's
    floor-subtracted spectrum (channels round its centre) lined up on its
    centre channel and summed, then the width holding 90 % — a single burst
    near the floor cannot measure its own width (measured: 7.4 kHz for a
    5.7 kHz burst at −4 dB in-band), the sum of a hundred can."""
    floor = np.maximum(np.median(cm.power, axis=0), 1e-30)
    C = cm.power.shape[1]
    acc = np.zeros(2 * half + 1)
    for b in bursts:
        c = int(round(b.c_centre))
        lo, hi = c - half, c + half + 1
        if lo < 0 or hi > C:
            continue
        acc += (cm.power[b.w0:b.w1 + 1, lo:hi] - floor[None, lo:hi]).sum(axis=0)
    if not np.any(acc > 0):
        return float(np.median([b.bw_hz for b in bursts])) if bursts else cm.spacing
    bw, _c = occupied_bw(acc, cm.spacing)
    return bw


def group_emitters(bursts: list, min_sep_deg: float = 8.0) -> list:
    """Bursts → emitters by bearing (within 3 σ, at least min_sep_deg) and a
    bandwidth within a factor 2 (bandwidths measured near the floor wander).
    Sets each burst's emitter; returns
    [{emitter, theta_deg, spread_deg, bursts, bw_hz}] strongest first."""
    groups: list = []
    for b in sorted(bursts, key=lambda b: -b.significance):
        tol = max(min_sep_deg, 3 * b.sigma_deg)
        hit = None
        for g in groups:
            d = abs((b.theta_deg - g["theta"] + 180) % 360 - 180)
            if d <= tol and 1 / 2.0 <= b.bw_hz / g["bw"] <= 2.0:
                hit = g
                break
        if hit is None:
            hit = {"theta": b.theta_deg, "bw": b.bw_hz, "members": []}
            groups.append(hit)
        hit["members"].append(b)
        ang = np.radians([m.theta_deg for m in hit["members"]])
        hit["theta"] = float(np.degrees(math.atan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))) % 360)
        hit["bw"] = float(np.median([m.bw_hz for m in hit["members"]]))
    out = []
    for e, g in enumerate(sorted(groups, key=lambda g: -len(g["members"]))):
        for m in g["members"]:
            m.emitter = e
        d = np.array([(m.theta_deg - g["theta"] + 180) % 360 - 180 for m in g["members"]])
        out.append({"emitter": e, "theta_deg": g["theta"], "bursts": len(g["members"]),
                    "spread_deg": float(np.sqrt(np.mean(d ** 2))) if d.size else 0.0,
                    "mean_sigma_deg": float(np.sqrt(np.mean(d ** 2)) / math.sqrt(max(1, d.size))),
                    "bw_hz": g["bw"]})
    return out


def df_pattern(cm: CellMap, pat, manifold, geometry, bw_hz: float, method: str = "bartlett") -> dict:
    """Every predicted hop's cells (even hops too weak to detect alone),
    integrated. Returns the integrated bearing, each hop's bearing, and how
    it was integrated."""
    hops = []
    Rsum = np.zeros((cm.nel, cm.nel), complex)
    snaps = 0
    k = pat.slot_of(0.0)
    while pat.slot_window(k)[0] < 0:
        k += 1
    T = cm.power.shape[0] * cm.window_s
    freqs = []
    while pat.slot_window(k)[1] <= T:
        f = pat.predict(k)
        k += 1
        if f is None:
            continue
        t0, t1 = pat.slot_window(k - 1)
        w0, w1 = int(math.ceil(t0 / cm.window_s)), int(math.floor(t1 / cm.window_s)) - 1
        cols = np.flatnonzero(np.abs(cm.freqs - f) <= 0.5 * max(bw_hz, cm.spacing))
        if w1 < w0 or cols.size == 0:
            continue
        R = cm.cov_sum(w0, w1, cols)
        n = (w1 - w0 + 1) * cols.size * cm.hops_per_window
        hops.append((f, R / max(n, 1), max(1, n // OVERSAMPLE), t0))
        Rsum += R
        snaps += max(1, n // OVERSAMPLE)
        freqs.append(f)
    if not hops:
        return {"words": "no predicted hop lay inside the record", "hops": 0}
    span = (max(freqs) - min(freqs)) if len(freqs) > 1 else 0.0
    fc = float(np.mean(freqs))
    per = [bearing(R, s, f, bw_hz, manifold, geometry, method) for f, R, s, _t in hops]
    if span / max(fc, 1.0) <= NARROW_FRACTION:
        tot_n = sum(s for _f, _R, s, _t in hops) * OVERSAMPLE
        integ = bearing(Rsum / max(tot_n, 1), snaps, fc, bw_hz, manifold, geometry, method)
        how = (f"covariance summed over all {len(hops)} hops (the hopset spans "
               f"{span / 1e3:,.0f} kHz, {100 * span / fc:.3f} % of the carrier — one steering for all)")
    else:
        acc = None
        for (f, R, s, _t), b in zip(hops, per):
            spec = b.get("spectrum")
            if spec is None:
                continue
            spec = spec / max(float(np.max(spec)), 1e-30)
            acc = spec if acc is None else acc + spec
            grid = b["grid_deg"]
        i = int(np.argmax(acc))
        integ = {"theta_deg": float(grid[i]), "sigma_deg": float(np.std([b["theta_deg"] for b in per])
                                                                 / math.sqrt(len(per))),
                 "engine": per[0]["engine"]}
        how = (f"each hop's spectrum at its own frequency, summed over {len(hops)} hops (the hopset "
               f"spans {100 * span / fc:.2f} % of the carrier)")
    th = np.array([b["theta_deg"] for b in per])
    d = (th - integ["theta_deg"] + 180) % 360 - 180
    spread = float(np.sqrt(np.mean(d ** 2)))
    stat = spread / math.sqrt(len(hops))
    return {"theta_deg": integ["theta_deg"], "sigma_deg": float(integ["sigma_deg"]),
            "statistical_sigma_deg": stat,
            "hops": len(hops), "how": how, "per_hop_spread_deg": spread,
            "per_hop_sigma_of_mean_deg": spread / math.sqrt(len(hops)),
            "per_hop": [{"t0": t, "f_hz": f, "theta_deg": b["theta_deg"], "sigma_deg": b["sigma_deg"]}
                        for (f, _R, _s, t), b in zip(hops, per)][:2000],
            "engine": integ.get("engine", ""),
            "words": (f"bearing {integ['theta_deg']:,.1f}° from {len(hops)} predicted hops — {how}. "
                      f"Statistically ±{stat:,.2f}° (single hops scatter ±{spread:,.1f}°, the mean of "
                      f"{len(hops)} is √{len(hops)} tighter); atkdf's own σ ±{integ['sigma_deg']:,.1f}° "
                      "also carries its fixed allowance for an uncalibrated array model, which more "
                      "hops cannot remove — calibrating the array does")}


# ---------------------------------------------------------------------------
# A scripted array: a hopper from a known bearing on the Kraken's circle
# ---------------------------------------------------------------------------
def scripted_array(fs: float, seconds: float, center_hz: float, bearing_deg: float, snr_db: float,
                   rate_hz: float = 5_000.0, hop_rate: float = 50.0, channel_hz: float = 25_000.0,
                   hopset_n: int = 12, order: str = "random", manifold=None, seed: int = 1,
                   nel: int = 5) -> tuple:
    """(X (nel, n), truth [(t0, t1, offset_hz)]) — each hop's samples steered
    to the array at its OWN frequency, independent noise on each element."""
    from atk_diffusion.synth.native import rrc_taps
    rng = np.random.default_rng(int(seed))
    n = int(fs * seconds)
    half = hopset_n // 2
    hopset = [k * channel_hz for k in range(-half, half + 1) if k][:hopset_n]
    hopset = [f for f in hopset if abs(f) <= 0.45 * fs - 0.5 * channel_hz] or [0.0]
    sps = max(2, int(round(fs / rate_hz)))
    h = rrc_taps(0.35, sps)
    h = h / math.sqrt(float(np.sum(h ** 2)) / sps)
    dwell = int(fs / hop_rate)
    amp = math.sqrt(10 ** (snr_db / 10) * 1.35 * rate_hz / fs)
    X = ((rng.standard_normal((nel, n)) + 1j * rng.standard_normal((nel, n))) / math.sqrt(2)).astype(np.complex128)
    cyc = list(rng.permutation(len(hopset))) * 2
    truth = []
    for k, s0 in enumerate(range(0, n - dwell + 1, dwell)):
        if order == "cycle":
            fc = hopset[cyc[k % len(cyc)]]
        elif order == "step":
            fc = hopset[(3 + 5 * k) % len(hopset)]
        else:
            fc = float(rng.choice(hopset))
        nsym = dwell // sps + 2 * len(h) // sps + 4
        up = np.zeros(nsym * sps, complex)
        up[::sps] = rng.choice([-1.0, 1.0], nsym)
        seg = amp * np.convolve(up, h)[len(h):len(h) + dwell] * np.exp(2j * np.pi * fc * (s0 + np.arange(dwell)) / fs)
        a = manifold.response([bearing_deg], center_hz + fc)[:, 0]
        X[:, s0:s0 + dwell] += a[:, None] * seg[None, :]
        truth.append((s0 / fs, (s0 + dwell) / fs, fc))
    return X.astype(np.complex64), truth
