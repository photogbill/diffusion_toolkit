# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The hop page's worker (multi-waterfall plan, MH step 4: *"Show it"*).

    atkdiff hops run --spec <job>/spec.json

One record — a recording (SigMF, or raw IQ with its rate and format), a
capture of N seconds from a live receiver (IQ on stdin, in the radio's own
format), or the scripted test hopper (a seeded BPSK hopper with a stated
hopset, hop rate and in-band SNR: the acceptance, and a way to see the page
with no radio) — through `hops.hop_survey`'s three steps: learn the symbol
rate slowly across every channel, follow the hops fast with it, dehop. Then
any further hopper whose rate also clears the line (`hops.emitter_rates`),
each in its own colour.

Writes to the job folder (atomically, the page only draws):
  hops_state.json   the stage and the words while it runs
  hops_result.json  rate(s), hops [{t0, t1, centre_hz, channel, emitter,
                    significance}], hop rate, dwell, hopset, dehop
                    significance against the best single hop, accuracy
                    against the truth (scripted), the limits in words
  hops_rows.npz     energy [T, F] dB over each bin's median (the span's
                    waterfall the hops are drawn on), t, f (Hz, absolute);
                    dehop_cyc_<e> [R, cols] — each emitter's dehopped record
                    as its own calming cyclic waterfall (non-conjugate
                    significance, cumulative), dehop_alpha
  dehopped_<e>.c64  each emitter's dehopped record (complex64 at fs_dehop)

The limits, said in the result: the hopset must lie inside the span; a hop
must hold enough symbols for the short-window probe; symbol timing is not
continuous across hops, so combining across hops is incoherent.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from atk_diffusion.cyclo import pfb as _pfb

from atk_diffusion.cyclo import accumulate as _acc
from atk_diffusion.cyclo import hops as _hops
from atk_diffusion.detect import significance as _sig

log = logging.getLogger(__name__)

SOURCES = ("scripted", "file", "stdin")
_TRUTHS: dict = {}          # id(spec) → {scripted rate: truth} (the scripted source)


@dataclass
class HopSpec:
    source: str = "scripted"
    path: str = ""                       # file: .sigmf-data/.sigmf-meta, or raw IQ
    fmt: str = "cf32"                    # raw file / stdin format (cu8 ci8 ci16 cf32)
    input_fs: float = 400_000.0
    center_hz: float = 0.0
    channel_hz: float = 25_000.0         # the hopper's channel plan
    signal_bw_hz: float = 0.0            # 0: half the channel spacing
    window_s: float = 0.01
    max_seconds: float = 30.0            # file / stdin: at most this much
    segment: int = 1024
    pfa: float = 1e-3
    max_emitters: int = 3
    out_dir: str = ""
    profile: str = ""
    # scripted hopper
    seconds: float = 8.0
    snr_db: float = 3.0                  # IN-BAND, per hop
    hop_rate: float = 50.0
    rate_hz: float = 5_000.0
    hopset_n: int = 12
    seed: int = 1
    second_rate_hz: float = 0.0          # >0: a second scripted hopper at this rate
    second_hop_rate: float = 37.0
    order: str = "random"                # scripted hop order: "random", "cycle" (a 24-hop cycle), "step"
    # FOLLOW (Bill, 2026-12-04): once the pattern is learned and regular, keep
    # only the predicted channel for each hop — a recording 1/N the size (and at
    # the channel's rate, not the span's) — stitched into one signal.
    follow: bool = False
    follow_s: float = 30.0               # how long to follow after learning
    guard_s: float = 0.0                 # each predicted dwell widened by this each side (0: a tenth of a hop)
    # DF HOPPER (Bill, 2026-12-04): a coherent array (the Kraken) — every
    # burst between f_lo and f_hi DF'd with its bandwidth measured, or, when
    # the order is predictable, every hop integrated into one bearing
    df: bool = False
    nel: int = 5
    array: dict = field(default_factory=lambda: {"n": 5, "radius_m": 0.18})
    f_lo_hz: float = 0.0                 # absolute; both 0 = the usable span
    f_hi_hz: float = 0.0
    df_method: str = "bartlett"
    bearing_deg: float = 70.0            # the scripted array's true bearing
    notes: list = field(default_factory=list)

    @classmethod
    def load(cls, path) -> "HopSpec":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        keep = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**keep)

    def save(self, path) -> Path:
        p = Path(path)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return p


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def scripted_hopper(spec: HopSpec):
    """(x, truth [(t0, t1, centre_hz)]) — BPSK (RRC 0.35) at `rate_hz`, a new
    channel of a `hopset_n`-channel hopset every 1/hop_rate s, at `snr_db`
    in-band over unit complex noise."""
    from atk_diffusion.synth.native import rrc_taps
    fs = float(spec.input_fs)
    rng = np.random.default_rng(int(spec.seed))
    n = int(fs * float(spec.seconds))
    half = int(spec.hopset_n) // 2
    ks = [k for k in range(-half, half + 1) if k != 0][: int(spec.hopset_n)]
    hopset = [k * float(spec.channel_hz) for k in ks]
    lim = 0.45 * fs - 0.5 * float(spec.channel_hz)
    hopset = [f for f in hopset if abs(f) <= lim] or [0.0]
    x = np.zeros(n, complex)

    def add(rate: float, hop_rate: float, truth: list) -> None:
        sps = max(2, int(round(fs / rate)))
        h = rrc_taps(0.35, sps)
        h = h / math.sqrt(float(np.sum(h ** 2)) / sps)  # unit-power output for ±1 symbols
        dwell = int(fs / hop_rate)
        amp = math.sqrt(10 ** (float(spec.snr_db) / 10) * 1.35 * rate / fs)
        order_cycle = list(rng.permutation(len(hopset))) + list(rng.permutation(len(hopset)))
        for k, s0 in enumerate(range(0, n - dwell + 1, dwell)):
            if spec.order == "cycle":
                fc = float(hopset[order_cycle[k % len(order_cycle)]])
            elif spec.order == "step":
                fc = float(hopset[(3 + 5 * k) % len(hopset)])
            else:
                fc = float(rng.choice(hopset))
            nsym = dwell // sps + 2 * len(h) // sps + 4
            up = np.zeros(nsym * sps, complex)
            up[::sps] = rng.choice([-1.0, 1.0], nsym)
            seg = np.convolve(up, h)[len(h):len(h) + dwell]
            x[s0:s0 + dwell] += amp * seg * np.exp(2j * np.pi * fc * (s0 + np.arange(dwell)) / fs)
            truth.append((s0 / fs, (s0 + dwell) / fs, fc))

    truth: list = []
    add(float(spec.rate_hz), float(spec.hop_rate), truth)
    spec.notes = [n_ for n_ in spec.notes if not str(n_).startswith("truth2:")]
    if float(spec.second_rate_hz) > 0:
        t2: list = []
        add(float(spec.second_rate_hz), float(spec.second_hop_rate), t2)
        _TRUTHS[id(spec)] = {float(spec.rate_hz): truth, float(spec.second_rate_hz): t2}
    else:
        _TRUTHS[id(spec)] = {float(spec.rate_hz): truth}
    x += (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
    return x.astype(np.complex64), truth


def _decode(raw: bytes, fmt: str) -> np.ndarray:
    from atk_diffusion.cyclo.dwell import decode
    return decode(raw, fmt)


def load_file(spec: HopSpec):
    """(x, fs, center_hz) — a SigMF pair (its own rate and centre) or raw
    IQ in spec.fmt at spec.input_fs, at most max_seconds."""
    p = Path(spec.path)
    if not p.exists() and not p.with_suffix(".sigmf-data").exists():
        raise FileNotFoundError(f"no recording at {p}")
    if p.suffix in (".sigmf-data", ".sigmf-meta") or p.with_suffix(".sigmf-meta").exists():
        from atk_diffusion import sigmf
        meta = sigmf.read_meta(p)
        fs = float(sigmf.sample_rate_of(meta))
        n = int(min(sigmf.num_samples(p, meta), fs * float(spec.max_seconds)))
        x = np.asarray(sigmf.load(p, 0, n), np.complex64)
        if x.ndim > 1:
            x = x[0]
        return x, fs, float(sigmf.center_of(meta))
    from atk_diffusion.cyclo.dwell import FORMATS
    fs = float(spec.input_fs)
    bps = FORMATS[spec.fmt][1]
    nbytes = int(fs * float(spec.max_seconds)) * bps
    with open(p, "rb") as fh:
        raw = fh.read(nbytes)
    return _decode(raw, spec.fmt), fs, float(spec.center_hz)


def read_stdin(spec: HopSpec, should_stop=None, stdin=None, progress=None) -> np.ndarray:
    """max_seconds of IQ from stdin in spec.fmt (or until it ends / Stop)."""
    from atk_diffusion.cyclo.dwell import FORMATS
    src = stdin or sys.stdin.buffer
    fs = float(spec.input_fs)
    bps = FORMATS[spec.fmt][1]
    want = int(fs * float(spec.max_seconds)) * bps
    parts, got = [], 0
    chunk = max(bps, int(fs * 0.1) * bps)
    while got < want:
        if should_stop and should_stop():
            break
        b = src.read(min(chunk, want - got))
        if not b:
            break
        parts.append(b)
        got += len(b)
        if progress:
            progress(got / want)
    raw = b"".join(parts)
    return _decode(raw[: len(raw) - len(raw) % bps], spec.fmt)


# ---------------------------------------------------------------------------
# The pictures
# ---------------------------------------------------------------------------
#: the CPU waterfall averages at most this many frames a row (spread evenly);
#: the card's averages every frame (100 % of the signal)
CPU_FRAMES_PER_ROW = 32


def _rows_card(x, fs, nfft, step, T, win):
    """[T, nfft] mean |X|² rows from atk_gpu's display chain (every frame of
    each row, avg detector), or None."""
    try:
        from atk_diffusion.cyclo import gpu as _gpu
        _gpu._load()
        import atk_gpu                                       # noqa: PLC0415
        ok, why = atk_gpu.available()
        if not ok:
            log.info("hop waterfall stays on the CPU: %s", why)
            return None
        if _gpu.read_tier()["tier"] == "cpu":
            log.info("hop waterfall stays on the CPU: the RF tier is cpu (the Cognitive Core has the card)")
            return None
        d = atk_gpu.Display(fs, nfft, nfft, win, "avg", "cf32", max_block=max(nfft, min(step, 1 << 22)),
                            max_cols=nfft, ctx=_gpu._ctx(_gpu.tier_budget_mb("floor")))
    except Exception:                                       # noqa: BLE001
        log.warning("the hop waterfall would not open on the card — the CPU runs", exc_info=True)
        return None
    try:
        d.set_avg(1.0)
        rows = np.empty((T, nfft), np.float32)
        for i in range(T):
            d.push(np.ascontiguousarray(x[i * step:(i + 1) * step], np.complex64))
            r = d.row(cols=nfft, want=(), full=True)
            if r is None:
                return None
            rows[i] = 10.0 ** (r["full"].astype(np.float64) / 10.0)
        return rows
    except Exception:                                       # noqa: BLE001
        log.warning("the hop waterfall failed on the card — the CPU runs", exc_info=True)
        return None
    finally:
        d.close()


def energy_rows(x: np.ndarray, fs: float, center_hz: float, nfft: int = 1024,
                row_s: float = 0.01, max_rows: int = 2000, engine: str = "auto") -> dict:
    """The span's waterfall the hops are drawn on: [T, F] dB over each bin's
    median, fftshifted; t (s, each row's centre), f (Hz, absolute).

    Each row AVERAGES the frames inside it. The first build took one frame a
    row — at 2.4 MS/s that saw 4 % of a 10 ms row, at an X410's 491.52 MS/s
    0.02 %, blind to most hops. On the card (atk_gpu's display chain) every
    frame counts; on the CPU at most CPU_FRAMES_PER_ROW, spread evenly, and
    `coverage` says what share of the signal the rows saw."""
    x = np.asarray(x, np.complex64).ravel()
    empty = {"energy": np.zeros((0, nfft), np.float32), "t": np.zeros(0), "f": np.zeros(nfft),
             "coverage": 0.0, "engine": ""}
    if x.size < nfft:
        return empty
    step = max(nfft, int(round(row_s * fs)))
    T = min(max_rows, x.size // step)
    if T < 1:
        T, step = 1, x.size
    if T == max_rows:
        step = x.size // T
    step = max(nfft, (step // nfft) * nfft)                   # whole frames: rows never share one
    T = min(T, x.size // step)
    frames = step // nfft
    win = np.hanning(nfft).astype(np.float32)
    rows = None
    if engine == "gpu" or (engine == "auto" and fs >= _pfb.CARD_MIN_RATE):
        rows = _rows_card(x, fs, nfft, step, T, win)
    if rows is not None:
        eng, cov = "gpu", T * step / x.size
    else:
        use = min(frames, CPU_FRAMES_PER_ROW)
        pick = (np.arange(use) * frames) // use
        rows = np.empty((T, nfft), np.float32)
        for i in range(T):
            seg = x[i * step:(i + 1) * step].reshape(frames, nfft)[pick]
            rows[i] = np.fft.fftshift(np.mean(np.abs(np.fft.fft(seg * win, axis=1)) ** 2, axis=0))
        eng, cov = "cpu", T * use * nfft / x.size
    med = np.median(rows, axis=0, keepdims=True)
    db = 10 * np.log10(np.maximum(rows / np.maximum(med, 1e-30), 1e-6))
    t = (np.arange(T) * step + step / 2) / fs
    f = center_hz + np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs))
    log.info("hop waterfall: %d rows of %d frames on the %s — %.1f %% of the signal seen", T, frames, eng,
             100.0 * cov)
    return {"energy": db.astype(np.float32), "t": t, "f": f, "coverage": float(cov), "engine": eng}


def dehop_rows(rec: np.ndarray, fs: float, segment: int = 1024, row_s: float = 0.25):
    """The dehopped record's own calming cyclic waterfall: non-conjugate
    significance rows, cumulative, one per row_s of record."""
    if rec.size < 4 * segment:
        return np.zeros((0, 1), np.float32), np.zeros(1)
    g = _acc.AccumulatorGeometry(segment=int(segment), conj=False,
                                 span=min(64, int(segment) // 8))
    acc = _acc.CyclicAccumulator(fs, g, "cumulative")
    step = max(segment, int(row_s * fs))
    rows = []
    for i in range(0, rec.size, step):
        acc.push(rec[i:i + step])
        rows.append(acc.display_row()[0][0].astype(np.float32))
    alpha = _acc.display_axes(fs, g.segment, g)["nc"]
    return np.stack(rows), np.asarray(alpha, float)


def _split_by_line(lines_run: np.ndarray, a0: int, smooth: int = 5, min_len: int = 2) -> list:
    """One channel's run of busy windows [E, n] → [(a, b, emitter)]: each
    window labelled by the emitter whose line, summed over `smooth` windows
    round it, is strongest; runs of a label shorter than `min_len` join
    their neighbour. One hopper's hop ending where another's begins in the
    same channel becomes two hops."""
    E, n = lines_run.shape
    if n <= min_len:
        return [(a0, a0 + n - 1, int(np.argmax(lines_run.sum(axis=1))))]
    k = np.ones(min(smooth, n))
    sm = np.stack([np.convolve(lines_run[e], k, mode="same") for e in range(E)])
    lab = np.argmax(sm, axis=0)
    segs, start = [], 0
    for i in range(1, n + 1):
        if i == n or lab[i] != lab[start]:
            segs.append([start, i - 1, int(lab[start])])
            start = i
    merged = []
    for sg in segs:
        if merged and (sg[1] - sg[0] + 1 < min_len or sg[2] == merged[-1][2]):
            merged[-1][1] = sg[1]
        else:
            merged.append(sg)
    if len(merged) > 1 and merged[0][1] - merged[0][0] + 1 < min_len:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    out = []
    for a, b, _e in merged:
        e = int(np.argmax(lines_run[:, a:b + 1].sum(axis=1)))
        out.append((a0 + a, a0 + b, e))
    return out


def run_line(y: np.ndarray, fs: float, rate: float, lags=(0, 1, 2, 3, 4)) -> float:
    """The symbol-rate line over a whole hop, coherently (the clock runs
    unbroken within a hop), summed over the lag products y[n]·y*[n−d] the
    cyclic accumulator uses (|y|² alone is weak for a band-limited signal —
    measured: 63 % of single hops told apart, against far more with the
    lags): Σ_d |Σ e_d·exp(−j2π·rate·n/fs)|² / Σ |e_d|², e_d the lag product
    less its mean — each term about Exp(1) on noise."""
    if y.size < 16:
        return 0.0
    y = y.astype(np.complex128)
    tot = 0.0
    for d in lags:
        if d >= y.size // 2:
            break
        e = y[d:] * np.conj(y[: y.size - d])
        e = e - e.mean()
        den = float(np.sum(np.abs(e) ** 2))
        if den <= 0:
            continue
        ph = np.exp(-2j * np.pi * float(rate) * (np.arange(e.size) + 0.5 * d) / fs)
        tot += float(np.abs(np.dot(e, ph)) ** 2 / den)
    return tot


def follow_emitters(fws: list, fs_c: float, max_gap: int = 2, Y=None, rates=None) -> list:
    """Several hoppers share the band (more than one rate cleared the line).
    One channel per window — `hops.follow`'s rule for one hopper — would hand
    a window to whichever hop is louder and lose the other, so here every
    channel keeps its own runs of cells that clear the line for ANY emitter
    (several channels per window allowed: two hoppers at once), and each run
    goes to the emitter whose OWN symbol-rate line, summed over the run, is
    the strongest (energy lights any hop, whoever's it is; one window's line
    is too noisy to decide by — measured). One emitter: `hops_from` as
    before. Returns [hops per emitter]."""
    if not fws:
        return []
    if len(fws) == 1:
        hl = _hops.hops_from(fws[0], fs_c, max_gap)
        for h in hl:
            h["emitter"] = 0
            h.pop("first", None)
            h.pop("last", None)
        return [hl]
    tabs = np.stack([fw["table"] for fw in fws])            # [E, W, C]
    lines = np.stack([fw["line_sig"] for fw in fws])        # [E, W, C]
    thr = float(fws[0]["threshold"])
    comb = tabs.max(axis=0)
    ok = comb > thr
    W, C = ok.shape
    w = fws[0]["window_samples"]
    centres = fws[0]["centres_hz"]
    out: list = [[] for _ in fws]
    for c in range(C):
        idx = np.flatnonzero(ok[:, c])
        if idx.size == 0:
            continue
        runs, a, last = [], idx[0], idx[0]
        for i in idx[1:]:
            if i - last > max_gap + 1:
                runs.append((a, last))
                a = i
            last = i
        runs.append((a, last))
        for a, b in runs:
            for a2, b2, e in _split_by_line(lines[:, a:b + 1, c], a):
                sl = slice(a2, b2 + 1)
                if Y is not None and rates:
                    seg = Y[c, a2 * w:(b2 + 1) * w]
                    e = int(np.argmax([run_line(seg, fs_c, r) for r in rates]))
                out[e].append({"channel": int(c), "t0": a2 * w / fs_c,
                               "t1": (b2 + 1) * w / fs_c, "centre_hz": float(centres[c]),
                               "significance": float(comb[sl, c].max()), "emitter": e})
    for hl in out:
        hl.sort(key=lambda h: h["t0"])
    return out


# ---------------------------------------------------------------------------
# FOLLOW — keep only the predicted channel, stitched into one signal
# ---------------------------------------------------------------------------
def _channel_floors(Y: np.ndarray, w: int) -> np.ndarray:
    """Each channel's own noise level: the median of its window powers (a
    hopper is in any one channel a small part of the time)."""
    C, N = Y.shape
    W = max(1, N // max(1, w))
    blk = Y[:, : W * w].reshape(C, W, -1)
    return np.maximum(np.median(np.mean(blk.real ** 2 + blk.imag ** 2, axis=2), axis=1), 1e-30)


def _follow_blocks(spec: HopSpec, fs: float, n_learn: int, extra, should_stop, stdin,
                   block_s: float = 0.5):
    """The record after the learning window, in blocks, for follow_s seconds."""
    want = int(float(spec.follow_s) * fs)
    blk = max(1, int(block_s * fs))
    if spec.source == "scripted":
        x = extra[:want]
        for i in range(0, x.size, blk):
            yield x[i:i + blk]
        return
    if spec.source == "file":
        pth = Path(spec.path)
        if pth.suffix in (".sigmf-data", ".sigmf-meta") or pth.with_suffix(".sigmf-meta").exists():
            from atk_diffusion import sigmf
            meta = sigmf.read_meta(pth)
            total = sigmf.num_samples(pth, meta)
            end = min(total, n_learn + want)
            for i in range(n_learn, end, blk):
                z = np.asarray(sigmf.load(pth, i, min(blk, end - i)), np.complex64)
                yield z[0] if z.ndim > 1 else z
            return
        from atk_diffusion.cyclo.dwell import FORMATS
        bps = FORMATS[spec.fmt][1]
        with open(pth, "rb") as fh:
            fh.seek(n_learn * bps)
            got = 0
            while got < want:
                raw = fh.read(min(blk, want - got) * bps)
                if not raw:
                    break
                z = _decode(raw, spec.fmt)
                got += z.size
                yield z
        return
    from atk_diffusion.cyclo.dwell import FORMATS          # stdin: the live receiver
    src = stdin or sys.stdin.buffer
    bps = FORMATS[spec.fmt][1]
    got = 0
    while got < want:
        if should_stop and should_stop():
            break
        raw = src.read(min(blk, want - got) * bps)
        if not raw:
            break
        raw = raw[: len(raw) - len(raw) % bps]
        z = _decode(raw, spec.fmt)
        got += z.size
        yield z


def follow(pat, Y: np.ndarray, chz, centres_abs: np.ndarray, fs_c: float, fs: float,
           blocks, out: Path, bw_hz: float, guard_s: float = 0.0, max_miss: int = 8,
           truth=None, progress=None, truth_offset_hz: float = 0.0) -> dict:
    """Keep only the channel the pattern predicts for each hop slot — first
    the slots already in the learning record (the ones the follower missed
    are filled in too), then every slot of the stream that follows — each
    checked against that channel's own noise level (an energy test with a
    known null), all stitched in time order into ONE signal at the channel
    rate: `followed.sigmf-data` (+ .sigmf-meta, one annotation per hop).
    Eight unverified slots in a row is a lost lock: following stops there
    and says so (the pattern changed, or the emitter stopped)."""
    from atk_diffusion import sigmf
    guard = float(guard_s) if guard_s else 0.1 * pat.period_s
    w = max(16, int(round(pat.dwell_s * fs_c)))
    floors = _channel_floors(Y, w)
    path = out / "followed.sigmf-data"
    fh = open(path, "wb")
    anns, written = [], 0
    stats = {"slots": 0, "verified": 0, "unpredicted": 0, "learning_slots": 0, "lost_at_s": None,
             "truth_right": 0, "truth_tested": 0, "input_samples": 0}
    misses = 0
    thr = 3.0

    def take(k: int, buf: np.ndarray, base: int) -> bool:
        nonlocal written, misses
        f = pat.predict(k)
        stats["slots"] += 1
        if f is None:
            stats["unpredicted"] += 1
            return True
        t0, t1 = pat.slot_window(k, guard)
        a = max(0, int(round(t0 * fs_c)) - base)
        b = int(round(t1 * fs_c)) - base
        if b <= a:
            return True
        c = int(np.argmin(np.abs(centres_abs - f)))
        seg = buf[c, a:b]
        r = float(np.mean(seg.real ** 2 + seg.imag ** 2)) / float(floors[c])
        n_eff = max(1.0, seg.size * min(1.0, bw_hz / fs_c))
        sig = float(_sig.from_known_floor(r, n_eff))
        ok = sig >= thr
        stats["verified"] += int(ok)
        misses = 0 if ok else misses + 1
        anns.append({"core:sample_start": written, "core:sample_count": int(seg.size),
                     "core:freq_lower_edge": f - 0.5 * bw_hz, "core:freq_upper_edge": f + 0.5 * bw_hz,
                     "core:label": f"hop {k}" + ("" if ok else " (not verified)"),
                     "atk:significance": round(sig, 2), "atk:t0_s": round(t0, 6)})
        fh.write(seg.astype(np.complex64).tobytes())
        written += seg.size
        if truth is not None:
            mid = 0.5 * (t0 + t1)
            tr = [tt for tt in truth if tt[0] <= mid < tt[1]]
            if tr:
                stats["truth_tested"] += 1
                stats["truth_right"] += int(abs(tr[0][2] + truth_offset_hz - f) < 1.0)
        return misses < max_miss

    try:
        # 1. the learning record: every slot in it (missed hops filled in)
        N = Y.shape[1]
        k = pat.slot_of(0.0)
        while pat.slot_window(k)[0] < 0:
            k += 1
        lost = False
        while pat.slot_window(k, guard)[1] * fs_c <= N:
            stats["learning_slots"] += 1
            if not take(k, Y, 0):
                lost = True
                break
            k += 1
        written_learning = written
        # 2. the stream after it
        a_next = max(0, int(round(pat.slot_window(k, guard)[0] * fs_c)))
        buf, base = Y[:, a_next:].copy(), a_next
        for x in ([] if lost else blocks):
            stats["input_samples"] += int(np.asarray(x).size)
            Yb = chz.push(np.asarray(x, np.complex64))
            if Yb.shape[1]:
                buf = np.concatenate([buf, Yb], axis=1)
            while int(round(pat.slot_window(k, guard)[1] * fs_c)) - base <= buf.shape[1]:
                if not take(k, buf, base):
                    lost = True
                    stats["lost_at_s"] = round(pat.slot_window(k)[0], 3)
                    break
                k += 1
                a2 = int(round(pat.slot_window(k, guard)[0] * fs_c)) - base
                if a2 > 0:
                    buf, base = buf[:, a2:], base + a2
            if lost:
                break
            if progress:
                progress(stats)
    finally:
        fh.close()
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": fs_c, "core:version": "1.0.0",
                       "core:description": "a frequency hopper FOLLOWED: only the predicted channel of "
                                           "each hop, stitched in time order (ATK multi-waterfall, "
                                           "follow mode)",
                       "atk:pattern": pat.words()},
            "captures": [{"core:sample_start": 0}], "annotations": anns}
    sigmf.write_meta(path, meta)
    secs_in = stats["input_samples"] / fs
    wide = stats["input_samples"] * 8
    kept = (written - locals().get("written_learning", 0)) * 8      # the follow phase only
    stats.update({"file": str(path), "written_samples": written, "seconds_followed": secs_in,
                  "wideband_bytes": wide, "followed_bytes": kept,
                  "verified_frac": stats["verified"] / max(1, stats["slots"] - stats["unpredicted"])})
    words = (f"followed {stats['slots']} hop slots ({stats['learning_slots']} of them already in the "
             f"learning record) — {stats['verified_frac'] * 100:.0f} % verified in the predicted "
             f"channel; stitched into {path.name} ({written / fs_c:,.1f} s at {fs_c:,.0f} S/s)")
    if wide:
        words += (f"; {secs_in:,.1f} s of the span would have taken {wide / 2 ** 20:,.1f} MB, the "
                  f"followed hops {kept / 2 ** 20:,.2f} MB ({100 * kept / wide:.1f} %)")
    if stats["lost_at_s"] is not None:
        words += (f"; LOST LOCK at {stats['lost_at_s']:,.2f} s — {max_miss} predicted hops in a row "
                  "were empty (the pattern changed or the emitter stopped)")
    if stats["truth_tested"]:
        words += (f"; against the script, the predicted channel was right for "
                  f"{100 * stats['truth_right'] / stats['truth_tested']:.0f} % of slots")
    stats["words"] = words
    return stats


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
LIMITS = ("The hopset must lie inside the span (a 2.4 MS/s receiver sees part of "
          "most hopsets); a hop must hold enough symbols for the short-window probe "
          "(fast hoppers with few symbols a hop are followed less well); symbol timing "
          "restarts at every hop, so combining across hops is incoherent — the dehopped "
          "record gains in significance, not in coherent SNR. Several hoppers sharing "
          "the band: each hop goes to the hopper whose symbol-rate line is the stronger "
          "over that hop — short hops near the floor carry few symbols, so some go to "
          "the wrong one (measured: two hoppers at +6 dB in-band, 20 and 27 ms hops, "
          "75 % and 69 % of hops followed, against 87 % for one hopper at +3 dB).")


def _read_array(spec: HopSpec, should_stop, stdin) -> tuple:
    """(X (nel, n), fs, center_hz, truth) for the DF Hopper."""
    from atk_diffusion.cyclo import hop_df as _hd
    fs, center = float(spec.input_fs), float(spec.center_hz)
    nel = int(spec.nel)
    if spec.source == "scripted":
        man, _g, _w = _hd.make_array(spec.array)
        X, truth = _hd.scripted_array(fs, float(spec.seconds), center, float(spec.bearing_deg),
                                      float(spec.snr_db), float(spec.rate_hz), float(spec.hop_rate),
                                      float(spec.channel_hz), int(spec.hopset_n), spec.order, man,
                                      int(spec.seed), nel)
        return X, fs, center, truth
    if spec.source == "file":
        from atk_diffusion import sigmf
        meta = sigmf.read_meta(spec.path)
        fs = float(sigmf.sample_rate_of(meta))
        n = int(min(sigmf.num_samples(spec.path, meta), fs * float(spec.max_seconds)))
        X = np.atleast_2d(np.asarray(sigmf.load(spec.path, 0, n), np.complex64))
        if X.shape[0] != nel:
            raise ValueError(f"the recording has {X.shape[0]} channel(s); the DF Hopper needs {nel} "
                             "coherent ones")
        return X[_hd.element_order(spec.array)], fs, float(sigmf.center_of(meta)), None
    src = stdin or sys.stdin.buffer                         # the Kraken: cf32 × nel interleaved
    want = int(fs * float(spec.max_seconds)) * 8 * nel
    parts, got = [], 0
    while got < want:
        if should_stop and should_stop():
            break
        b = src.read(min(want - got, 8 * nel * int(0.1 * fs)))
        if not b:
            break
        parts.append(b)
        got += len(b)
    raw = b"".join(parts)
    raw = raw[: len(raw) - len(raw) % (8 * nel)]
    X = np.frombuffer(raw, np.complex64).reshape(-1, nel).T.copy()
    # receiver channels → element order (the cabling map), before any estimator
    return X[_hd.element_order(spec.array)], fs, center, None


def run_df(spec: HopSpec, out: Path, stage, should_stop=None, stdin=None) -> dict:
    """The DF Hopper: every burst between f_lo and f_hi DF'd, its bandwidth
    measured; the bursts grouped into emitters; the strongest emitter's
    pattern learned from its own bursts — and when it is predictable, every
    predicted hop integrated into one bearing."""
    from atk_diffusion.cyclo import hop_df as _hd
    from atk_diffusion.cyclo import hop_predict as _hp
    t_start = time.time()
    stage("capturing" if spec.source == "stdin" else "loading", "reading the array's channels")
    X, fs, center, truth = _read_array(spec, should_stop, stdin)
    secs = X.shape[1] / fs if fs else 0.0
    man, geo, arr_words = _hd.make_array(spec.array)
    stage("mapping", f"{X.shape[0]} elements, {secs:,.1f} s — power and covariance per cell", 0.3)
    cm = _hd.cell_map(X, fs, center, float(spec.f_lo_hz), float(spec.f_hi_hz))
    stage("bursts", "finding and DF-ing every burst", 0.5)
    bursts = _hd.df_bursts(cm, man, geo, float(spec.pfa), method=spec.df_method)
    emitters = _hd.group_emitters(bursts)
    for em in emitters:
        em["bw_hz"] = _hd.emitter_bandwidth(cm, [b for b in bursts if b.emitter == em["emitter"]])
        em["colour"] = _hops.EMITTER_COLOURS[em["emitter"] % len(_hops.EMITTER_COLOURS)]
    pattern = integrated = None
    if emitters:
        mem = [b for b in bursts if b.emitter == 0]
        hops = _hp.snap_centres([{"t0": b.t0, "t1": b.t1, "centre_hz": b.f_hz} for b in mem],
                                0.5 * cm.spacing)
        pat = _hp.learn(hops, resolution_s=cm.window_s)
        pattern = {"words": pat.words(), "regular": pat.regular, "predictable": pat.predictable,
                   "model": pat.model, "score": pat.score, "period_s": pat.period_s}
        if pat.regular and pat.predictable:
            stage("integrating", "the order is predictable — every hop into one bearing", 0.8)
            integrated = _hd.df_pattern(cm, pat, man, geo, emitters[0]["bw_hz"], spec.df_method)
    lo, hi = float(cm.freqs[0] - 0.5 * cm.spacing), float(cm.freqs[-1] + 0.5 * cm.spacing)
    blist = [{"t0": b.t0, "t1": b.t1, "f_hz": b.f_hz, "bw_hz": b.bw_hz, "theta_deg": b.theta_deg,
              "sigma_deg": b.sigma_deg, "significance": b.significance, "emitter": b.emitter,
              "centre_hz": b.f_hz} for b in bursts]
    if integrated:
        words = (f"DF Hopper: {len(bursts)} bursts between {lo / 1e6:,.4f} and {hi / 1e6:,.4f} MHz; "
                 f"emitter 1's order is predictable — {integrated['words']}")
    elif emitters:
        e0 = emitters[0]
        words = (f"DF Hopper: {len(bursts)} bursts between {lo / 1e6:,.4f} and {hi / 1e6:,.4f} MHz, "
                 f"every one DF'd: " + "; ".join(
                     f"emitter {e['emitter'] + 1} at {e['theta_deg']:,.1f}° ({e['bursts']} bursts, "
                     f"scatter ±{e['spread_deg']:,.1f}°, bursts {e['bw_hz'] / 1e3:,.1f} kHz wide)"
                     for e in emitters[:4])
                 + (f". Emitter 1's order is not predictable, so each burst stands alone"
                    if pattern and not pattern["predictable"] else "")
                 + f" ({e0['bursts']} bursts average to ±{e0['mean_sigma_deg']:,.2f}° if they are one "
                   "emitter)")
    else:
        words = (f"DF Hopper: no burst cleared the line between {lo / 1e6:,.4f} and {hi / 1e6:,.4f} MHz "
                 f"in {secs:,.1f} s")
    if truth is not None and bursts:
        err = np.array([(b.theta_deg - float(spec.bearing_deg) + 180) % 360 - 180 for b in bursts])
        words += (f". Against the script ({float(spec.bearing_deg):g}°): single bursts "
                  f"±{float(np.sqrt(np.mean(err ** 2))):,.1f}° rms")
        if integrated:
            words += (f", integrated "
                      f"{(integrated['theta_deg'] - float(spec.bearing_deg) + 180) % 360 - 180:+,.2f}°")
    floor = np.maximum(np.median(cm.power, axis=0), 1e-30)
    rows = {"energy": (10 * np.log10(np.maximum(cm.power / floor[None, :], 1e-6))).astype(np.float32),
            "t": cm.t, "f": cm.freqs}
    res = {"ok": True, "mode": "df", "words": words, "array": arr_words, "fs": fs, "center_hz": center,
           "seconds": secs, "channel_hz": cm.spacing, "f_lo_hz": lo, "f_hi_hz": hi,
           "bursts": blist, "hops": blist, "emitters": emitters, "pattern": pattern,
           "integrated": integrated, "limits": LIMITS_DF, "elapsed_s": time.time() - t_start,
           "colour": _sig.METHOD_COLOURS["hops"]}
    tmp = out / "hops_rows.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **rows)
    os.replace(tmp, out / "hops_rows.npz")
    _atomic_json(out / "hops_result.json", res)
    stage("done", words, 1.0)
    return res


LIMITS_DF = ("DF needs a coherent array — the KrakenSDR's five channels, calibrated. Bearings are "
             "relative to the array's forward axis. Each burst stands alone when the order is not "
             "predictable (σ from its own snapshots); a predictable order lets every hop add to one "
             "bearing, even hops too weak to see alone. atkdf's σ keeps a fixed allowance for an "
             "uncalibrated array model that more hops cannot remove — calibrate the array for that. "
             "Two hoppers on the same bearing with the same bandwidth read as one emitter.")


def run(spec: HopSpec, should_stop=None, stdin=None) -> dict:
    out = Path(spec.out_dir) if spec.out_dir else Path.cwd()
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    def stage(name: str, words: str, frac: float = 0.0) -> None:
        _atomic_json(out / "hops_state.json", {"stage": name, "words": words,
                                               "progress": float(frac),
                                               "elapsed_s": time.time() - t_start})
        log.info("hops: %s — %s", name, words)

    if spec.df:
        return run_df(spec, out, stage, should_stop, stdin)
    truth = None
    extra = None
    if spec.source == "scripted":
        stage("loading", "building the scripted test hopper")
        if spec.follow:                                   # the script runs on past the learning
            import copy
            longer = copy.copy(spec)
            longer.seconds = float(spec.seconds) + float(spec.follow_s)
            x_all, truth = scripted_hopper(longer)
            _TRUTHS[id(spec)] = _TRUTHS.pop(id(longer), {})
            n_learn = int(float(spec.seconds) * float(spec.input_fs))
            x, extra = x_all[:n_learn], x_all[n_learn:]
        else:
            x, truth = scripted_hopper(spec)
        fs, center = float(spec.input_fs), float(spec.center_hz)
    elif spec.source == "file":
        stage("loading", f"reading {spec.path}")
        x, fs, center = load_file(spec)
    elif spec.source == "stdin":
        stage("capturing", f"capturing {spec.max_seconds:g} s from the receiver")
        x = read_stdin(spec, should_stop, stdin,
                       lambda f: stage("capturing", f"captured {f * 100:.0f} %", f))
        fs, center = float(spec.input_fs), float(spec.center_hz)
    else:
        raise ValueError(f"unknown hop source {spec.source!r}")
    secs = x.size / fs if fs else 0.0
    if x.size < fs * 0.5:
        res = {"words": f"only {secs:.2f} s of signal — the hop survey needs at least 0.5 s",
               "ok": False, "limits": LIMITS}
        _atomic_json(out / "hops_result.json", res)
        stage("done", res["words"], 1.0)
        return res

    stage("learning", f"learning the symbol rate across the channels ({secs:,.1f} s)", 0.2)
    bw = float(spec.signal_bw_hz or 0.5 * spec.channel_hz)
    Y, chz = _hops._channelise(x, fs, float(spec.channel_hz), 0.45, bw)
    fs_c = chz.fs_out
    lr = _hops.learn_rate(Y, fs_c, int(spec.segment), pfa=float(spec.pfa), alpha_max_hz=bw)
    rates = _hops.emitter_rates(lr, int(spec.max_emitters))
    rows = energy_rows(x, fs, center)
    emitters, all_hops = [], []
    fws = []
    for e, (rate, _rsig) in enumerate(rates):
        stage("following", f"following emitter {e + 1} at {rate:,.1f} Hz", 0.4 + 0.1 * e)
        fws.append(_hops.follow(Y, fs_c, center + chz.centres, rate, float(spec.window_s),
                                float(spec.pfa)))
    per = follow_emitters(fws, fs_c, Y=Y, rates=[r for r, _ in rates])
    for e, (rate, rsig) in enumerate(rates):
        if should_stop and should_stop():
            break
        hl = per[e]
        rec = _hops.dehop(Y, fs_c, hl)
        dur = np.array([h["t1"] - h["t0"] for h in hl]) if hl else np.zeros(0)
        starts = np.array(sorted(h["t0"] for h in hl))
        dwell = float(np.median(dur)) if dur.size else 0.0
        hop_rate = float(1.0 / np.median(np.diff(starts))) if starts.size > 2 else 0.0
        seg = (int(min(spec.segment, 2 ** int(math.log2(max(64, int(dwell * fs_c))))))
               if dwell else int(spec.segment))
        d_sig = _hops._rate_sig(rec, fs_c, rate, seg)
        single = 0.0
        for h in sorted(hl, key=lambda d: -d["significance"])[:5]:
            a, b = int(round(h["t0"] * fs_c)), int(round(h["t1"] * fs_c))
            single = max(single, _hops._rate_sig(Y[h["channel"], a:b], fs_c, rate, seg))
        colour = _hops.EMITTER_COLOURS[e % len(_hops.EMITTER_COLOURS)]
        em = {"emitter": e, "rate_hz": rate, "rate_significance": rsig, "hops": len(hl),
              "hop_rate_hz": hop_rate, "dwell_s": dwell,
              "hopset_hz": sorted({round(h["centre_hz"], 1) for h in hl}),
              "dehop_significance": d_sig, "best_single_hop_significance": single,
              "dehop_seconds": rec.size / fs_c, "colour": colour,
              "dehopped": f"dehopped_{e}.c64"}
        em["words"] = (f"emitter {e + 1}: symbol rate {rate:,.1f} Hz (significance "
                       f"{rsig:.1f}); {len(hl)} hops over {len(em['hopset_hz'])} "
                       f"frequencies" + (f", about {hop_rate:,.1f} hops/s, dwell "
                                         f"≈ {dwell * 1e3:,.1f} ms" if hop_rate else "")
                       + (f"; dehopped {rec.size / fs_c:,.1f} s scores {d_sig:.1f} "
                          f"against {single:.1f} for the best single hop" if rec.size else ""))
        rec.astype(np.complex64).tofile(out / em["dehopped"])
        stage("dehopping", f"emitter {e + 1}: the dehopped record's cyclic waterfall",
              0.5 + 0.15 * e)
        cyc, alpha = dehop_rows(rec, fs_c, int(spec.segment))
        rows[f"dehop_cyc_{e}"] = cyc
        rows["dehop_alpha"] = alpha
        emitters.append(em)
        all_hops += hl
    all_hops.sort(key=lambda h: h["t0"])
    pattern = follow_res = None
    if per and per[0]:
        from atk_diffusion.cyclo import hop_predict as _hp
        fine = _hp.refine_starts(per[0], Y, fs_c, max(16, int(round(float(spec.window_s) * fs_c))))
        pat = _hp.learn(fine, resolution_s=2.0 / fs_c)
        pattern = {"words": pat.words(), "regular": pat.regular, "predictable": pat.predictable,
                   "model": pat.model, "score": pat.score, "tested": pat.tested,
                   "period_s": pat.period_s, "jitter_s": pat.jitter_s, "dwell_s": pat.dwell_s,
                   "cycle_len": len(pat.cycle), "step": pat.step}
        if spec.follow:
            if pat.regular and pat.predictable:
                stage("following", "the pattern is regular — following it, keeping only the "
                      "predicted channel", 0.8)
                blocks = _follow_blocks(spec, fs, x.size, extra, should_stop, stdin)
                truth_all = truth if truth is not None else None
                follow_res = follow(pat, Y, chz, center + chz.centres, fs_c, fs, blocks, out, bw,
                                    float(spec.guard_s), truth=truth_all, truth_offset_hz=center,
                                    progress=lambda st_: stage("following",
                                                               f"{st_['slots']} hops followed", 0.9))
            else:
                follow_res = {"words": "not followed — " + pat.words(), "slots": 0}
    acc = None
    if truth is not None:
        truth = [t for t in truth if t[1] <= secs + 1e-9]       # the learning window only
        acc = _hops.hop_accuracy([h for h in all_hops if h["emitter"] == 0], truth)
        truths = {r: [t for t in tl if t[1] <= secs + 1e-9]
                  for r, tl in _TRUTHS.pop(id(spec), {}).items()}
        for em in emitters:                     # each found emitter against its own script
            if truths:
                r = min(truths, key=lambda q: abs(q - em["rate_hz"]))
                if abs(r - em["rate_hz"]) < 0.02 * r:
                    em["accuracy"] = _hops.hop_accuracy(
                        [h for h in all_hops if h["emitter"] == em["emitter"]], truths[r])
                    if em["emitter"] == 0:
                        acc = em["accuracy"]
    if emitters:
        words = "; ".join(em["words"] for em in emitters) + "."
    else:
        words = (f"no symbol rate common to the channels cleared the line "
                 f"(best {lr.get('significance', 0.0):.1f} against {lr.get('threshold', 0.0):.1f}) "
                 "— no hopper followed.")
    if pattern:
        words += " Pattern: " + pattern["words"]
    if follow_res:
        words += " Follow: " + follow_res["words"] + "."
    scored = [em for em in emitters if em.get("accuracy")]
    if scored:
        words += " Against the scripted truth: " + "; ".join(
            f"emitter {em['emitter'] + 1} {em['accuracy']['hit_rate'] * 100:.0f} % of hops "
            f"followed, {em['accuracy']['seen_rate'] * 100:.0f} % seen, "
            f"{em['accuracy']['false_rate'] * 100:.0f} % false" for em in scored) + "."
    elif acc:
        words += (f" Against the scripted truth: {acc['hit_rate'] * 100:.0f} % of hops "
                  f"followed, {acc['seen_rate'] * 100:.0f} % seen, "
                  f"{acc['false_rate'] * 100:.0f} % false.")
    res = {"ok": True, "words": words, "limits": LIMITS, "source": spec.source,
           "seconds": secs, "fs": fs, "center_hz": center, "channel_hz": spec.channel_hz,
           "channels": int(Y.shape[0]), "fs_dehop": fs_c, "window_s": spec.window_s,
           "rate_threshold": float(lr.get("threshold", 0.0)),
           "rate_best_significance": float(lr.get("significance", 0.0)),
           "emitters": emitters, "hops": all_hops, "accuracy": acc,
           "pattern": pattern, "follow": follow_res,
           "truth": [list(t) for t in truth] if truth is not None and len(truth) <= 5000 else None,
           "colour": _sig.METHOD_COLOURS["hops"], "elapsed_s": time.time() - t_start}
    tmp = out / "hops_rows.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **rows)
    os.replace(tmp, out / "hops_rows.npz")
    _atomic_json(out / "hops_result.json", res)
    stage("done", words, 1.0)
    return res
