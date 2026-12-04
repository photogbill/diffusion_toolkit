# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The survey's channelizer is Bill's polyphase filterbank (atkdsp §28b, and
the same filterbank on the card, atk_gpu §28b) — not a second one written
for the multi-waterfall.

Bill, 2026-12-04: *"Can we use the channelizer I already have built?"*

WHY IT FITS. atkdsp's `Pfb`, atk_gpu's `Pfb` and the numpy twin
`atkdsp.reference.Pfb` build the same prototype, produce the same
[nel][nchan][m] layout and rotate every bin to the TRUE baseband of its
channel referenced to input sample 0 — so the conjugate lag products never
see a seam at a block boundary, and a stream can move between the card and
the CPU mid-flight with nothing lost (atk_gpu docs/GPU_PLAN.md §5.3).

THE GRID. That filterbank's channels are as wide as their spacing (cutoff
half a spacing). The survey wants channels `channel_hz` wide HALF-overlapped,
so a signal anywhere in the span sits near some channel's centre. This runs
the filterbank on TWO element streams on one block clock (its `process_n`,
the same call the Kraken's five elements use): the input, and the input moved
down half a spacing by an NCO on the absolute sample index. Element 0's bins
are centred on k·s, element 1's on k·s + s/2; interleaved, that is the
half-overlapped grid, from Bill's kernel unchanged.

THE RATE. 3× oversampled by default (output 3·s per channel): `probe_
decimation`'s rule — at least 2.5× the channel width, so the lag products
reach the 1¼-symbol lag where FSK puts its line. The rotation is right at
any oversampling since atkdsp 0.21.

THE ENGINES, best first: "gpu" (atk_gpu.Pfb), "atkdsp" (the C library,
threaded), "numpy" (`NumpyPfb` here: the reference twin vectorised —
`tests/test_pfb_bank.py` holds it to `atkdsp.reference.Pfb`; the C and the
card are held to the twin by their own repos' referees, and to this module
by `pfb_bank_referee.bat`).

    bank = ChannelBank(fs, 12_500)            # engine "auto"
    Y = bank.push(iq)                          # [channels, m] complex64
    bank.centres, bank.fs_out, bank.channels
    bank.move_to("cpu")                        # seamless: no hop lost or repeated
"""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_OVERSAMPLE = 3
TAPS_PER_POLY = 12
ATTEN_DB = 80.0
USABLE = 0.45
CARD_MAX_N = 1 << 18          # samples per element per card call (the binding splits more)

ENGINE_WORDS = {
    "gpu": "Bill's PFB on the card (atk_gpu)",
    "atkdsp": "Bill's PFB in C (atkdsp)",
    "numpy": "Bill's PFB, numpy twin",
}

_mods: dict = {"tried": False, "atkdsp": None, "reference": None, "why": ""}


# ---------------------------------------------------------------------------
# Finding atkdsp — the order ATK's dsp_native uses, then the override
# ---------------------------------------------------------------------------
def _atkdsp_homes() -> list:
    out = []
    try:
        from atk_diffusion.paths import toolkit_root
        base = toolkit_root().parent
        out += [base / "ATK" / "vendor" / "atkdsp", base / "atkdsp"]
    except Exception:                                   # noqa: BLE001
        log.debug("toolkit_root unavailable", exc_info=True)
    env = os.environ.get("ATKDSP_HOME")
    if env:
        out.append(Path(env))
    return out


def atkdsp_modules() -> tuple:
    """(binding or None, reference twin or None, why-not in words). The
    binding is returned only when its library loads. Never raises."""
    if _mods["tried"]:
        return _mods["atkdsp"], _mods["reference"], _mods["why"]
    _mods["tried"] = True
    if "atkdsp" not in sys.modules:
        for home in _atkdsp_homes():
            py = home / "python"
            if (py / "atkdsp" / "__init__.py").exists():
                if str(py) not in sys.path:
                    sys.path.insert(0, str(py))
                break
    try:
        import atkdsp                                    # noqa: F401
    except Exception as exc:                            # noqa: BLE001
        _mods["why"] = f"atkdsp is not importable here ({exc})"
        log.info("PFB: %s — the numpy twin runs", _mods["why"])
        return None, None, _mods["why"]
    mod = sys.modules["atkdsp"]
    try:
        from atkdsp import reference
        _mods["reference"] = reference
    except Exception:                                   # noqa: BLE001
        log.warning("atkdsp.reference would not import", exc_info=True)
    try:
        if mod.available() and hasattr(mod, "Pfb"):
            _mods["atkdsp"] = mod
        else:
            _mods["why"] = "the atkdsp library is not built here"
    except Exception as exc:                            # noqa: BLE001
        _mods["why"] = f"the atkdsp library would not load ({exc})"
        log.info("PFB: %s", _mods["why"], exc_info=True)
    return _mods["atkdsp"], _mods["reference"], _mods["why"]


def _card_module():
    """atk_gpu when it imports and answers (the same discovery as cyclo.gpu)."""
    from atk_diffusion.cyclo import gpu as _gpu
    _gpu._load()
    return _gpu._mod.get("atk_gpu"), _gpu._mod.get("why", "")


# ---------------------------------------------------------------------------
# The numpy twin, vectorised
# ---------------------------------------------------------------------------
def _kaiser_beta(atten_db: float) -> float:
    A = float(atten_db)
    if A > 50.0:
        return 0.1102 * (A - 8.7)
    if A >= 21.0:
        return 0.5842 * (A - 21.0) ** 0.4 + 0.07886 * (A - 21.0)
    return 0.0


def prototype(nchan: int, taps_per_poly: int, atten_db: float) -> np.ndarray:
    """atkdsp's PFB prototype, exactly as `reference.pfb_prototype` builds it:
    length nchan·K, cutoff half a spacing, Kaiser, unit DC gain × nchan."""
    L = int(nchan) * int(taps_per_poly)
    fc = 1.0 / (2.0 * nchan)
    n = np.arange(L) - (L - 1) / 2.0
    h = 2.0 * fc * np.sinc(2.0 * fc * n)
    h = h * np.kaiser(L, _kaiser_beta(atten_db))
    h = h / np.sum(h)
    return (h * nchan).astype(np.float64)


class NumpyPfb:
    """`atkdsp.reference.Pfb`, vectorised: the same arguments, prototype,
    hop windows and rotation, many hops per numpy call instead of one per
    Python loop. complex64 out, as the C and the card give."""

    engine = "numpy"

    def __init__(self, fs, nchan, oversample=2, taps_per_poly=TAPS_PER_POLY,
                 atten_db=ATTEN_DB, max_nel=1, chunk_hops: int = 1024):
        self.fs = float(fs)
        self.nchan = int(nchan)
        self.os = int(oversample)
        self.K = int(taps_per_poly)
        self.max_nel = int(max_nel)
        if not self.fs > 0 or self.nchan < 2 or self.nchan % self.os:
            raise ValueError("pfb: fs, nchan, oversample")
        if self.K < 2 or self.max_nel < 1:
            raise ValueError("pfb: taps_per_poly, max_nel")
        self.h = prototype(self.nchan, self.K, atten_db).astype(np.float32)
        self.L = self.h.size
        self.hop = self.nchan // self.os
        self.ov = self.L - self.hop
        self.chunk = max(1, int(chunk_hops))
        self._W = np.exp(-2j * np.pi * np.arange(self.nchan) / self.nchan).astype(np.complex64)
        self._k = np.arange(self.nchan, dtype=np.int64)
        self.atten = float(atten_db)
        self.reset()

    def reset(self) -> None:
        self._buf = [np.zeros(self.ov, np.complex64) for _ in range(self.max_nel)]
        self.b = 0

    def out_rate(self) -> float:
        return self.os * self.fs / self.nchan

    def group_delay(self) -> float:
        return (self.L - 1) / 2.0

    def out_hops(self, n: int) -> int:
        return (self._buf[0].size - self.ov + int(n)) // self.hop

    def describe(self) -> str:
        return (f"numpy PFB {self.nchan} ch × {self.os}x, {self.K} taps/poly, "
                f"{self.atten:.0f} dB")

    def process_n(self, ins, nel) -> np.ndarray:
        from numpy.lib.stride_tricks import sliding_window_view
        nel = int(nel)
        if nel < 1 or nel > self.max_nel:
            raise ValueError("pfb: nel")
        xs = [np.asarray(ins[e], np.complex64).ravel() for e in range(nel)]
        n = xs[0].size
        if any(x.size != n for x in xs):
            raise ValueError("pfb: element length mismatch")
        for e in range(nel):
            self._buf[e] = np.concatenate([self._buf[e], xs[e]])
        m = (self._buf[0].size - self.ov) // self.hop
        out = np.empty((nel, self.nchan, max(m, 0)), np.complex64)
        for s in range(0, m, self.chunk):
            e_ = min(m, s + self.chunk)
            b = self.b + np.arange(s, e_, dtype=np.int64)
            r = ((b + 1) * self.hop) % self.nchan
            rot = self._W[(r[:, None] * self._k[None, :]) % self.nchan]
            for el in range(nel):
                seg = self._buf[el][s * self.hop:(e_ - 1) * self.hop + self.L]
                v = sliding_window_view(seg, self.L)[::self.hop]
                fold = (v * self.h).reshape(e_ - s, self.K, self.nchan).sum(axis=1)
                out[el, :, s:e_] = (np.fft.fft(fold, axis=1) * rot).T
        if m > 0:
            for e in range(nel):
                self._buf[e] = self._buf[e][m * self.hop:]
            self.b += m
        return out

    def process(self, x) -> np.ndarray:
        return self.process_n([x], 1)[0]


# ---------------------------------------------------------------------------
# The half-overlapped bank
# ---------------------------------------------------------------------------
def plan_grid(fs: float, channel_hz: float, oversample: int = DEFAULT_OVERSAMPLE) -> dict:
    """nchan (a multiple of the oversampling), the true spacing fs/nchan
    (within half a channel of `channel_hz`), the per-channel output rate."""
    os_ = max(2, int(oversample))
    nchan = os_ * max(1, int(round(float(fs) / float(channel_hz) / os_)))
    nchan = max(nchan, 2 * os_)
    spacing = float(fs) / nchan
    return {"nchan": nchan, "oversample": os_, "spacing": spacing,
            "fs_out": os_ * spacing, "hop": nchan // os_}


class ChannelBank:
    """Every channel of the span from Bill's PFB, half-overlapped (or on the
    plain grid with `half_step=False`), on the best engine available."""

    def __init__(self, fs: float, channel_hz: float, usable: float = USABLE,
                 half_step: bool = True, engine: str = "auto",
                 oversample: int = DEFAULT_OVERSAMPLE, taps_per_poly: int = TAPS_PER_POLY,
                 atten_db: float = ATTEN_DB, gpu_budget_mb: float = 256.0,
                 card_max_n: int = CARD_MAX_N):
        self.fs = float(fs)
        p = plan_grid(fs, channel_hz, oversample)
        self.nchan, self.os, self.spacing = p["nchan"], p["oversample"], p["spacing"]
        self.fs_out, self.hop = p["fs_out"], p["hop"]
        self.K, self.atten = int(taps_per_poly), float(atten_db)
        self.L = self.nchan * self.K
        self.width_hz = self.spacing
        self.nel = 2 if half_step else 1
        self.gpu_budget_mb = float(gpu_budget_mb)
        self.card_max_n = int(card_max_n)
        k = np.arange(self.nchan)
        c0 = np.where(k < self.nchan / 2, k, k - self.nchan) * self.spacing
        cands = [(0, int(i), float(c0[i])) for i in k]
        if half_step:
            cands += [(1, int(i), float(c0[i] + 0.5 * self.spacing)) for i in k]
        lim = float(usable) * self.fs
        cands = [c for c in cands if abs(c[2]) + 0.5 * self.width_hz <= lim]
        cands.sort(key=lambda c: c[2])
        self._el = np.array([c[0] for c in cands], np.int64)
        self._bin = np.array([c[1] for c in cands], np.int64)
        self.centres = np.array([c[2] for c in cands], np.float64)
        self.keep = self._bin                      # (StreamChannelizer's name)
        self.delay_samples = (self.L - 1) / 2.0
        # NCO for element 1: exp(-j·π·n/nchan) on the ABSOLUTE sample index
        self._nco = np.exp(-1j * np.pi * np.arange(2 * self.nchan) / self.nchan).astype(np.complex64)
        self._tail_cap = self.L + 2 * self.nchan
        self.pos = 0                                # input samples consumed
        self.hops = 0                               # output samples delivered per channel
        self.out_index = 0
        self.moves: list = []
        self._tail = np.zeros(0, np.complex64)
        self.engine = ""
        self.engine_words = ""
        self.pfb = None
        self._open(engine)

    @property
    def channels(self) -> int:
        return int(self.centres.size)

    @property
    def chan_map(self) -> np.ndarray:
        """Each survey channel's place in the filterbank's [nel][nchan] output:
        element·nchan + bin (what atk_gpu's PFB feed takes, ABI 5)."""
        return (self._el * self.nchan + self._bin).astype(np.uint32)

    def can_stay_on_card(self) -> bool:
        return self.engine == "gpu" and hasattr(self.pfb, "process_keep")

    # -- engines ---------------------------------------------------------------
    def _make(self, engine: str):
        args = (self.fs, self.nchan, self.os, self.K, self.atten, self.nel)
        if engine == "gpu":
            mod, why = _card_module()
            if mod is None:
                raise RuntimeError(why or "atk_gpu is not available")
            from atk_diffusion.cyclo import gpu as _gpu
            ctx = _gpu._ctx(self.gpu_budget_mb)
            return mod.Pfb(*args, max_n=self.card_max_n, ctx=ctx)
        if engine == "atkdsp":
            mod, _ref, why = atkdsp_modules()
            if mod is None:
                raise RuntimeError(why or "the atkdsp library is not available")
            return mod.Pfb(*args)
        if engine == "numpy":
            return NumpyPfb(*args)
        raise ValueError(f"unknown PFB engine {engine!r}")

    def _order(self, engine: str) -> list:
        if engine in ("gpu", "atkdsp", "numpy"):
            return [engine] + [e for e in ("atkdsp", "numpy") if e != engine]
        if engine == "cpu":
            return ["atkdsp", "numpy"]
        return ["gpu", "atkdsp", "numpy"]          # auto

    def _open(self, engine: str) -> None:
        errors = []
        for e in self._order(engine):
            try:
                self.pfb = self._make(e)
                self.engine = e
                note = f" ({'; '.join(errors)})" if errors else ""
                self.engine_words = ENGINE_WORDS[e] + note
                log.info("channel bank: %d channels of %.2f kHz (%s grid, %dx) on %s",
                         self.channels, self.spacing / 1e3,
                         "half-overlapped" if self.nel == 2 else "plain", self.os,
                         self.engine_words)
                return
            except Exception as exc:                    # noqa: BLE001
                errors.append(f"{e}: {exc}")
                log.info("PFB engine %s unavailable", e, exc_info=True)
        raise RuntimeError("no PFB engine: " + "; ".join(errors))

    # -- feeding -----------------------------------------------------------------
    def _elements(self, x: np.ndarray, start: int) -> list:
        if self.nel == 1:
            return [x]
        idx = (start + np.arange(x.size, dtype=np.int64)) % (2 * self.nchan)
        return [x, x * self._nco[idx]]

    def _run(self, x: np.ndarray, start: int) -> np.ndarray:
        out = self.pfb.process_n(self._elements(x, start), self.nel)
        return np.asarray(out, np.complex64)

    def push(self, x) -> np.ndarray:
        x = np.asarray(x, np.complex64).ravel()
        if x.size == 0:
            return np.zeros((self.channels, 0), np.complex64)
        try:
            out = self._run(x, self.pos)
        except Exception:                               # noqa: BLE001
            if self.engine == "numpy":
                raise
            log.warning("PFB engine %s failed mid-stream — moving to the CPU",
                        self.engine, exc_info=True)
            self.move_to("cpu", why=f"{self.engine} failed")
            out = self._run(x, self.pos)
        Y = out[self._el, self._bin, :]
        self._tail = np.concatenate([self._tail, x])[-self._tail_cap:]
        self.pos += x.size
        self.hops += Y.shape[1]
        self.out_index = self.hops
        return Y

    def push_resident(self, x, sink) -> int:
        """The card engine only: channelize and leave each block on the card,
        calling sink(pfb_handle) after every block so the consumer (the cyclic
        feed, ABI 5) takes it there — the channels never come back to the PC.
        The bookkeeping a seamless move needs is kept exactly as push keeps
        it. Returns the hops made."""
        if not self.can_stay_on_card():
            raise RuntimeError("push_resident needs the card engine")
        x = np.asarray(x, np.complex64).ravel()
        made = 0
        step = max(self.hop, (int(getattr(self.pfb, "max_n", self.card_max_n)) // self.hop) * self.hop)
        for s in range(0, x.size, step):
            seg = x[s:s + step]
            made += int(self.pfb.process_keep(self._elements(seg, self.pos), self.nel))
            sink(self.pfb)
            self._tail = np.concatenate([self._tail, seg])[-self._tail_cap:]
            self.pos += seg.size
        self.hops += made
        self.out_index = self.hops
        return made

    def reset(self) -> None:
        self.pfb.reset()
        self._tail = np.zeros(0, np.complex64)
        self.pos = self.hops = self.out_index = 0

    def move_to(self, engine: str, why: str = "") -> str:
        """Seamless: a new handle is fed the stream again from an absolute
        sample a ≡ 0 (mod nchan) at least one prototype back, its warm-up
        hops are dropped, and it carries on — no hop lost or repeated, the
        rotation unchanged (GPU_PLAN §5.3). Returns the new engine."""
        old, old_pfb = self.engine, self.pfb
        a = max(0, ((self.pos - self.L - self.nchan) // self.nchan) * self.nchan)
        have0 = self.pos - self._tail.size
        if a < have0:                               # only when pos < tail cap: from 0
            a = 0 if have0 == 0 else ((have0 + self.nchan - 1) // self.nchan) * self.nchan
        self._open(engine)
        if self.pos > a:
            seg = self._tail[a - have0:]
            got = self._run(seg, a)
            want = self.pos // self.hop - a // self.hop
            if got.shape[2] != want:
                log.warning("PFB move: refeed gave %d hops, expected %d", got.shape[2], want)
        self.moves.append((old, self.engine, why))
        if old_pfb is not None and old_pfb is not self.pfb:
            try:
                close = getattr(old_pfb, "close", None)
                if callable(close):
                    close()
            except Exception:                           # noqa: BLE001
                log.debug("old PFB handle close failed", exc_info=True)
        log.info("channel bank moved %s → %s at sample %d%s", old, self.engine, self.pos,
                 f" ({why})" if why else "")
        return self.engine

    def status(self) -> dict:
        return {"engine": self.engine, "words": self.engine_words, "channels": self.channels,
                "nchan": self.nchan, "oversample": self.os, "spacing_hz": self.spacing,
                "fs_out": self.fs_out, "half_step": self.nel == 2, "pos": self.pos,
                "moves": list(self.moves)}


def bench(fs: float = 2.4e6, channel_hz: float = 12_500.0, seconds: float = 1.0,
          engine: str = "auto") -> dict:
    """Seconds of compute per second of signal for one engine."""
    import time
    bank = ChannelBank(fs, channel_hz, engine=engine)
    rng = np.random.default_rng(1)
    n = int(fs * seconds)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    t = time.perf_counter()
    for s in range(0, n, 1 << 18):
        bank.push(x[s:s + (1 << 18)])
    dt = time.perf_counter() - t
    return {"engine": bank.engine, "channels": bank.channels,
            "load": dt / seconds, "words": bank.engine_words}


def referee(seconds: float = 2.0, fs: float = 2.4e6, channel_hz: float = 12_500.0,
            tol: float = 1e-4) -> dict:
    """The C and card engines against the numpy twin, on Bill's PC: the same
    stream through each (fed in different block sizes), then one stream moved
    across every engine there is, mid-flight, against the twin's single run;
    then each engine's load at this span. {ok, lines, engines}."""
    import time
    rng = np.random.default_rng(7)
    n = int(fs * seconds)
    t = np.arange(n)
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
         + 0.3 * np.exp(2j * np.pi * 123_456.7 * t / fs)).astype(np.complex64)
    lines, ok = [], True
    base = ChannelBank(fs, channel_hz, engine="numpy")
    Yn = np.concatenate([base.push(x[s:s + (1 << 17)]) for s in range(0, n, 1 << 17)], axis=1)
    rms = float(np.sqrt(np.mean(np.abs(Yn) ** 2)))
    lines.append(f"span {fs / 1e6:g} MS/s, {base.channels} channels of {base.spacing / 1e3:.3f} kHz "
                 f"(half-overlapped, {base.os}x), {seconds:g} s; twin rms {rms:.4g}")
    have = ["numpy"]
    for eng in ("atkdsp", "gpu"):
        try:
            b = ChannelBank(fs, channel_hz, engine=eng)
        except Exception as exc:                        # noqa: BLE001
            lines.append(f"{eng}: not available — {exc}")
            continue
        if b.engine != eng:
            lines.append(f"{eng}: not available — {b.engine_words}")
            continue
        Ye = np.concatenate([b.push(x[s:s + 100_003]) for s in range(0, n, 100_003)], axis=1)
        if Ye.shape != Yn.shape:
            ok = False
            lines.append(f"{eng}: FAILED — shape {Ye.shape} against {Yn.shape}")
            continue
        err = float(np.max(np.abs(Ye - Yn))) / max(rms, 1e-12)
        good = err <= tol
        ok &= good
        have.append(eng)
        lines.append(f"{eng}: max |difference| / rms = {err:.2e} "
                     f"({'pass' if good else 'FAILED'}, limit {tol:g})")
    if len(have) > 1:
        order = have[1:] + ["numpy"] + have[1:2]
        b = ChannelBank(fs, channel_hz, engine=order[0])
        cuts = np.linspace(0, n, len(order) + 1).astype(int)
        parts = []
        for i, eng in enumerate(order):
            if i:
                b.move_to(eng, why="referee")
            parts.append(b.push(x[cuts[i]:cuts[i + 1]]))
        Ym = np.concatenate(parts, axis=1)
        same = Ym.shape == Yn.shape
        err = float(np.max(np.abs(Ym - Yn))) / max(rms, 1e-12) if same else float("inf")
        good = same and err <= tol
        ok &= good
        lines.append(f"moves {' → '.join(order)} mid-stream: max |difference| / rms = {err:.2e} "
                     f"({'pass — seamless' if good else 'FAILED'})")
    else:
        lines.append("moves: only the numpy twin is here, nothing to move between")
    for eng in have:
        try:
            r = bench(fs, channel_hz, min(seconds, 2.0), eng)
            lines.append(f"load {eng}: {r['load']:.3f} s of compute per s of signal "
                         f"({'keeps up' if r['load'] < 1 else 'falls behind'})")
        except Exception as exc:                        # noqa: BLE001
            log.warning("bench %s failed", eng, exc_info=True)
            lines.append(f"load {eng}: bench failed — {exc}")
        _ = time
    return {"ok": bool(ok), "lines": lines, "engines": have}


# ---------------------------------------------------------------------------
# One operator box: Bill's overlap-save extractor (atkdsp §28a)
# ---------------------------------------------------------------------------
#: input rate (samples/s, all elements together) above which TargetChannel's
#: "auto" moves the cut onto the card: one CPU core running the C Osx is
#: comfortable below it and falls behind well before an X410's 491.52 MS/s.
CARD_MIN_RATE = 25e6


def osx_taps(fs: float, bw: float, decim: int, nfft: int, atten_db: float = ATTEN_DB):
    """The taps atkdsp_osx_add designs for this box — lowpass fp = bw/2, stop
    at the channel rate − bw/2 (capped at fs/2), from atkdsp's own designer
    (its numpy twin, line for line), capped to nfft/2+1 and renormalised to
    DC gain 1 exactly as the C does. None without the twin."""
    _mod, ref, _why = atkdsp_modules()
    if ref is None or not hasattr(ref, "design_lowpass"):
        return None
    chan_rate = fs / decim
    fp, fstop = 0.5 * bw, min(chan_rate - 0.5 * bw, 0.5 * fs)
    if fstop <= fp:
        return None
    t = np.asarray(ref.design_lowpass(fp, fstop, float(atten_db), fs), np.float32)
    ov = nfft // 2
    if t.size > ov + 1:
        t = t[: ov + 1].astype(np.float64)
        sm = t.sum() or 1.0
        t = (t / sm).astype(np.float32)
    return t


def _open_card_osx(fs, nfft, bw, offset, decim, nel, atten_db, engine, max_n=1 << 22):
    """(atk_gpu.osx.Osx or None, words). The card when atk_gpu has §34, the
    RF tier is not "cpu" (the Cognitive Core keeps the card) — unless engine
    is "gpu" — and the taps can be designed. Never raises."""
    try:
        from atk_diffusion.cyclo import gpu as _gpu
        _gpu._load()
        from atk_gpu import osx as _gosx                    # noqa: PLC0415
        ok, why = _gosx.available_osx()
        if not ok:
            return None, why
        tier = _gpu.read_tier()["tier"]
        if tier == "cpu" and engine != "gpu":
            return None, "the RF tier is cpu — the Cognitive Core has the card"
        taps = osx_taps(fs, bw, decim, nfft, atten_db)
        if taps is None:
            return None, "atkdsp's designer twin is not importable, so the card has no taps"
        budget = _gpu.tier_budget_mb(tier if tier != "cpu" else "floor")
        h = _gosx.Osx(fs, nfft, taps, offset, decim, nel, max_n, _gpu._ctx(budget))
        return h, f"the overlap-save extractor on the card (atk_gpu §34), nfft {nfft}"
    except Exception as exc:                                # noqa: BLE001
        log.warning("the target extractor would not open on the card", exc_info=True)
        return None, f"the card would not open it ({exc})"


def _pow2_decim(fs: float, bw: float, nfft: int) -> int:
    d = 1
    while fs / (2 * d) >= 2.5 * bw and nfft % (4 * d) == 0:
        d *= 2
    return d


def _raw_to_c64(raw, fmt: str) -> np.ndarray:
    """atk_gpu's unpack on the CPU (the same scales)."""
    b = np.frombuffer(raw, np.uint8) if not isinstance(raw, np.ndarray) else np.ascontiguousarray(raw).view(np.uint8).ravel()
    if fmt in ("cf32", "cf32_le"):
        return b.view(np.complex64).copy()
    if fmt in ("ci16", "ci16_le", "cs16", "ci16q11"):
        v = b.view(np.int16).astype(np.float32) / (2048.0 if fmt == "ci16q11" else 32768.0)
    elif fmt == "ci8":
        v = b.view(np.int8).astype(np.float32) / 128.0
    elif fmt == "cu8":
        v = (b.astype(np.float32) - 127.5) / 127.5
    else:
        raise ValueError(f"unknown raw format {fmt!r}")
    return (v[0::2] + 1j * v[1::2]).astype(np.complex64)


class TargetChannel:
    """The channel an operator drew a box round — offset `offset_hz`, `bw_hz`
    wide — from Bill's overlap-save extractor (atkdsp `Osx`, "for operator
    targets"): its passband is flat across the whole box (fp = bw/2, stop at
    the channel rate − bw/2), mixed in absolute time so it is phase-continuous,
    and `nel` streams (a Kraken pair) run on ONE block clock so they stay
    phase-coherent. Landed on fs / 2^k, the lowest power-of-two rate at least
    2.5× the box (four or more samples a symbol, and no arbitrary resampler).

    Above CARD_MIN_RATE (all elements together) "auto" runs the cut ON THE
    CARD (atk_gpu §34, the same arithmetic with atkdsp's own taps) — one CPU
    core falls behind a wideband receiver; "gpu" forces it, "atkdsp" keeps
    it on the CPU. Without the atkdsp library it falls back to the streamed
    WOLA cut the first build used (`survey.StreamChannelizer`), per element,
    and says so."""

    def __init__(self, fs: float, bw_hz: float, offset_hz: float = 0.0, nel: int = 1,
                 engine: str = "auto", atten_db: float = ATTEN_DB):
        self.fs, self.bw, self.offset = float(fs), float(bw_hz), float(offset_hz)
        self.nel = int(nel)
        taps = 5.0 * self.fs / max(1.5 * self.bw, 1.0)
        self.nfft = int(max(4096, 2 ** math.ceil(math.log2(4 * taps))))
        self.nfft = min(self.nfft, 1 << 20)
        d = _pow2_decim(self.fs, self.bw, self.nfft)
        self.decim = d
        self.fs_out = self.fs / d
        self._lc = 0                       # samples short of the next block (as the C keeps)
        self.engine, self.engine_words, self.osx, self._wola, self.card = "", "", None, None, None
        why = ""
        if engine == "gpu" or (engine == "auto" and self.fs * self.nel >= CARD_MIN_RATE):
            self.card, cw = _open_card_osx(self.fs, self.nfft, self.bw, self.offset, d, self.nel,
                                           float(atten_db), engine)
            if self.card is not None:
                self.engine, self.engine_words = "gpu", cw
                self.fs_out = self.card.out_rate
            else:
                why = cw
        mod, _ref, why2 = (atkdsp_modules() if engine in ("auto", "atkdsp") and self.card is None
                           else (None, None, ""))
        why = why or why2
        if mod is not None and hasattr(mod, "Osx"):
            try:
                self.osx = mod.Osx(self.fs, self.nfft, float(atten_db), self.nel)
                self.ch = self.osx.add(self.offset, self.bw, self.fs_out)
                if self.ch < 0:
                    raise RuntimeError(f"osx_add refused ({self.ch})")
                self.engine = "atkdsp"
                self.engine_words = (f"Bill's overlap-save extractor in C (atkdsp), "
                                     f"nfft {self.nfft}")
            except Exception as exc:                    # noqa: BLE001
                log.warning("atkdsp Osx would not open — the WOLA cut runs", exc_info=True)
                why = str(exc)
                self.osx = None
        if self.osx is None and self.card is None:
            from atk_diffusion.cyclo.proposer import probe_decimation
            from atk_diffusion.cyclo.survey import StreamChannelizer
            self._wola = [StreamChannelizer(self.fs, 0.5 * self.bw, self.bw,
                                            probe_decimation(self.fs, self.bw), usable=0.5)
                          for _ in range(self.nel)]
            self.ci = int(np.argmin(np.abs(self._wola[0].centres - self.offset)))
            self.fs_out = self._wola[0].fs_out
            self.engine = "numpy"
            self.engine_words = ("the streamed WOLA cut (numpy)"
                                 + (f" — {why}" if why else ""))
        log.info("target channel %.1f kHz at %+.1f kHz, %.0f S/s, on %s",
                 self.bw / 1e3, self.offset / 1e3, self.fs_out, self.engine_words)

    def push(self, xs) -> list:
        """xs: one array per element (equal length) → one array per element,
        all the same length."""
        xs = [np.asarray(v, np.complex64).ravel() for v in xs[: self.nel]]
        if self.card is not None:
            y = self.card.process_n(xs)
            return [y[e].copy() for e in range(self.nel)]
        if self.osx is not None:
            return self._c_process(xs)
        return [w.push(v)[self.ci] if v.size else np.zeros(0, np.complex64)
                for w, v in zip(self._wola, xs)]

    def _c_process(self, xs: list) -> list:
        """atkdsp_osx_process_n with an exact output bound: blocks completed ×
        hop/decim (+64). atkdsp's own `out_max` ignored the leftover before
        2026-12-04 and a long filter overran it; this works with either DLL."""
        import ctypes as C
        n = xs[0].size
        hop = self.nfft // 2
        try:
            mod = sys.modules["atkdsp"]
            lib, handle = self.osx._lib, self.osx._p
            cfp, cf32 = mod._cfp, mod._Cf32
        except (KeyError, AttributeError):
            log.debug("atkdsp binding internals moved — using its process_n", exc_info=True)
            outs, _c = self.osx.process_n(xs, self.nel)
            self._lc = (self._lc + n) % hop
            return [np.asarray(outs[self.ch][e], np.complex64) for e in range(self.nel)]
        blocks = (self._lc + n) // hop
        cap = blocks * (hop // self.decim) + 64
        ns = int(self.osx.channels())
        arrs = [np.ascontiguousarray(v, np.complex64) for v in xs]
        bufs = [np.zeros(cap, np.complex64) for _ in range(self.nel)]
        ptrs = (C.POINTER(cf32) * (self.nel * ns))()
        for e in range(self.nel):
            for ci in range(ns):
                ptrs[e * ns + ci] = cfp(bufs[e]) if ci == self.ch else None
        counts = (C.c_size_t * max(ns, 1))()
        inarr = (C.POINTER(cf32) * self.nel)(*[cfp(a) for a in arrs])
        got = lib.atkdsp_osx_process_n(handle, inarr, self.nel, n, ptrs, counts, cap)
        if got < 0:
            raise RuntimeError(f"atkdsp_osx_process_n returned {got}")
        self._lc = (self._lc + n) % hop
        m = int(counts[self.ch])
        return [bufs[e][:m].copy() for e in range(self.nel)]

    def push_raw(self, raws, fmt: str) -> list:
        """The radio's own samples (one buffer per element, atk_gpu format
        name): unpacked ON THE CARD with the card engine; converted here
        otherwise."""
        if self.card is not None:
            y = self.card.process_raw_n(list(raws)[: self.nel], fmt)
            return [y[e].copy() for e in range(self.nel)]
        return self.push([_raw_to_c64(r, fmt) for r in list(raws)[: self.nel]])

    def close(self) -> None:
        if self.card is not None:
            try:
                self.card.close()
            except Exception:                               # noqa: BLE001
                log.warning("target extractor close failed", exc_info=True)
            self.card = None

    def reset(self) -> None:
        self._lc = 0
        if self.card is not None:
            self.card.reset()
        elif self.osx is not None:
            self.osx.reset()
        else:
            for w in self._wola:
                w.reset()
