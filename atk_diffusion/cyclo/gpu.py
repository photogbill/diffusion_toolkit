# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The cyclic accumulator on the card, and the card's budget in tiers
(ATK multi-waterfall plan, MG).

atk_gpu (Bill's GPU library, its own repo) has, from ABI 4, the accumulator's
per-segment work and its running sums resident in VRAM (`atk_gpu.cyclic`,
header §31). This module is the toolkit's one door to it:

  * `card_status()` — (True, "") or (False, why) — never raises.
  * `CardAccumulator` / `CardPyramid` — the same API as
    `cyclo.accumulate.CyclicAccumulator` / `Pyramid`, with the sums on the
    card. Their numbers are the numpy ones within GPU_PLAN §6's tolerance
    (the referee test is in atk_gpu, against outputs pinned from THIS numpy).
  * `make_pyramid(…)` — the card when it loads and the tier allows it, else
    the CPU, and `engine_words` says which and why.
  * `to_cpu(card_pyramid)` / `to_card(cpu_pyramid)` — move a running
    accumulation between engines WITHOUT losing the time already integrated
    (the sums are copied). That is how RF steps down when the Core needs the
    card, and back up later.

THE TIERS (an extension of atk_gpu's governor, never a second broker — ATK's
`gpu_lease` stays the authority; ATK writes the tier, this reads it):

    floor   the Cognitive Core is loaded and generating   ~1.5 GB for RF
    shared  the Core is loaded but idle                     ~4 GB
    open    the Core is unloaded                            ~12 GB (or what is free)
    cpu     RF must leave the card at once

ATK's `atk/core/rf_gpu_tier.py` writes `{"tier", "why", "t"}` to a small JSON
file; a survey process polls it (`TierWatch`) and steps DOWN at once — the
Core always wins — and back UP only after the tier has held for
`UP_DWELL_S`. No tier file (the toolkit run on its own, or ATK not
answering for `STALE_S`) means "floor": the safe assumption.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from atk_diffusion.cyclo import accumulate as _acc

log = logging.getLogger(__name__)

TIERS = ("cpu", "floor", "shared", "open")

#: VRAM (MB) RF may hold on each tier. `open` is capped again by what the
#: card has free less HEADROOM_MB.
TIER_BUDGET_MB = {"cpu": 0.0, "floor": 1536.0, "shared": 4096.0, "open": 12288.0}

TIER_WORDS = {
    "cpu": "RF is off the card (the Cognitive Core needs it all)",
    "floor": "floor tier — the Cognitive Core is loaded and generating; RF keeps "
             "the waterfall and the essential channels",
    "shared": "shared tier — the Core is loaded but idle; more channels and the "
              "denser pyramid",
    "open": "open tier — the Core is unloaded; most of the card is RF's",
}

HEADROOM_MB = 1024.0
UP_DWELL_S = 30.0
STALE_S = 10.0

_mod: dict = {"tried": False, "atk_gpu": None, "cyclic": None, "why": ""}


def _homes() -> list:
    out = []
    env = os.environ.get("ATK_GPU_HOME")
    if env:
        out.append(Path(env))
    try:
        from atk_diffusion.paths import toolkit_root
        out.append(toolkit_root().parent / "atk_gpu")
    except Exception:                                   # noqa: BLE001
        log.debug("toolkit_root unavailable", exc_info=True)
    return out


def _load():
    if _mod["tried"]:
        return _mod["cyclic"]
    _mod["tried"] = True
    for home in _homes():
        py = home / "python"
        if (py / "atk_gpu" / "__init__.py").exists() and str(py) not in sys.path:
            sys.path.insert(0, str(py))
    try:
        import atk_gpu                                   # noqa: F401
        from atk_gpu import cyclic
    except Exception as exc:                            # noqa: BLE001
        _mod["why"] = f"atk_gpu is not importable here ({exc})"
        log.info("cyclic accumulator stays on the CPU: %s", _mod["why"])
        return None
    ok, why = cyclic.available_cyclic()
    if not ok:
        _mod["why"] = why
        log.info("cyclic accumulator stays on the CPU: %s", why)
        return None
    _mod["atk_gpu"], _mod["cyclic"] = sys.modules["atk_gpu"], cyclic
    return cyclic


def card_status() -> tuple:
    """(True, "") when atk_gpu with the ABI-4 cyclic kernels answers, else
    (False, the reason in a sentence). Never raises."""
    try:
        return (True, "") if _load() is not None else (False, _mod["why"])
    except Exception as exc:                            # noqa: BLE001
        log.warning("card status check failed", exc_info=True)
        return False, f"the card check failed: {exc}"


# ---------------------------------------------------------------------------
# Tiers
# ---------------------------------------------------------------------------
def read_tier(path=None, now: float | None = None) -> dict:
    """The tier ATK wrote, or "floor" when there is none / it is stale."""
    path = path or os.environ.get("ATK_RF_GPU_TIER_FILE")
    now = time.time() if now is None else now
    if path:
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            tier = str(d.get("tier", "floor"))
            if tier in TIERS and now - float(d.get("t", 0)) <= STALE_S:
                return {"tier": tier, "why": str(d.get("why", "")),
                        "t": float(d.get("t", now))}
            why = "ATK's tier file is stale" if tier in TIERS else "unknown tier"
        except FileNotFoundError:
            why = "no tier file from ATK yet"
        except Exception:                               # noqa: BLE001
            log.warning("tier file %s unreadable", path, exc_info=True)
            why = "ATK's tier file is unreadable"
    else:
        why = "the toolkit is running without ATK"
    return {"tier": "floor", "why": why + " — assuming the floor tier (the "
            "Cognitive Core always wins)", "t": now}


def tier_budget_mb(tier: str, free_mb: float | None = None) -> float:
    b = TIER_BUDGET_MB.get(tier, 0.0)
    if free_mb is not None:
        b = min(b, max(0.0, float(free_mb) - HEADROOM_MB))
    return b


class TierWatch:
    """Polls the tier; says when to step down (at once) or up (after a
    dwell). Pure bookkeeping, tested without a card."""

    def __init__(self, path=None, poll_s: float = 1.0, up_dwell_s: float = UP_DWELL_S):
        self.path = path
        self.poll_s = float(poll_s)
        self.up_dwell_s = float(up_dwell_s)
        self.tier = "floor"
        self.why = ""
        self._last_poll = -1e18
        self._higher_since = None

    def poll(self, now: float | None = None) -> str:
        """Returns "down", "up" or "" (no move)."""
        now = time.time() if now is None else now
        if now - self._last_poll < self.poll_s:
            return ""
        self._last_poll = now
        t = read_tier(self.path, now)
        new = t["tier"]
        rank = TIERS.index
        if rank(new) < rank(self.tier):
            log.info("RF GPU tier DOWN %s -> %s: %s", self.tier, new, t["why"])
            self.tier, self.why, self._higher_since = new, t["why"], None
            return "down"
        if rank(new) > rank(self.tier):
            if self._higher_since is None:
                self._higher_since = now
            if now - self._higher_since >= self.up_dwell_s:
                log.info("RF GPU tier UP %s -> %s after %.0f s: %s", self.tier,
                         new, now - self._higher_since, t["why"])
                self.tier, self.why, self._higher_since = new, t["why"], None
                return "up"
            return ""
        self._higher_since = None
        self.why = t["why"]
        return ""


# ---------------------------------------------------------------------------
# The accumulator with its sums on the card
# ---------------------------------------------------------------------------
def _card_args(stats: _acc.SegmentStats) -> dict:
    """Windows [L, n] (zero beyond n−d), scale [P, L], and the median span —
    refused, in words, when the geometry cannot run on the card."""
    n = stats.n
    if n & (n - 1):
        raise ValueError(f"the card needs a power-of-two segment; {n} is not")
    span = stats._span
    if span & (span - 1) or stats._nb * span != n or not 8 <= span <= 1024:
        raise ValueError(f"the card needs a power-of-two median span dividing "
                         f"the segment; this geometry gives {span}")
    w = np.zeros((len(stats.lags), n), np.float32)
    for i, d in enumerate(stats.lags):
        w[i, : n - d] = stats._win[d]
    scale = np.asarray(stats._scale, np.float32).reshape(stats.P, len(stats.lags))
    return {"windows": w, "scale": scale, "span": int(span)}


def _ctx(budget_mb: float):
    mod = _mod["atk_gpu"]
    return mod.Context(int(os.environ.get("ATK_GPU_DEVICE", "0")), float(budget_mb))


class CardAccumulator(_acc.CyclicAccumulator):
    """`CyclicAccumulator` with its sums in VRAM. A view on one level of a
    `atk_gpu.cyclic.CyclicSpectra` handle (its own, or a pyramid's)."""

    def __init__(self, fs, geometry=None, mode="cumulative", tau_s=4.0,
                 channels=1, pfa=1e-3, ctx=None, handle=None, level=0,
                 budget_mb: float = 1536.0):
        self._handle = handle
        self._level = int(level)
        self._own = handle is None
        self._ctx = ctx
        self._budget_mb = float(budget_mb)
        super().__init__(fs, geometry, mode, tau_s, channels, pfa)
        if self._own:
            cyc = _load()
            if cyc is None:
                raise RuntimeError(_mod["why"])
            a = _card_args(self.stats)
            self._ctx = self._ctx or _ctx(self._budget_mb)
            self._handle = cyc.CyclicSpectra(self.C, self.stats.n, self.stats.lags,
                                             self.stats.P == 2, a["span"],
                                             a["windows"], a["scale"], 1, self._ctx)

    def reset(self, why: str = "") -> None:
        self._W = 0.0
        self._W2 = 0.0
        self.segments = 0
        self._pending = np.zeros((self.C, 0), np.complex64)
        self._S = None                               # the sums live on the card
        h = getattr(self, "_handle", None)
        if h is not None and getattr(self, "_own", False):
            h.reset()
        if why:
            log.info("card accumulator reset: %s", why)

    def _decay(self) -> float:
        if self.mode == "exponential":
            return math.exp(-self.stats.seconds / max(self.tau_s, 1e-9))
        return 1.0

    def note_segment(self, weight: float = 1.0) -> None:
        """Host bookkeeping for a segment the card has already added."""
        keep = self._decay()
        self._W = self._W * keep + weight
        self._W2 = self._W2 * keep * keep + weight * weight
        self.segments += 1

    def _card_segment(self, seg) -> None:
        self._handle.segment(seg, [1.0], [self._decay()])
        self.note_segment(1.0)

    def push(self, iq) -> int:
        x = np.atleast_2d(np.asarray(iq)).astype(np.complex64, copy=False)
        if self.mode == "per_burst":
            raise ValueError("per-burst mode is fed with push_burst()")
        buf = np.concatenate([self._pending, x], axis=1) if self._pending.size else x
        n = self.stats.n
        k = buf.shape[1] // n
        for i in range(k):
            self._card_segment(buf[:, i * n:(i + 1) * n])
        self._pending = buf[:, k * n:].copy()
        return k

    def push_burst(self, burst) -> None:
        x = np.atleast_2d(np.asarray(burst)).astype(np.complex64, copy=False)
        n = self.stats.n
        if x.shape[1] < 64:
            return
        seg = np.zeros((x.shape[0], n), np.complex64)
        m = min(n, x.shape[1])
        o = (n - m) // 2
        seg[:, o:o + m] = x[:, :m]
        self._card_segment(seg)

    def _reduced(self) -> tuple:
        best, lag, lag0 = self._handle.read_best(self._level, 1.0 / self._W)
        return best.astype(np.float64), lag, lag0.astype(np.float64)

    def sums(self) -> np.ndarray:
        return self._handle.read_sum(self._level)

    def close(self) -> None:
        if self._own and self._handle is not None:
            self._handle.close()
            self._handle = None


class CardPyramid:
    """`accumulate.Pyramid` on the card: one handle, one segment upload,
    every level updated in the same kernel."""

    engine = "gpu"

    def __init__(self, fs, levels_s=_acc.PYRAMID_LEVELS_S, geometry=None,
                 channels=1, pfa=1e-3, budget_mb: float = 1536.0, ctx=None):
        cyc = _load()
        if cyc is None:
            raise RuntimeError(_mod["why"])
        self.fs = float(fs)
        self.levels = tuple(float(v) for v in levels_s)
        g = geometry or _acc.AccumulatorGeometry()
        if geometry is None:
            g.segment = _acc.pyramid_segment(self.fs, min(self.levels))
        self.g = g
        self.C = int(channels)
        self.stats = _acc.SegmentStats(self.fs, g)
        a = _card_args(self.stats)
        need = cyc.bytes_needed(self.C, self.stats.n, len(self.stats.lags),
                                self.stats.P == 2, a["span"], len(self.levels))
        if need > budget_mb * 1048576:
            raise MemoryError(f"{self.C} channels with {len(self.levels)} levels need "
                              f"{need / 1048576:,.0f} MB; the tier allows "
                              f"{budget_mb:,.0f} MB")
        self._ctx = ctx or _ctx(budget_mb)
        self.handle = cyc.CyclicSpectra(self.C, self.stats.n, self.stats.lags,
                                        self.stats.P == 2, a["span"], a["windows"],
                                        a["scale"], len(self.levels), self._ctx)
        self.acc = {lv: CardAccumulator(self.fs, g, "exponential", lv, self.C, pfa,
                                        self._ctx, self.handle, i)
                    for i, lv in enumerate(self.levels)}
        self._pending = np.zeros((self.C, 0), np.complex64)
        self.vram_mb = need / 1048576

    def push(self, iq) -> int:
        x = np.atleast_2d(np.asarray(iq)).astype(np.complex64, copy=False)
        buf = np.concatenate([self._pending, x], axis=1) if self._pending.size else x
        n = self.stats.n
        k = buf.shape[1] // n
        decays = [a._decay() for a in self.acc.values()]
        for i in range(k):
            self.handle.segment(buf[:, i * n:(i + 1) * n], [1.0] * len(decays), decays)
            for a in self.acc.values():
                a.note_segment(1.0)
        self._pending = buf[:, k * n:].copy()
        return k

    def can_feed(self) -> bool:
        """True when the library has ABI 5's PFB feed (atkgpu_cyc_feed_pfb)."""
        try:
            return bool(self.handle.can_feed())
        except Exception:                               # noqa: BLE001
            log.debug("can_feed check failed", exc_info=True)
            return False

    def feed_pfb(self, pfb, chan_map) -> int:
        """ABI 5: atk_gpu.Pfb's last block straight into every level, the
        channels never leaving the card (chan_map[c] = element·nchan + bin).
        Returns the segments run; the host bookkeeping follows each one."""
        decays = [a._decay() for a in self.acc.values()]
        k = self.handle.feed_pfb(pfb, chan_map, [1.0] * len(decays), decays)
        for _ in range(k):
            for a in self.acc.values():
                a.note_segment(1.0)
        return k

    def waiting(self) -> np.ndarray:
        """Samples not yet a whole segment: the host's, then the feed ring's."""
        parts = [self._pending] if self._pending.size else []
        try:
            ring = self.handle.feed_read() if self.can_feed() else None
        except Exception:                               # noqa: BLE001
            log.warning("could not read the feed ring back", exc_info=True)
            ring = None
        if ring is not None and ring.size:
            parts.append(ring)
        return np.concatenate(parts, axis=1) if parts else np.zeros((self.C, 0), np.complex64)

    def state(self) -> dict:
        return {lv: a.state() for lv, a in self.acc.items()}

    def rows(self) -> dict:
        return {lv: a.display_row() for lv, a in self.acc.items()}

    def reset(self, why: str = "") -> None:
        self.handle.reset()
        if self.can_feed():
            self.handle.feed_reset()
        for a in self.acc.values():
            a.reset(why)
        self._pending = np.zeros((self.C, 0), np.complex64)

    def close(self) -> None:
        try:
            self.handle.close()
        except Exception:                               # noqa: BLE001
            log.warning("card pyramid close failed", exc_info=True)


def to_cpu(card: CardPyramid) -> _acc.Pyramid:
    """Move a running card pyramid to the CPU, keeping every level's sums,
    weights and segment count; the card handle is closed."""
    cpu = _acc.Pyramid(card.fs, card.levels, card.g, card.C)
    for lv, a in card.acc.items():
        b = cpu.acc[lv]
        b._S = a.sums().astype(np.float64)
        b._W, b._W2, b.segments = a._W, a._W2, a.segments
    cpu._pending = card.waiting().copy()             # the host's and the feed ring's
    card.close()
    cpu.engine = "cpu"
    return cpu


def to_card(cpu: _acc.Pyramid, budget_mb: float, pfa: float = 1e-3) -> CardPyramid:
    """Move a running CPU pyramid onto the card (raises if it does not fit)."""
    card = CardPyramid(cpu.fs, cpu.levels, cpu.g, cpu.C, pfa, budget_mb)
    for i, (lv, b) in enumerate(cpu.acc.items()):
        card.handle.set_sum(i, b._S)
        a = card.acc[lv]
        a._W, a._W2, a.segments = b._W, b._W2, b.segments
    card._pending = cpu._pending.copy()
    return card


def make_pyramid(fs, levels_s=_acc.PYRAMID_LEVELS_S, geometry=None, channels=1,
                 pfa=1e-3, engine: str = "auto", tier: str = "floor",
                 free_mb: float | None = None):
    """(pyramid, engine_words): the card when it answers, the tier gives RF
    room, and the handle fits; otherwise the CPU — and the words say why."""
    if engine == "cpu" or tier == "cpu":
        p = _acc.Pyramid(fs, levels_s, geometry, channels, pfa)
        p.engine = "cpu"
        return p, ("CPU (numpy) — " + ("asked for" if engine == "cpu"
                                       else TIER_WORDS["cpu"]))
    ok, why = card_status()
    if ok:
        budget = tier_budget_mb(tier, free_mb)
        try:
            p = CardPyramid(fs, levels_s, geometry, channels, pfa, budget)
            return p, (f"GPU (atk_gpu) — {TIER_WORDS.get(tier, tier)}; "
                       f"{p.vram_mb:,.0f} MB of a {budget:,.0f} MB allowance")
        except Exception as exc:                        # noqa: BLE001
            log.warning("the card would not take the pyramid", exc_info=True)
            why = str(exc)
    p = _acc.Pyramid(fs, levels_s, geometry, channels, pfa)
    p.engine = "cpu"
    return p, f"CPU (numpy) — {why}"


# ---------------------------------------------------------------------------
# The referee's pinned outputs (atk_gpu/tests/data/cyc_referee.npz)
# ---------------------------------------------------------------------------
def referee_data(n: int = 512, channels: int = 2, seed: int = 31) -> dict:
    """Inputs and the numpy outputs atk_gpu's kernel must reproduce: two
    segments of `channels` channels (noise, plus a BPSK with a carrier in
    channel 1), the windows and scale, each segment's normalised spectra,
    and two accumulator levels after both segments (weights 1; decays 1 and
    0.5) with their best-lag reduction."""
    g = _acc.AccumulatorGeometry(segment=n, span=64)
    st = _acc.SegmentStats(48_000.0, g)
    a = _card_args(st)
    rng = np.random.default_rng(seed)
    segs = []
    for _ in range(2):
        z = ((rng.standard_normal((channels, n)) + 1j * rng.standard_normal((channels, n)))
             / math.sqrt(2.0))
        sym = rng.choice([-1.0, 1.0], n // 8 + 1)
        bpsk = np.repeat(sym, 8)[:n] * np.exp(2j * np.pi * 3000.0 * np.arange(n) / 48_000.0)
        z[min(1, channels - 1)] += 0.7 * bpsk
        segs.append(z.astype(np.complex64))
    stats = np.stack([st.compute(s) for s in segs])            # [2, C, P, L, n]
    decays = np.array([1.0, 0.5])
    S = np.zeros((2,) + stats.shape[1:])
    W = np.zeros(2)
    for s in stats:
        for k in range(2):
            S[k] = decays[k] * S[k] + s
            W[k] = decays[k] * W[k] + 1.0
    best, lag, lag0 = [], [], []
    for k in range(2):
        m = S[k] / W[k]
        bl = np.argmax(m, axis=2)
        best.append(np.take_along_axis(m, bl[:, :, None, :], axis=2)[:, :, 0])
        lag.append(bl)
        lag0.append(m[:, :, 0, :])
    return {"segments": np.stack(segs), "lags": np.asarray(st.lags, np.int32),
            "conj": np.int32(1), "span": np.int32(a["span"]), "windows": a["windows"],
            "scale": a["scale"], "stats": stats.astype(np.float32), "decays": decays,
            "sums": S, "W": W, "best": np.stack(best).astype(np.float32),
            "best_lag": np.stack(lag).astype(np.int32),
            "lag0": np.stack(lag0).astype(np.float32)}


def write_referee(path) -> Path:
    """Write the pinned referee file atk_gpu's test reads."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **referee_data())
    log.info("cyclic referee written: %s", path)
    return path


# ---------------------------------------------------------------------------
# The FAM referee's pinned outputs (atk_gpu/tests/data/fam_referee.npz, ABI 5)
# ---------------------------------------------------------------------------
def fam_referee_data(n: int = 6000, fs: float = 48_000.0, np_: int = 32, hop: int = 8,
                     seed: int = 41) -> dict:
    """A BPSK (2.4 kBd, a 3 kHz carrier) in noise, and the numpy FAM surface
    of it the card must reproduce: |S| non-conjugate, and the conjugate
    coherence — atk_diffusion.cyclo.scf.fam with the window it uses."""
    from atk_diffusion.cyclo import scf as _scf
    rng = np.random.default_rng(seed)
    sps = int(round(fs / 2_400.0))
    sym = rng.choice([-1.0, 1.0], n // sps + 2)
    s = np.repeat(sym, sps)[:n] * np.exp(2j * np.pi * 3_000.0 * np.arange(n) / fs)
    x = (0.7 * s + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)
    out = {"x": x, "fs": fs, "np": np_, "hop": hop, "window": _scf.window("hamming", np_).astype(np.float32)}
    for key, conj, norm in (("plain", False, False), ("conj_norm", True, True)):
        sf = _scf.fam(x, fs, channel_fft=np_, hop=hop, conj=conj, normalized=norm)
        out[key] = sf.magnitude.astype(np.float64)
        out["p"] = int(sf.extra["p"])
        out["a_max"] = float(fs)
    return out


def write_fam_referee(path) -> Path:
    d = fam_referee_data()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in d.items()})
    return p
