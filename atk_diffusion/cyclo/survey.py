# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The all-channel survey — every channel of the span always dwelling
(ATK multi-waterfall plan, MG).

Bill, 2026-12-03: *"More than one channel for cyclostationary detection."*

One wideband stream, cut by a polyphase channelizer into half-overlapped
narrow channels (12.5 kHz wide, 6.25 kHz apart by default: ~345 channels of a
2.4 MS/s span's usable 90 %), every channel with its own calming cyclic
accumulator at every level of the integration pyramid. Within the span every
channel is always dwelling: any channel's accumulated picture can be read at
any time, without retuning.

    sv = Survey(fs, center_hz, channel_hz=12_500, tier_file=…)
    sv.push(iq)                       # any block length; the channelizer streams
    sv.candidates(level=16.0)         # what clears the false-alarm line, where
    sv.rows(level)                    # one display row per channel
    sv.status()                       # engine, tier, load, how far behind

THE ENGINE. The pyramid runs on the card (atk_gpu ABI 4, `cyclo.gpu`) when it
answers and the tier allows; on the CPU otherwise. When ATK's tier drops
(the Cognitive Core needs the card) the survey moves its running sums to the
CPU AT ONCE — nothing integrated is lost — and moves back up only after the
tier has held for 30 s (`cyclo.gpu.TierWatch`).

THE CHANNELIZER is Bill's polyphase filterbank (atkdsp §28b, atk_gpu §28b),
through `cyclo.pfb.ChannelBank`: two element streams on one block clock give
the half-overlapped grid, on the card beside the pyramid when the pyramid is
there, else in C (atkdsp), else the numpy twin — and it moves with the
pyramid, seamlessly, when the tier does (2026-12-04, Bill: *"Can we use the
channelizer I already have built?"*). `channelizer="wola"` keeps the first
build's streamed `proposer.channelise` (`StreamChannelizer`, still used by
the Dwell and the hop survey, whose channels are narrower than their
spacing).

KEEPING UP. `status()` reports the load (processing time / signal time) and
the backlog in seconds. The survey never drops samples on its own: the
process that feeds it (the Dwell page's worker, M5) decides, and says so.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from atk_diffusion.cyclo import accumulate as _acc
from atk_diffusion.cyclo import gpu as _gpu
from atk_diffusion.cyclo import pfb as _pfb
from atk_diffusion.cyclo.proposer import USABLE, _firwin, probe_decimation

log = logging.getLogger(__name__)

DEFAULT_LEVELS_S = (0.25, 1.0, 4.0, 16.0)


class StreamChannelizer:
    """`proposer.channelise` made streaming: the same Kaiser prototype, the
    same weighted overlap-add, every channel's phase referenced to the
    stream's first sample (so the conjugate products never see a seam at a
    block boundary). Push any block length; get [C, n_out] for each."""

    def __init__(self, fs: float, spacing_hz: float, width_hz: float, decim: int,
                 usable: float = USABLE, taps_per_phase: int = 8, chunk: int = 2048):
        self.fs = float(fs)
        self.M = max(2, int(round(self.fs / float(spacing_hz))))
        self.D = max(1, int(decim))
        self.T = int(taps_per_phase)
        self.L = self.T * self.M
        trans = max(0.15 * width_hz, 3.5 * self.fs / self.L)
        self.h = _firwin(self.L, 0.5 * width_hz + 0.5 * trans, self.fs,
                         ("kaiser", 8.0)).astype(np.float32)
        ks = np.arange(self.M)
        c_all = np.where(ks < self.M / 2, ks, ks - self.M) * self.fs / self.M
        keep = np.flatnonzero(np.abs(c_all) + 0.5 * width_hz <= usable * self.fs)
        self.keep = keep[np.argsort(c_all[keep])]
        self.centres = c_all[self.keep]
        self.fs_out = self.fs / self.D
        self.q = self.M // math.gcd(self.M, self.D)     # outputs per phase cycle
        self.chunk = int(chunk)
        self._tail = np.zeros(0, np.complex64)
        self.delay_samples = (self.L - 1) / 2.0
        self.out_index = 0

    @property
    def channels(self) -> int:
        return int(self.keep.size)

    def reset(self) -> None:
        self._tail = np.zeros(0, np.complex64)
        self.out_index = 0

    def push(self, x) -> np.ndarray:
        from numpy.lib.stride_tricks import sliding_window_view
        buf = np.concatenate([self._tail, np.asarray(x, np.complex64)])
        if buf.size < self.L:
            self._tail = buf
            return np.zeros((self.channels, 0), np.complex64)
        n_out = (buf.size - self.L) // self.D + 1
        n_out = (n_out // self.q) * self.q               # buf[0] stays ≡ 0 mod M
        if n_out == 0:
            self._tail = buf
            return np.zeros((self.channels, 0), np.complex64)
        view = sliding_window_view(buf[: (n_out - 1) * self.D + self.L], self.L)[::self.D]
        Y = np.empty((self.channels, n_out), np.complex64)
        for s in range(0, n_out, self.chunk):
            e = min(n_out, s + self.chunk)
            seg = view[s:e] * self.h[None, :]
            fold = seg.reshape(e - s, self.T, self.M).sum(axis=1)
            F = np.fft.fft(fold, axis=1)[:, self.keep]
            m = np.arange(s, e, dtype=np.float64)
            ph = np.exp(-2j * np.pi * np.mod(np.outer(m * self.D, self.keep) / self.M, 1.0))
            Y[:, s:e] = (F * ph).T.astype(np.complex64)
        self._tail = buf[n_out * self.D:].copy()
        self.out_index += n_out
        return Y


class Survey:
    """Every channel of the span, always dwelling, at every pyramid level."""

    def __init__(self, fs: float, center_hz: float = 0.0, channel_hz: float = 12_500.0,
                 levels_s=DEFAULT_LEVELS_S, geometry: _acc.AccumulatorGeometry | None = None,
                 engine: str = "auto", tier_file=None, pfa: float = 1e-3,
                 usable: float = USABLE, channelizer: str = "pfb"):
        self.fs = float(fs)
        self.center_hz = float(center_hz)
        self.channel_hz = float(channel_hz)
        self.levels = tuple(float(v) for v in levels_s)
        self.pfa = float(pfa)
        self.engine_pref = engine
        self.watch = _gpu.TierWatch(tier_file)
        self.watch.poll()
        self.channelizer = channelizer
        if channelizer == "wola":
            decim = probe_decimation(self.fs, self.channel_hz)
            self.chz = StreamChannelizer(self.fs, 0.5 * self.channel_hz, self.channel_hz,
                                         decim, usable)
        else:
            card_ok = engine != "cpu" and self.watch.tier != "cpu"
            self.chz = _pfb.ChannelBank(self.fs, self.channel_hz, usable,
                                        engine="auto" if card_ok else "cpu")
        self.fs_c = self.chz.fs_out
        g = geometry or _acc.AccumulatorGeometry()
        if geometry is None:
            g.segment = _acc.pyramid_segment(self.fs_c, min(self.levels))
        self.g = g
        self.pyr, self.engine_words = _gpu.make_pyramid(
            self.fs_c, self.levels, self.g, self.chz.channels, self.pfa,
            engine, self.watch.tier)
        self._bank_follow("start")
        self.signal_s = 0.0
        self.busy_s = 0.0
        self._load = None
        self.moves: list = []
        log.info("survey: %d channels of %.1f kHz at %.0f S/s each, levels %s — %s",
                 self.chz.channels, self.channel_hz / 1e3, self.fs_c, self.levels,
                 self.engine_words)

    # -- the engine moves ------------------------------------------------------
    @property
    def engine(self) -> str:
        return getattr(self.pyr, "engine", "cpu")

    def _resident_ok(self) -> bool:
        """ABI 5: the channelizer and the pyramid both on the card, and the
        library has the feed — the channels then never leave the card."""
        if getattr(self, "_resident_broken", False):
            return False
        chz_ok = getattr(self.chz, "can_stay_on_card", None)
        return (self.engine == "gpu" and callable(chz_ok) and chz_ok()
                and getattr(self.pyr, "can_feed", lambda: False)())

    @property
    def chz_engine(self) -> str:
        return getattr(self.chz, "engine", "numpy (WOLA)")

    def _bank_follow(self, why: str) -> None:
        """Keep the channelizer where the pyramid is: on the card with it,
        off the card (C, else numpy) without it. Never raises."""
        if not isinstance(self.chz, _pfb.ChannelBank):
            return
        try:
            if self.engine == "gpu" and self.chz.engine != "gpu":
                self.chz.move_to("gpu", why)
            elif self.engine != "gpu" and self.chz.engine == "gpu":
                self.chz.move_to("cpu", why)
        except Exception:                               # noqa: BLE001
            log.warning("the channelizer could not follow the pyramid (%s)", why,
                        exc_info=True)

    def _tier_check(self) -> None:
        move = self.watch.poll()
        if move == "down" and self.engine == "gpu":
            budget = _gpu.tier_budget_mb(self.watch.tier)
            if self.watch.tier == "cpu" or budget < getattr(self.pyr, "vram_mb", 0):
                self.pyr = _gpu.to_cpu(self.pyr)
                self.engine_words = f"CPU (numpy) — stepped down: {self.watch.why}"
                self.moves.append((time.time(), "gpu→cpu", self.watch.why))
                log.warning("survey stepped down to the CPU: %s", self.watch.why)
                self._bank_follow("stepped down")
        elif move == "up" and self.engine == "cpu" and self.engine_pref != "cpu":
            ok, why = _gpu.card_status()
            if ok:
                try:
                    self.pyr = _gpu.to_card(self.pyr, _gpu.tier_budget_mb(self.watch.tier),
                                            self.pfa)
                    self.engine_words = (f"GPU (atk_gpu) — back up: "
                                         f"{_gpu.TIER_WORDS[self.watch.tier]}")
                    self.moves.append((time.time(), "cpu→gpu", self.watch.why))
                    self._bank_follow("back up")
                except Exception:                       # noqa: BLE001
                    log.warning("survey could not move back to the card",
                                exc_info=True)

    # -- feeding -------------------------------------------------------------
    def push(self, iq) -> int:
        t = time.perf_counter()
        self._tier_check()
        x = np.asarray(iq, np.complex64).ravel()
        if self._resident_ok():
            k = 0

            def sink(pfb):
                nonlocal k
                k += self.pyr.feed_pfb(pfb, self.chz.chan_map)
            try:
                self.chz.push_resident(x, sink)
            except Exception:                           # noqa: BLE001
                # the block is lost (the PFB's state moved on); the next one
                # takes the round trip — said once, in the log
                log.warning("the on-card PFB feed failed — back to the round trip",
                            exc_info=True)
                self._resident_broken = True
        else:
            Y = self.chz.push(x)
            k = self.pyr.push(Y) if Y.shape[1] else 0
        dt = time.perf_counter() - t
        sig = x.size / self.fs
        self.signal_s += sig
        self.busy_s += dt
        if sig > 0:
            ld = dt / sig
            self._load = ld if self._load is None else 0.8 * self._load + 0.2 * ld
        return k

    def reset(self, why: str = "") -> None:
        self.chz.reset()
        self.pyr.reset(why)
        self.signal_s = self.busy_s = 0.0

    # -- reading -------------------------------------------------------------
    def state(self, level: float | None = None) -> _acc.AccState:
        lv = self.levels[-1] if level is None else float(level)
        return self.pyr.acc[lv].state()

    def rows(self, level: float | None = None) -> np.ndarray:
        lv = self.levels[-1] if level is None else float(level)
        return self.pyr.acc[lv].display_row()

    def candidates(self, level: float | None = None, max_n: int = 32) -> list:
        """What clears each channel's false-alarm line at this level:
        [{channel, centre_hz (absolute), alpha_hz, conj, significance, lag}],
        strongest first. Half-overlapped channels can report one signal
        twice; the stronger is kept when two neighbours agree on α."""
        st = self.state(level)
        out = []
        for c, feats in enumerate(st.features):
            for f in feats:
                out.append(dict(f, channel=c,
                                centre_hz=self.center_hz + float(self.chz.centres[c])))
        out.sort(key=lambda d: -d["significance"])
        kept = []
        for d in out:
            dup = any(abs(k["channel"] - d["channel"]) <= 1 and k["conj"] == d["conj"]
                      and abs(k["alpha_hz"] - d["alpha_hz"]) <= 2 * self.fs_c / self.g.segment
                      for k in kept)
            if not dup:
                kept.append(d)
        return kept[:max_n]

    def status(self) -> dict:
        ld = self._load or 0.0
        behind = max(0.0, self.busy_s - self.signal_s)
        chw = getattr(self.chz, "engine_words", "the WOLA channelizer (numpy)")
        if self._resident_ok():
            chw += " → straight into the accumulator on the card"
        words = (f"{self.chz.channels} channels × {len(self.levels)} levels on "
                 f"{self.engine_words}; channelizer: {chw}; load {ld:.2f}")
        words += (" — keeping up" if ld < 1.0 else
                  f" — BEHIND: {behind:,.1f} s of backlog after {self.signal_s:,.1f} s "
                  "of signal (the card, fewer channels or a narrower span would fix it)")
        return {"engine": self.engine, "channelizer": self.chz_engine,
                "tier": self.watch.tier, "tier_why": self.watch.why,
                "channels": self.chz.channels, "fs_channel": self.fs_c,
                "segment": self.g.segment, "levels": self.levels, "load": ld,
                "behind_s": behind, "signal_s": self.signal_s, "moves": list(self.moves),
                "words": words}
