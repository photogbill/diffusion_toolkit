# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The long buffer ON THE CARD — atk_gpu's raw-sample ring (ABI 5, §33) as
an `IqBuffer`, built for the WORST receiver, not the smallest.

Bill, 2026-12-04: *"I have a BladeRF... So yeah, go ahead and build it"*, and
then: *"never build to the rtlsdr or krakensdr. Build towards the good
stuff."* The design point is an Ettus X410 — 4 channels at 491.52 MS/s, ~7.9
GB/s of SC16 in all — and a Signal Hound SM200C/SM435C's 160 MHz of I/Q over
10GbE; a bladeRF (61.44 MS/s) and a Kraken are then easy.

* One ring per channel, in the radio's own format (SC16: 4 bytes a sample,
  half of complex64), written through a pinned double-buffered stage that
  returns without waiting for the card.
* `channelize(pfb, t0, t1)` runs atk_gpu's PFB over a held stretch of every
  channel at once (`atk_gpu.ring.process_rings`) without the samples leaving
  the card — the hop pattern learned late, the minute before a detection,
  a DF array's covariance.
* The same face as the disk ring (`cyclo.ring.DiskIqBuffer`): `push(x,
  t_end, center_hz)` (x 1-D, or [channels, n]), `window(t0, t1)` (1-D for one
  channel, else [channels, n]), `get`, `span`, `seconds`, `notes`, the same
  restarts on a gap, an overlap or a retune — plus `push_raw(raws, t_end)`
  (the radio's bytes as they come: one buffer, or one per channel).

At the worst case the card holds SECONDS, not minutes (12 GB at 7.9 GB/s is
about 1.5 s); the words from `make_iq_ring` say how long, so nobody is
surprised. `make_iq_ring(...)` decides: the card when atk_gpu has the ring,
the RF tier is "shared" or "open" (the Cognitive Core idle or unloaded — the
ring never takes the floor tier's memory) and the rings fit that tier's
budget; the disk ring otherwise — and the words say which, and why.
"""

from __future__ import annotations

import logging
import math

import numpy as np

log = logging.getLogger(__name__)

#: bytes per sample by atk_gpu format name
BPS = {"cu8": 2, "ci8": 2, "ci16": 4, "ci16q11": 4, "cf32": 8}
#: the ring's share of the tier's budget (the pyramid and the models need the rest)
RING_SHARE = 0.6


def _to_raw(x: np.ndarray, fmt: str) -> np.ndarray:
    """complex64 → the ring's raw format (the inverse of atk_gpu's unpack)."""
    x = np.asarray(x, np.complex64).ravel()
    if fmt == "cf32":
        return x.view(np.float32)
    iq = np.empty(2 * x.size, np.float32)
    iq[0::2], iq[1::2] = x.real, x.imag
    if fmt == "ci16q11":
        return np.clip(np.round(iq * 2048.0), -32768, 32767).astype(np.int16)
    if fmt == "ci16":
        return np.clip(np.round(iq * 32768.0), -32768, 32767).astype(np.int16)
    if fmt == "ci8":
        return np.clip(np.round(iq * 128.0), -128, 127).astype(np.int8)
    if fmt == "cu8":
        return np.clip(np.round(iq * 127.5 + 127.5), 0, 255).astype(np.uint8)
    raise ValueError(f"unknown ring format {fmt!r}")


def _bytes(r) -> np.ndarray:
    return np.frombuffer(r, np.uint8) if not isinstance(r, np.ndarray) else np.ascontiguousarray(r).view(np.uint8).ravel()


class VramIqBuffer:
    """`IqBuffer` with its samples in VRAM, one ring per channel, in the
    radio's own format."""

    def __init__(self, seconds: float, fs: float, fmt: str = "ci16q11", ctx=None, channels: int = 1,
                 ring_factory=None, rings_processor=None, epoch: float | None = None):
        fs, seconds, channels = float(fs), float(seconds), int(channels)
        if not (fs > 0 and seconds > 0 and math.isfinite(fs) and math.isfinite(seconds)) or channels < 1:
            raise ValueError("a ring needs a positive length, sample rate and channel count")
        if fmt not in BPS:
            raise ValueError(f"a ring's format is one of {', '.join(BPS)}")
        self.fs, self.fmt, self.channels = fs, fmt, channels
        self.capacity = int(round(seconds * fs))
        if ring_factory is None or rings_processor is None:
            from atk_diffusion.cyclo import gpu as _gpu
            _gpu._load()
            from atk_gpu import ring as _r                  # noqa: PLC0415
            ring_factory = ring_factory or (lambda cap, f: _r.Ring(cap, f, ctx))
            rings_processor = rings_processor or _r.process_rings
        self._process_rings = rings_processor
        self._rings = []
        try:
            for _ in range(channels):
                self._rings.append(ring_factory(self.capacity, fmt))
        except Exception:
            log.warning("VRAM ring: creating %d rings failed", channels, exc_info=True)
            self.close()
            raise
        self._t_end = None
        self.center_hz = None
        self.epoch = epoch
        self.notes: list = []
        log.info("VRAM ring ready: %.2f s at %.3f MS/s × %d channel(s), %s (%.0f MB on the card)", seconds,
                 fs / 1e6, channels, fmt, self.nbytes / 1048576)

    # -- state -------------------------------------------------------------------
    @property
    def nbytes(self) -> int:
        return int(self.capacity * BPS[self.fmt] * self.channels)

    def _held(self) -> int:
        a, b = self._rings[0].span()
        return max(0, b - a)

    @property
    def seconds(self) -> float:
        return self._held() / self.fs

    @property
    def capacity_seconds(self) -> float:
        return self.capacity / self.fs

    def span(self) -> tuple:
        if self._t_end is None or self._held() == 0:
            return None, None
        return self._t_end - self._held() / self.fs, self._t_end

    def clear(self, why: str = "") -> None:
        for r in self._rings:
            r.reset()
        self._t_end = None
        if why:
            self.notes.append(why)

    # -- writing -----------------------------------------------------------------
    def _continuity(self, n: int, t_end: float, center_hz) -> None:
        start = float(t_end) - n / self.fs
        if center_hz is not None:
            if self.center_hz is not None and abs(float(center_hz) - self.center_hz) > 0.5:
                self.clear(f"retuned from {self.center_hz:,.0f} Hz to {float(center_hz):,.0f} Hz — the "
                           "ring restarted (a ring holds one tuning)")
            self.center_hz = float(center_hz)
        if self._t_end is not None:
            jump = start - self._t_end
            if abs(jump) > 0.5 / self.fs + 1e-6:
                what = "a gap" if jump > 0 else "an overlap"
                self.clear(f"{what} of {abs(jump) * 1e3:,.3f} ms in the stream at t = {start:.6f} s — "
                           "the ring restarted (integrating across it would mix two stretches of time)")

    def push_raw(self, raws, t_end: float, center_hz: float | None = None) -> None:
        """The radio's bytes as they come (the ring's format), ending at
        t_end: one buffer for a one-channel ring, else one per channel."""
        if self.channels == 1 and not isinstance(raws, (list, tuple)):
            raws = [raws]
        if len(raws) != self.channels:
            raise ValueError(f"this ring holds {self.channels} channel(s); {len(raws)} buffer(s) given")
        bufs = [_bytes(r) for r in raws]
        bps = BPS[self.fmt]
        n = min(b.size for b in bufs) // bps
        if any(b.size // bps != n for b in bufs):
            raise ValueError("the channels' buffers must hold the same number of samples")
        if n == 0:
            return
        self._continuity(n, t_end, center_hz)
        for r, b in zip(self._rings, bufs):
            r.write(b[: n * bps])
        self._t_end = float(t_end)

    def push(self, x, t_end: float, center_hz: float | None = None) -> None:
        x = np.asarray(x)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[0] != self.channels:
            raise ValueError(f"this ring holds {self.channels} channel(s); the block has shape {x.shape}")
        if x.shape[1] == 0:
            return
        self._continuity(x.shape[1], t_end, center_hz)
        for r, row in zip(self._rings, x):
            r.write(_to_raw(row, self.fmt))
        self._t_end = float(t_end)

    # -- reading -----------------------------------------------------------------
    def _index(self, t0, t1) -> tuple:
        a, b = self.span()
        if a is None:
            return None, 0, None, None
        lo = a if t0 is None else max(a, float(t0))
        hi = b if t1 is None else min(b, float(t1))
        if hi <= lo:
            return None, 0, None, lo
        oldest, newest = self._rings[0].span()
        i0 = oldest + int(round((lo - a) * self.fs))
        i1 = min(newest, oldest + int(round((hi - a) * self.fs)))
        return i0, i1 - i0, a + (i0 - oldest) / self.fs, lo

    def window(self, t0: float | None = None, t1: float | None = None) -> tuple:
        i0, n, ts, lo = self._index(t0, t1)
        if i0 is None or n <= 0:
            empty = np.zeros((self.channels, 0), np.complex64)
            return (empty[0] if self.channels == 1 else empty), lo
        out = np.stack([r.read(i0, n) for r in self._rings])
        return (out[0] if self.channels == 1 else out), ts

    def get(self, t0: float | None = None, t1: float | None = None) -> np.ndarray:
        return self.window(t0, t1)[0]

    def channelize(self, pfb, t0: float | None = None, t1: float | None = None, download: bool = True):
        """atk_gpu.Pfb fed the held stretch [t0, t1) of every channel straight
        from the rings (in the PFB's max_n pieces); the samples never leave the
        card. ([channels, nchan, m] — [nchan, m] for one channel — or the hops
        made with download=False, and the start time)."""
        i0, n, ts, _lo = self._index(t0, t1)
        if i0 is None or n <= 0:
            empty = np.zeros((self.channels, pfb.nchan, 0), np.complex64)
            return ((empty[0] if self.channels == 1 else empty) if download else 0), None
        step = int(getattr(pfb, "max_n", n))
        parts, hops = [], 0
        for s in range(0, n, step):
            r = self._process_rings(pfb, self._rings, i0 + s, min(step, n - s), download)
            if download:
                parts.append(r)
            else:
                hops += int(r)
        if not download:
            return hops, ts
        y = np.concatenate(parts, axis=2)
        return (y[0] if self.channels == 1 else y), ts

    def close(self) -> None:
        for r in self._rings:
            try:
                r.close()
            except Exception:                               # noqa: BLE001
                log.warning("VRAM ring close failed", exc_info=True)
        self._rings = []


def make_iq_ring(seconds: float, fs: float, fmt: str = "ci16q11", rf=None, profile: str = "",
                 channels: int = 1, prefer: str = "auto", tier_file=None) -> tuple:
    """(buffer, words): the VRAM rings when atk_gpu has them, the RF tier is
    shared or open, and they fit that tier's budget (its RING_SHARE of it);
    else the disk ring under rf_data\\<profile>\\ring (needs rf and profile)."""
    why = ""
    if prefer != "disk":
        try:
            from atk_diffusion.cyclo import gpu as _gpu
            _gpu._load()
            from atk_gpu import ring as _r                  # noqa: PLC0415
            ok, why = _r.available_ring()
            tier = _gpu.read_tier(tier_file)["tier"]
            if ok and (tier in ("shared", "open") or prefer == "gpu"):
                budget = _gpu.tier_budget_mb(tier if tier != "cpu" else "floor") * RING_SHARE
                need = channels * _r.bytes_needed(int(seconds * fs), fmt) / 1048576
                if need <= budget:
                    buf = VramIqBuffer(seconds, fs, fmt, _gpu._ctx(budget), channels)
                    return buf, (f"the ring is on the card: {seconds:,.2f} s at {fs / 1e6:,.2f} MS/s × {channels} "
                                 f"channel(s) in {fmt} ({need:,.0f} MB of the {tier} tier's {budget:,.0f} MB)")
                why = (f"{seconds:,.2f} s at {fs / 1e6:,.2f} MS/s × {channels} channel(s) needs {need:,.0f} MB; "
                       f"the {tier} tier allows the ring {budget:,.0f} MB")
            elif ok:
                why = f"the RF tier is {tier} — the Cognitive Core has the card; the ring stays on disk"
        except Exception as exc:                            # noqa: BLE001
            log.info("VRAM ring unavailable", exc_info=True)
            why = str(exc)
    if rf is None or not profile:
        raise RuntimeError(f"no VRAM ring ({why}) and no rf_data profile for a disk ring")
    from atk_diffusion.cyclo import ring as R
    buf = R.DiskIqBuffer(R.ring_path(rf, profile, channels), seconds, fs, channels,
                         min_free_bytes=R.MIN_FREE_BYTES)
    return buf, f"the ring is on disk ({R.ring_words(seconds, fs, channels)}) — {why}"
