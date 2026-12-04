# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The long buffer — a disk-backed IQ ring (ATK multi-waterfall plan, M2).

`cyclo.escalate.IqBuffer` keeps the last 2–10 s of wideband IQ in RAM
(verified: complex64, refuses above 2 GiB). That is enough to re-examine a
burst, not enough to dwell backwards: a candidate seen now should be
re-examinable over the PAST MINUTES. `DiskIqBuffer` is the same ring — the
same `push` / `window` / `get` / `span` / `notes`, the same contiguity rules
(a gap, an overlap or a retune restarts it, in words) — with its samples in a
memory-mapped file under the receiver profile:

    rf_data\\profiles\\<profile>\\ring\\wideband_<channels>ch.c64

never C:\\ or a user profile (Bill's rule; `ring_path`). The size comes from
settings (`seconds`), with a STATED maximum (`DISK_RING_MAX_BYTES`, 64 GiB
by default — about 58 minutes at 2.4 MS/s) and a free-space check that
refuses, in words, to leave less than `MIN_FREE_BYTES` on the drive.

The ring holds one run of one receiver: it is not a recording (a restart
starts it empty; the dwell page records SigMF separately, M5).

COST, stated: writing is a memcpy into the page cache, about 19 MB a second
at 2.4 MS/s; reading a window of minutes reads that many bytes from disk.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from pathlib import Path

import numpy as np

from atk_diffusion.cyclo.escalate import IqBuffer

log = logging.getLogger(__name__)

#: The largest ring this module will create unless the caller raises it
#: deliberately (64 GiB ≈ 58 min at 2.4 MS/s, ≈ 7 min at 20 MS/s).
DISK_RING_MAX_BYTES = 64 << 30

#: Never leave less than this free on the ring's drive.
MIN_FREE_BYTES = 10 << 30


def ring_path(rf, profile: str, channels: int = 1) -> Path:
    """Where a profile's ring lives (under rf_data)."""
    return Path(rf.profile_dir(profile)) / "ring" / f"wideband_{int(channels)}ch.c64"


def ring_words(seconds: float, fs: float, channels: int = 1) -> str:
    b = seconds * fs * 8 * channels
    return (f"{seconds / 60.0:,.1f} min at {fs / 1e6:,.3f} MS/s × {channels} "
            f"channel(s) = {b / 2 ** 30:,.1f} GiB on disk")


class DiskIqBuffer(IqBuffer):
    """`IqBuffer` with its samples in a memory-mapped file."""

    def __init__(self, path, seconds: float, fs: float, channels: int = 1,
                 max_bytes: int = DISK_RING_MAX_BYTES,
                 min_free_bytes: int = MIN_FREE_BYTES,
                 epoch: float | None = None):
        try:
            fs = float(fs)
            seconds = float(seconds)
            channels = int(channels)
        except (TypeError, ValueError):
            raise ValueError("a ring is a number of seconds at a sample rate "
                             "for a number of channels") from None
        if not (fs > 0 and seconds > 0 and math.isfinite(fs)
                and math.isfinite(seconds)) or channels < 1:
            raise ValueError("a ring needs a positive length, sample rate and "
                             "channel count")
        n = int(round(seconds * fs))
        need = n * 8 * channels
        if need > int(max_bytes):
            raise ValueError(
                f"{ring_words(seconds, fs, channels)} — over the stated "
                f"maximum of {max_bytes / 2 ** 30:,.1f} GiB. Shorten the ring "
                "in settings or raise the maximum deliberately.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        have = path.stat().st_size if path.exists() else 0
        free = shutil.disk_usage(path.parent).free
        if need - have > free - int(min_free_bytes):
            raise ValueError(
                f"{ring_words(seconds, fs, channels)} would leave less than "
                f"{min_free_bytes / 2 ** 30:,.0f} GiB free on that drive "
                f"({free / 2 ** 30:,.1f} GiB free now). Shorten the ring.")
        self.fs = fs
        self.capacity = n
        self.channels = channels
        self.path = path
        try:
            self._buf = np.memmap(path, dtype=np.complex64,
                                  mode=("r+" if have == need else "w+"),
                                  shape=(channels, n))
        except Exception:
            log.error("could not map the ring file %s", path, exc_info=True)
            raise
        self._write = 0
        self._held = 0
        self._t_end = None
        self.center_hz = None
        self.epoch = epoch
        self.notes = []
        side = path.with_suffix(".json")
        try:
            side.write_text(json.dumps({
                "fs": fs, "seconds": seconds, "channels": channels,
                "bytes": need, "note": "a ring, not a recording: it starts "
                "empty on every run"}, indent=1), encoding="utf-8")
        except OSError:
            log.warning("could not write the ring's sidecar %s", side,
                        exc_info=True)
        log.info("disk ring ready: %s (%s)", path,
                 ring_words(seconds, fs, channels))

    @property
    def nbytes(self) -> int:
        return int(self.capacity * 8 * self.channels)

    def flush(self) -> None:
        try:
            self._buf.flush()
        except Exception:
            log.warning("ring flush failed", exc_info=True)

    def close(self) -> None:
        self.flush()
        try:
            mm = getattr(self._buf, "_mmap", None)
            if mm is not None:
                mm.close()
        except Exception:
            log.warning("ring close failed", exc_info=True)
        self._buf = np.zeros((self.channels, 0), np.complex64)
        self.capacity = 0
        self._held = 0
