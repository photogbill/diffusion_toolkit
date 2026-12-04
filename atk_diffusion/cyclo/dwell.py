# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The dwell receiver's worker — park one receiver, watch it calm
(ATK multi-waterfall plan, M5).

Bill, 2026-12-03: *"One collects, can be wideband. But when the operator
wants a cyclostationary survey of a frequency, the 2nd SDR can stay on there
for as long as the operator wants."*

This runs in its OWN PROCESS (ATK's Dwell page starts it with
`atkdiff dwell run --spec spec.json`, the RFMLS job door): the page only
draws. IQ arrives on stdin in the receiver's own format (cu8 / ci8 / ci16 /
cf32), or from a scripted source (a seeded synthetic stream with a planted
feature — the acceptance test, and a way to see the page work with no
radio). Every `row_s` seconds the worker writes, atomically, into the dwell
folder:

    dwell_state.json   the time integrated, the gain so far (statistic and
                       input SNR), the features with their candidate classes
                       ("4800 sym/s — p25, dmr, nxdn96; the decoder says
                       which"), the false-alarm line, the engine, the words
    dwell_rows.npz     the last rows of the calming cyclic waterfall
                       (significance, non-conjugate log-α and conjugate
                       linear-α columns) and of the energy waterfall (dB)
                       beside it, with their axes

and the narrow channel is recorded as SigMF under the dwell receiver's own
profile (`rf_data\\<profile>\\dwell\\<stamp>\\dwell.sigmf-data/-meta`) so the
dwell can be re-run, cut and taught. At the end: `dwell_result.json`.
A long dwell is bounded by disk: `max_record_bytes` (default 8 GiB), said in
the state when it bites (the dwell keeps integrating; recording stops).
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

from atk_diffusion.cyclo import accumulate as _acc
from atk_diffusion.detect import significance as _sig

log = logging.getLogger(__name__)

FORMATS = {"cu8": (np.uint8, 2), "ci8": (np.int8, 2), "ci16": (np.int16, 4),
           "cf32": (np.float32, 8), "cf32x2": (np.float32, 16)}

MAX_ROWS = 600


@dataclass
class DwellSpec:
    profile: str
    center_hz: float
    bandwidth_hz: float = 12_500.0
    input_fs: float = 2_400_000.0
    duration_s: float = 0.0               # 0 = until Stop
    source: str = "stdin"                 # "stdin" or "scripted"
    fmt: str = "cu8"
    out_dir: str = ""
    record: bool = True
    max_record_bytes: int = 8 << 30
    row_s: float = 1.0
    segment: int = 0                      # 0 = automatic (~0.5 s at the channel rate)
    pfa: float = 1e-3
    # the scripted source
    snr_db: float = -15.0
    kind: str = "bpsk"
    rate_hz: float = 4_800.0
    carrier_hz: float = 600.0
    seed: int = 1
    speed: float = 0.0                    # 0 = as fast as it computes
    pair: bool = False                    # a second, coherent receiver (M6): cf32x2 input
    pair_common: float = 0.0              # scripted pair: fraction of common noise
    # two SEPARATE receivers (no shared clock): "independent" aligns every
    # align_s by the delay × Doppler search (M6's independent receivers)
    pair_mode: str = "coherent"           # "coherent" (Kraken) or "independent"
    align_s: float = 0.5
    max_lag_s: float = 0.002              # the delay searched, each way
    max_offset_hz: float = 0.0            # the clock offset searched; 0 = 2 ppm of centre, ≥ 100 Hz
    pair_delay_s: float = 0.0             # scripted independent pair: b's delay …
    pair_offset_hz: float = 0.0           # … and its clock offset
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path) -> "DwellSpec":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        keep = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**keep)


def decode(raw: bytes, fmt: str) -> np.ndarray:
    """Raw interleaved IQ bytes → complex64 in ±1."""
    if fmt == "cf32x2":
        z = np.frombuffer(raw[: len(raw) - len(raw) % 16], dtype=np.complex64)
        return z.reshape(-1, 2).T.copy()                # [2, n]: receiver A, receiver B
    dt, _ = FORMATS[fmt]
    a = np.frombuffer(raw, dtype=dt)
    a = a[: a.size - (a.size % 2)].astype(np.float32)
    if fmt == "cu8":
        a = (a - 127.5) / 127.5
    elif fmt == "ci8":
        a = a / 128.0
    elif fmt == "ci16":
        a = a / 32768.0
    return (a[0::2] + 1j * a[1::2]).astype(np.complex64)


def candidate_classes(alpha_hz: float, conj: bool, tol: float = 0.01) -> list:
    """Class names whose listed symbol rate is this α (non-conjugate only;
    the class is never guessed beyond the rate — the decoder says which)."""
    if conj:
        return []
    try:
        from atk_diffusion.detect import classes as _cl
        out = []
        for name, a in _cl.cycle_frequencies():
            if a > 0 and abs(a - alpha_hz) <= tol * a:
                out.append(name)
        return sorted(set(out))
    except Exception:                                    # noqa: BLE001
        log.debug("class lookup failed", exc_info=True)
        return []


def feature_words(f: dict) -> str:
    if f["conj"]:
        return (f"conjugate line at {f['alpha_hz']:,.1f} Hz — a carrier "
                f"{0.5 * f['alpha_hz']:+,.1f} Hz from the dwell centre (BPSK / AM / "
                f"MSK class); significance {f['significance']:.1f}")
    names = f.get("classes") or []
    who = (", ".join(names) + "; the decoder says which") if names else "no listed class"
    return (f"{f['alpha_hz']:,.1f} sym/s — {who}; significance {f['significance']:.1f}")


class Dwell:
    """Feed it IQ; it keeps the accumulator, the energy rows, the recording."""

    def __init__(self, spec: DwellSpec, rf=None):
        self.spec = spec
        self.out = Path(spec.out_dir) if spec.out_dir else Path.cwd()
        self.out.mkdir(parents=True, exist_ok=True)
        fs = float(spec.input_fs)
        bw = float(spec.bandwidth_hz)
        # Bill's overlap-save extractor (atkdsp §28a) cuts the box; both
        # receivers of a pair on one block clock (2026-12-04). The WOLA cut
        # of the first build is its fallback without the atkdsp library.
        if fs > 2.5 * bw * 1.2:
            from atk_diffusion.cyclo.pfb import TargetChannel
            self.tc = TargetChannel(fs, bw, 0.0, nel=2 if spec.pair else 1)
            self.fs_c = self.tc.fs_out
        else:
            self.tc, self.fs_c = None, fs
        self.chz = self.tc                                  # (the first build's name)
        self.channelizer_words = (self.tc.engine_words if self.tc is not None
                                  else "none — the box fills the receiver's span")
        seg = int(spec.segment) or int(2 ** max(8, round(math.log2(0.5 * self.fs_c))))
        self.g = _acc.AccumulatorGeometry(segment=seg, span=min(128, seg // 8))
        self.acc = _acc.CyclicAccumulator(self.fs_c, self.g, "cumulative",
                                          pfa=spec.pfa)
        self.nfft = 256
        self._energy_acc = np.zeros(self.nfft)
        self._energy_n = 0
        self.rows_cyc: list = []
        self.rows_energy: list = []
        self.row_t: list = []
        self.t_in = 0.0
        self._next_row = float(spec.row_s)
        self.rec = None
        self.rec_bytes = 0
        self.rec_note = ""
        self.started = time.time()
        self.xc = None
        self.rows_xcorr: list = []
        self.ind = None
        if spec.pair:
            from atk_diffusion.detect.xcorr import CrossAccumulator
            self.xc = CrossAccumulator(self.fs_c, self.nfft)
            if spec.pair_mode == "independent":
                from atk_diffusion.detect.xcorr import IndependentPair, SegmentCoherence
                self.xc = SegmentCoherence(self.fs_c, self.nfft)
                off = float(spec.max_offset_hz) or max(100.0, 2e-6 * abs(float(spec.center_hz)))
                self.ind = IndependentPair(self.fs_c, float(spec.align_s),
                                           max(1, int(round(float(spec.max_lag_s) * self.fs_c))),
                                           min(off, 0.45 * self.fs_c), float(spec.pfa))
        if spec.record:
            self._open_recording(rf)
        log.info("dwell: %.6f MHz, %.1f kHz, channel rate %.0f S/s, segment %d",
                 spec.center_hz / 1e6, bw / 1e3, self.fs_c, seg)

    # -- recording -------------------------------------------------------------
    def _open_recording(self, rf) -> None:
        try:
            if rf is not None:
                base = Path(rf.profile_dir(self.spec.profile)) / "dwell" / time.strftime(
                    "%Y%m%d_%H%M%S", time.gmtime())
            else:
                base = self.out / "recording"
            base.mkdir(parents=True, exist_ok=True)
            self.rec_path = base / "dwell.sigmf-data"
            self.rec = open(self.rec_path, "wb")
            from atk_diffusion import sigmf
            sigmf.write_meta(self.rec_path, {
                "global": {"core:datatype": "cf32_le", "core:sample_rate": self.fs_c,
                           "core:version": "1.0.0", "core:recorder": "ATK dwell",
                           "atk:profile": self.spec.profile,
                           "atk:dwell_bandwidth_hz": self.spec.bandwidth_hz},
                "captures": [{"core:sample_start": 0,
                              "core:frequency": float(self.spec.center_hz),
                              "core:datetime": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                             time.gmtime())}],
                "annotations": []})
        except Exception:                                # noqa: BLE001
            log.error("dwell recording could not be opened", exc_info=True)
            self.rec = None
            self.rec_note = "the recording could not be opened (see the log)"

    def _record(self, y: np.ndarray) -> None:
        if self.rec is None:
            return
        b = y.astype(np.complex64).tobytes()
        if self.rec_bytes + len(b) > int(self.spec.max_record_bytes):
            self.rec.close()
            self.rec = None
            self.rec_note = (f"recording stopped at {self.rec_bytes / 2 ** 30:,.1f} GiB "
                             "(the disk bound); the dwell keeps integrating")
            log.warning("dwell: %s", self.rec_note)
            return
        self.rec.write(b)
        self.rec_bytes += len(b)

    # -- feeding ---------------------------------------------------------------
    def feed(self, x: np.ndarray) -> None:
        x = np.asarray(x, np.complex64)
        xb = None
        if x.ndim == 2:                                   # a coherent pair (M6)
            xb = x[1]
            x = x[0]
        self.t_in += x.size / float(self.spec.input_fs)
        if self.tc is not None:
            ys = self.tc.push([x, xb] if (xb is not None and self.tc.nel == 2) else [x])
            y = ys[0]
            yb = ys[1] if len(ys) > 1 else None
        else:
            y, yb = x, xb
        if self.ind is not None:                          # two separate receivers
            if yb is not None and (y.size or yb.size):
                for xa, xb_al in self.ind.push(y, yb):
                    self.xc.push(xa, xb_al, carry=False)
        elif self.xc is not None and yb is not None:
            self._pair_b = np.concatenate([getattr(self, "_pair_b", np.zeros(0, np.complex64)),
                                           yb])
        if y.size and self.xc is not None and self.ind is None:
            pb = getattr(self, "_pair_b", np.zeros(0, np.complex64))
            m = min(y.size, pb.size)
            self.xc.push(y[:m], pb[:m])
            self._pair_b = pb[m:]
        if y.size:
            self.acc.push(y)
            self._record(y)
            m = y.size // self.nfft
            if m:
                fr = y[: m * self.nfft].reshape(m, self.nfft) * np.hanning(self.nfft)
                self._energy_acc += np.sum(np.abs(np.fft.fft(fr, axis=1)) ** 2, axis=0)
                self._energy_n += m
        while self.t_in >= self._next_row:
            self._emit_row()
            self._next_row += float(self.spec.row_s)

    def _emit_row(self) -> None:
        row = self.acc.display_row()[0]                     # [2, cols]
        self.rows_cyc.append(row.astype(np.float32))
        if self._energy_n:
            p = np.fft.fftshift(self._energy_acc / self._energy_n)
            e = 10 * np.log10(np.maximum(p / max(np.median(p), 1e-30), 1e-6))
        else:
            e = np.zeros(self.nfft)
        self._energy_acc[:] = 0
        self._energy_n = 0
        self.rows_energy.append(e.astype(np.float32))
        if self.xc is not None:
            self.rows_xcorr.append(self.xc.significance().astype(np.float32))
        self.row_t.append(self.t_in)
        for lst in (self.rows_cyc, self.rows_energy, self.row_t, self.rows_xcorr):
            del lst[:-MAX_ROWS]
        self.write_state()

    # -- reporting -------------------------------------------------------------
    def state(self) -> dict:
        st = self.acc.state()
        feats = []
        for f in st.features[0]:
            d = dict(f)
            d["classes"] = candidate_classes(f["alpha_hz"], f["conj"])
            d["words"] = feature_words(d)
            feats.append(d)
        words = st.words()
        xc = {}
        if self.xc is not None and self.xc.k >= 2:
            sg = self.xc.significance()
            xc = {"frames": self.xc.k, "best_significance": float(sg.max()),
                  "best_hz": float(self.xc.freqs()[int(np.argmax(sg))]),
                  "words": (f"the two receivers agree most at {self.xc.freqs()[int(np.argmax(sg))]:+,.0f} Hz "
                            f"(coherence significance {sg.max():.1f} over {self.xc.k} frames); "
                            "noise both antennas hear does not average away — that is the limit")}
            words += " " + xc["words"]
        if self.ind is not None:
            xc = dict(xc, independent={"words": self.ind.words(),
                                       "significance": self.ind.significance,
                                       "segments": self.ind.segments, "aligned": self.ind.S,
                                       "history": self.ind.history[-50:]})
            words += " " + self.ind.words() + "."
        if self.rec_note:
            words += " " + self.rec_note
        return {"t_s": self.t_in, "integrated_s": st.seconds, "segments": st.segments,
                "gain_db": st.gain_db, "input_gain_db": st.input_gain_db,
                "expected_spread": st.expected_spread,
                "floor_spread": [float(v) for v in st.floor_spread[0]],
                "threshold": self.acc.threshold(), "features": feats,
                "channel_fs": self.fs_c, "segment": self.g.segment,
                "center_hz": self.spec.center_hz, "bandwidth_hz": self.spec.bandwidth_hz,
                "engine": "CPU (numpy) — one channel needs no card",
                "channelizer": self.channelizer_words,
                "recording": str(getattr(self, "rec_path", "")) if self.spec.record else "",
                "recorded_bytes": self.rec_bytes, "words": words, "xcorr": xc,
                "colour": _sig.METHOD_COLOURS["accumulated"]}

    def write_state(self) -> None:
        st = self.state()
        ax = _acc.display_axes(self.fs_c, self.g.segment, self.g)
        _atomic_json(self.out / "dwell_state.json", st)
        tmp = self.out / "dwell_rows.tmp.npz"
        with open(tmp, "wb") as fh:
            np.savez(fh, cyclic=np.asarray(self.rows_cyc, np.float32),
                     energy=np.asarray(self.rows_energy, np.float32),
                     t=np.asarray(self.row_t), alpha_nc=ax["nc"], alpha_c=ax["c"],
                     xcorr=np.asarray(self.rows_xcorr, np.float32),
                     energy_f=(np.arange(self.nfft) - self.nfft // 2) * self.fs_c / self.nfft)
        os.replace(tmp, self.out / "dwell_rows.npz")

    def finish(self) -> dict:
        if self.rec is not None:
            self.rec.close()
            self.rec = None
        self._emit_row()
        st = self.state()
        st["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _atomic_json(self.out / "dwell_result.json", st)
        return st


def _atomic_json(path: Path, obj) -> None:
    from atk_diffusion.experiments.report import clean
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(obj), indent=1), encoding="utf-8")
    os.replace(tmp, path)


def scripted_blocks(spec: DwellSpec, block_s: float = 0.25):
    """A seeded synthetic stream at the input rate: complex noise (unit
    power) plus, when snr_db is finite, a BPSK/QPSK at `rate_hz` offset by
    `carrier_hz` at `snr_db` IN-BAND — the planted feature."""
    rng = np.random.default_rng(int(spec.seed))
    fs = float(spec.input_fs)
    n = int(block_s * fs)
    rate = float(spec.rate_hz)
    sps = max(2, int(round(fs / rate)))
    occ = 1.35 * rate
    amp = math.sqrt(10 ** (spec.snr_db / 10) * occ / fs) if math.isfinite(spec.snr_db) else 0.0
    from atk_diffusion.synth.native import rrc_taps
    h = rrc_taps(0.35, sps)
    t0 = 0
    tail = np.zeros(h.size - 1, complex)
    hist_b = None                                         # the independent pair's delay line
    while True:
        nsym = n // sps + 1
        if spec.kind == "qpsk":
            a = (rng.choice([-1, 1], nsym) + 1j * rng.choice([-1, 1], nsym)) / math.sqrt(2)
        else:
            a = rng.choice([-1.0, 1.0], nsym).astype(complex)
        up = np.zeros(nsym * sps, complex)
        up[::sps] = a
        s = np.convolve(up, h)
        s[: tail.size] += tail
        tail = s[nsym * sps:].copy()
        s = s[:n] / math.sqrt(np.sum(h ** 2) / sps)
        tt = (t0 + np.arange(n)) / fs
        sig = amp * s * np.exp(2j * np.pi * spec.carrier_hz * tt)
        z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
        t0 += n
        if spec.pair and spec.pair_mode == "independent":     # two separate receivers
            dly = int(round(float(spec.pair_delay_s) * fs))
            full = np.concatenate([hist_b if hist_b is not None else np.zeros(dly, complex), sig])
            sig_b = full[: n] if dly else sig
            hist_b = full[n:] if dly else None
            rot = np.exp(2j * np.pi * float(spec.pair_offset_hz) * tt)
            za = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
            zb = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
            yield np.stack([sig + za, sig_b * rot + zb]).astype(np.complex64)
            continue
        if spec.pair:                                     # two coherent receivers
            rho = float(spec.pair_common)
            zb = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
            za = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
            a = sig + math.sqrt(rho) * z + math.sqrt(1 - rho) * za
            b = sig + math.sqrt(rho) * z + math.sqrt(1 - rho) * zb
            yield np.stack([a, b]).astype(np.complex64)
            continue
        yield (sig + z).astype(np.complex64)


def run(spec: DwellSpec, rf=None, should_stop=lambda: False, stdin=None) -> dict:
    """The worker loop: feed until the duration, Stop, or the end of input."""
    dw = Dwell(spec, rf)
    t_start = time.time()
    try:
        if spec.source == "scripted":
            for blk in scripted_blocks(spec):
                dw.feed(blk)
                if spec.speed > 0:
                    lag = dw.t_in / spec.speed - (time.time() - t_start)
                    if lag > 0:
                        time.sleep(lag)
                if should_stop() or (spec.duration_s and dw.t_in >= spec.duration_s):
                    break
        else:
            src = stdin or sys.stdin.buffer
            _dt, bps = FORMATS[spec.fmt]
            chunk = bps * int(0.1 * spec.input_fs)
            while True:
                raw = src.read(chunk)
                if not raw:
                    break
                dw.feed(decode(raw, spec.fmt))
                if should_stop() or (spec.duration_s and dw.t_in >= spec.duration_s):
                    break
    except Exception:                                    # noqa: BLE001
        log.error("dwell worker failed", exc_info=True)
        raise
    finally:
        res = dw.finish()
    return res
