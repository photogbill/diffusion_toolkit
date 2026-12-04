# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Signal by ear: a signal type's cuts turned into what an analyst would
HEAR, as log-mel pictures (ATK Model Training plan, P4).

Bill, 2026-10-28: identify a signal by how it SOUNDS, trained from the same
cuts as the I/Q models; optional; only for signal types with a clear audio
character; one of the last detectors to vote.

WHICH TYPES, AND HOW EACH IS LISTENED TO. Not every type has a sound worth
learning (a QPSK burst is hiss). The operator ticks the types that do, and
says how each is listened to — NFM, AM, USB or LSB, NFM by default — and
that is kept beside the type as `<type>\\audio.json` ({"clear": true,
"mode": "nfm"}), the type's card for listening. `set_listen` writes it;
`listening` reads every type's.

THE EXAMPLE. Each window of a cut (the library's own windows and roles, so
train / validation / test are the same recordings the I/Q recognizer is
graded on):

  1. demodulated the way that type is listened to, at the cut's canonical
     rate (`demodulate`): NFM by the phase difference of successive samples,
     AM by the envelope, USB / LSB by keeping one side of 0 Hz and taking
     the real part — the cut is already centred on the signal;
  2. brought to a FIXED audio rate (8 kHz) by FFT resampling;
  3. cut or zero-padded to a FIXED length (2 s), level-normalised;
  4. turned into a log-mel picture (64 mel bands, 32 ms windows every
     10 ms): `logmel`.

A NOISE class is added, as for the recognizer: the receiver's own floor,
demodulated the same way, so the model has an honest "nothing here".

THE TEST SPLIT ALSO KEEPS THE I/Q. Every test row stores the centre
`library.store.WINDOW` samples of its I/Q window, at its canonical rate,
so the audio classifier and the I/Q classifier can be graded on the SAME
held-out cuts (`learn.audioclass`). That comparison is the point: it says
whether listening adds anything.

Numpy only. LIMITS, stated: a demodulator for the wrong mode makes noise of
a clear signal — the mode is the operator's to set; 2 s windows of a
bursty signal may hold little sound; an SSB cut not centred on its carrier
sounds shifted (the library's cuts are centred on the measured band, not
the suppressed carrier).
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

LISTEN_FILE = "audio.json"
MODES = ("nfm", "am", "usb", "lsb")
MODE_WORDS = {"nfm": "narrow FM", "am": "AM (envelope)",
              "usb": "upper sideband", "lsb": "lower sideband"}
AUDIO_RATE = 8000
SECONDS = 2.0
N_MELS = 64
N_FFT = 256
HOP = 80
NOISE = "noise"


# ---------------------------------------------------------------------------
# the type's card for listening
# ---------------------------------------------------------------------------
def get_listen(lib, type_name: str) -> dict:
    p = Path(lib.type_dir(type_name)) / LISTEN_FILE
    d = {"clear": False, "mode": "nfm"}
    if p.is_file():
        try:
            d.update(json.loads(p.read_text(encoding="utf-8")))
        except Exception:                                   # noqa: BLE001
            log.warning("unreadable %s", p, exc_info=True)
    if d.get("mode") not in MODES:
        d["mode"] = "nfm"
    d["clear"] = bool(d.get("clear"))
    return d


def set_listen(rf, profile: str, type_name: str, clear: bool, mode: str = "nfm") -> dict:
    """Write `<type>\\audio.json`. Refuses an unknown mode or type, in words."""
    from atk_diffusion.library import store as _store
    if mode not in MODES:
        raise _store.LibraryError(f"'{mode}' is not a way of listening ATK knows "
                                  f"({', '.join(MODES)})")
    lib = _store.TrainingLibrary(rf, profile)
    lib.get_type(type_name)                                  # refuses a missing one
    d = {"clear": bool(clear), "mode": mode,
         "set": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    p = Path(lib.type_dir(type_name)) / LISTEN_FILE
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
    tmp.replace(p)
    try:
        rf.record(p, "library-listen", f"{type_name}: {mode}, clear={clear}")
    except Exception:                                       # noqa: BLE001
        log.debug("write log unavailable", exc_info=True)
    return d


def listening(rf, profile: str) -> list[dict]:
    """Every type with its listening card: [{type, label, canonical, clear,
    mode, originals}]."""
    from atk_diffusion.library import store as _store
    lib = _store.TrainingLibrary(rf, profile)
    out = []
    for st in lib.types():
        d = get_listen(lib, st.name)
        try:
            n = lib.counts(st.name).get("originals", 0)
        except Exception:                                   # noqa: BLE001
            n = 0
        out.append({"type": st.name, "label": st.words, "family": st.family,
                    "canonical": st.canonical, "clear": d["clear"],
                    "mode": d["mode"], "originals": int(n)})
    return out


# ---------------------------------------------------------------------------
# the sound
# ---------------------------------------------------------------------------
def demodulate(x, fs: float, mode: str = "nfm") -> np.ndarray:
    """Real audio at `fs` from complex baseband `x` centred on the signal."""
    x = np.asarray(x, np.complex128)
    if x.size < 2:
        return np.zeros(x.size)
    if mode == "nfm":
        d = np.angle(x[1:] * np.conj(x[:-1]))
        return np.concatenate([d[:1], d])
    if mode == "am":
        e = np.abs(x)
        return e - float(np.mean(e))
    if mode in ("usb", "lsb"):
        X = np.fft.fft(x)
        f = np.fft.fftfreq(x.size)
        X[(f < 0) if mode == "usb" else (f > 0)] = 0.0
        return np.real(np.fft.ifft(X))
    raise ValueError(f"unknown mode {mode!r}")


def resample(a, fs_in: float, fs_out: float) -> np.ndarray:
    """FFT resampling (band-limited) — no scipy needed."""
    a = np.asarray(a, np.float64)
    n_out = max(1, int(round(a.size * float(fs_out) / float(fs_in))))
    if n_out == a.size:
        return a.copy()
    A = np.fft.rfft(a)
    m = n_out // 2 + 1
    B = np.zeros(m, complex)
    k = min(m, A.size)
    B[:k] = A[:k]
    return np.fft.irfft(B, n_out) * (n_out / a.size)


def fixed(a, n: int) -> np.ndarray:
    a = np.asarray(a, np.float64)
    if a.size >= n:
        s = (a.size - n) // 2
        a = a[s:s + n]
    else:
        a = np.pad(a, (0, n - a.size))
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    return a / peak if peak > 0 else a


def mel_filters(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    def hz2mel(h):
        return 2595.0 * np.log10(1.0 + np.asarray(h) / 700.0)

    def mel2hz(m):
        return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(0.0), hz2mel(sr / 2.0), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        a, b, c = bins[i], bins[i + 1], bins[i + 2]
        for k in range(a, b):
            fb[i, k] = (k - a) / max(1, b - a)
        for k in range(b, c):
            fb[i, k] = (c - k) / max(1, c - b)
    return fb


_FB: dict = {}


def logmel(audio, sr: int = AUDIO_RATE, n_mels: int = N_MELS, n_fft: int = N_FFT,
           hop: int = HOP) -> np.ndarray:
    """[n_mels, frames] float32: log10 of mel energy (floored at 1e-6)."""
    a = np.asarray(audio, np.float64)
    if a.size < n_fft:
        a = np.pad(a, (0, n_fft - a.size))
    frames = 1 + (a.size - n_fft) // hop
    win = np.hanning(n_fft)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    S = np.abs(np.fft.rfft(a[idx] * win, axis=1)) ** 2
    key = (sr, n_fft, n_mels)
    if key not in _FB:
        _FB[key] = mel_filters(sr, n_fft, n_mels)
    M = _FB[key] @ S.T
    return np.log10(np.maximum(M, 1e-6)).astype(np.float32)


def example(x, fs: float, mode: str = "nfm", seconds: float = SECONDS,
            audio_rate: int = AUDIO_RATE, n_mels: int = N_MELS) -> tuple:
    """(audio [seconds·audio_rate], logmel [n_mels, frames]) for one cut."""
    a = demodulate(x, fs, mode)
    a = resample(a, fs, audio_rate)
    a = fixed(a, int(round(seconds * audio_rate)))
    return a.astype(np.float32), logmel(a, audio_rate, n_mels)


# ---------------------------------------------------------------------------
# the dataset
# ---------------------------------------------------------------------------
def build_audio_dataset(rf, profile: str, name: str, *, types=None,
                        include=("dirty",), seconds: float = SECONDS,
                        audio_rate: int = AUDIO_RATE, n_mels: int = N_MELS,
                        views: int = 8, max_heldout: int = 16,
                        noise_class: bool = True, seed: int = 0,
                        progress=None, overwrite: bool = False,
                        should_stop=None) -> dict:
    """The ticked types' cuts → an audio dataset (module docstring). Returns
    the manifest (with 'path')."""
    from atk_diffusion.library import build as _build
    from atk_diffusion.library import store as _store
    from atk_diffusion.synth import datasets as _D
    lib = _store.TrainingLibrary(rf, profile)
    prof = lib.profile
    say = progress or (lambda _m: None)
    sel = []
    for st in lib.types():
        d = get_listen(lib, st.name)
        if (types is None and d["clear"]) or (types is not None and st.name in types):
            sel.append((st, d["mode"]))
    if not sel:
        raise _store.LibraryError(
            "no signal type is ticked as having a clear sound. Tick the types "
            "you can recognise by ear (Model Training > By ear) and say how "
            "each is listened to.")
    classes = [st.name for st, _m in sel] + ([NOISE] if noise_class else [])
    if len(classes) < 2:
        raise _store.LibraryError("a classifier needs two answers to choose "
                                  "between: tick a second type, or keep the "
                                  "noise class on")
    rng = np.random.default_rng(int(seed))
    include = tuple(k for k in include if k in _build.COPY_KINDS)
    d = _D._prepare(rf, prof, name, overwrite, [])
    rows = {s: [] for s in _D.SPLITS}
    counts: dict = {}
    origins: list[str] = []
    floors: list[float] = []
    lps: list[float] = []
    t0 = time.time()
    frames = None

    def put(split, x, rate, mode, ci, tier, origin, canonical):
        nonlocal frames
        _a, lm = example(x, rate, mode, seconds, audio_rate, n_mels)
        frames = lm.shape[1]
        r = {"logmel": lm.astype(np.float16), "label": ci, "tier": tier,
             "origin": origin, "canonical": canonical, "iq_rate": float(rate)}
        if split == "test":
            W = _store.WINDOW
            xx = np.asarray(x, np.complex64)
            if xx.size >= W:
                s = (xx.size - W) // 2
                r["iq"] = xx[s:s + W]
            else:
                r["iq"] = np.pad(xx, (0, W - xx.size))
        rows[split].append(r)

    try:
        for ti, (st, mode) in enumerate(sel):
            can = lib.rate_of(st.canonical or "voice")
            W = int(round(seconds * float(can.rate)))
            tr, va, te = _build._type_sources(lib, st, include, W)
            c = {"train": 0, "val": 0, "test": 0}
            for split, items, det, k in (("train", tr, False, views),
                                         ("val", va, True, max_heldout),
                                         ("test", te, True, max_heldout)):
                for src in items:
                    if should_stop is not None and should_stop():
                        raise KeyboardInterrupt("stopped")
                    facts = _build._label_facts(lib, src[0], st)
                    if src[3] == 0:
                        if facts["floor_per_hz"]:
                            floors.append(facts["floor_per_hz"])
                        if facts["lowpass_hz"]:
                            lps.append(float(facts["lowpass_hz"]))
                    origin = len(origins)
                    origins.append(f"{st.name}/{src[0].kind}/{src[0].id}")
                    kk = k if src[3] == 0 or split != "train" else 1
                    for win in _build._cut_windows(lib, src, W, kk, rng, facts, det):
                        put(split, win, float(src[0].rate or can.rate), mode, ti,
                            src[3], origin, can.cls)
                        c[split] += 1
            counts[st.name] = c
            say(f"[{int(85 * (ti + 1) / len(sel))}%] {st.words} ({MODE_WORDS[mode]}): "
                f"{c['train']} train, {c['val']} val, {c['test']} test")
        if noise_class:
            fl = float(np.median(floors)) if floors else 1e-9
            can = lib.rate_of(sel[0][0].canonical or "voice")
            W = int(round(seconds * float(can.rate)))
            per = {s: max(8, int(np.median([counts[t][s] for t in counts] or [8])))
                   for s in _D.SPLITS}
            ci = classes.index(NOISE)
            origin = len(origins)
            origins.append("noise (the receiver's floor through a cut's low-pass)")
            for split in _D.SPLITS:
                for j in range(per[split]):
                    lp = float(rng.choice(lps)) if lps else 0.25 * float(can.rate)
                    x = _store.floor_noise(W, fl, float(can.rate), lp, rng)
                    put(split, x, float(can.rate), sel[j % len(sel)][1], ci, 4,
                        origin, can.cls)
            counts[NOISE] = per
        written = []
        for split, rs in rows.items():
            if not rs:
                continue
            arr = {"logmel": np.stack([r["logmel"] for r in rs]),
                   "label": np.asarray([r["label"] for r in rs], np.int64),
                   "tier": np.asarray([r["tier"] for r in rs], np.int8),
                   "origin": np.asarray([r["origin"] for r in rs], np.int32),
                   "iq_rate": np.asarray([r["iq_rate"] for r in rs], np.float64),
                   "canonical": np.asarray([r["canonical"] for r in rs])}
            if split == "test":
                arr["iq"] = np.stack([r["iq"] for r in rs]).astype(np.complex64)
            p = d / split / "shard_000.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            _D._save_npz(p, arr)
            written.append(p)
    except BaseException:
        _D._abandon(d)
        raise
    m = _D._common_manifest(prof, name, "audio", "the training library, by ear",
                            "training_library")
    m.update({
        "classes": classes,
        "splits": {s: len(rows[s]) for s in _D.SPLITS},
        "audio": {"rate": int(audio_rate), "seconds": float(seconds),
                  "n_mels": int(n_mels), "n_fft": N_FFT, "hop": HOP,
                  "frames": int(frames or 0),
                  "modes": {st.name: mode for st, mode in sel},
                  "picture": "log10 mel energy [n_mels, frames]"},
        "library": {"counts": counts, "origins": origins, "include": list(include),
                    "rule": "validation and test hold REAL windows only (the "
                            "library's roles); test rows keep their I/Q for the "
                            "comparison with the I/Q recognizer"},
        "arrays": {"logmel": "(N, n_mels, frames) float16",
                   "label": "(N,) index into classes",
                   "iq": "test only: (N, library.store.WINDOW) complex64 at iq_rate"},
        "params": {"types": [st.name for st, _ in sel], "seed": int(seed),
                   "views": int(views), "build_seconds": round(time.time() - t0, 2)},
        "tier": "invented" if include else "record",
    })
    say("[95%] writing the manifest")
    return _D._finish(rf, d, m, written, "dataset-shard", overwrite, prof)
