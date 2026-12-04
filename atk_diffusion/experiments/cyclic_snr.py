# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The cyclic experiment: detection probability against SNR, at a fixed
false-alarm rate, for each finder alone and for the fuser
(ATK Model Training plan, P5 step 5; beside `experiments.weak_burst`).

Bill's question, the reason this exists: *"what stops a cyclostationary
detector from triggering and helping pull the transmission from the noise?
... enabling machine learning along multiple detection vectors."* This
measures whether it does.

WHAT `run` DOES

1. WINDOWS of the profile's tile length (one second by default) at the
   profile's exact rate. SIGNAL trials: one signal of a class, at an in-band
   SNR (`synth.native.SNR_DEFINITION`), at a random carrier offset inside
   the span (±35 %), over white noise at the native generator's floor; the
   profile's measured receiver impairments are applied when it has them
   (else a textbook receiver: the result says which). NOISE trials: the same
   noise, no signal.
2. THE FINDERS (`detect.fuse.Finders`), each with LOOSE thresholds so it
   proposes plenty: energy (CFAR on the waterfall), the non-learned cyclic
   proposer, and — when given — the learned waterfall proposer and the
   learned cyclic finder. The fuser, when given, scores the regions they
   form. A method's SCORE on a trial is its best proposal that matches the
   true signal (`fuse.truth_matches`: time overlaps, and the band overlaps —
   or, for a cyclic-picture box, its cycle frequency is the signal's), or
   −∞ when none does; on a noise trial, its best proposal anywhere.
3. A FIXED FALSE-ALARM RATE, the fair comparison: for each method the
   threshold is the lowest at which at most `pfa` of the noise windows score
   above it (the realised rate is reported). Pd at that threshold, per
   class and SNR. Every method gets its own threshold from the same noise.
4. HELD OUT, ALWAYS: the windows are generated here from a seed no dataset
   builder uses (`SEED_SALT`), so no model trained on a dataset has seen
   them.
5. THE NUMBERS: Pd vs SNR per method and class, the SNR where each reaches
   Pd 0.5 and 0.9, and two verdict sentences written honestly either way —
   does the learned cyclic finder add anything over the non-learned cyclic
   proposer, and does the fuser beat the best single finder.

DMR is in the default set (Bill's example), with P25, POCSAG, a BPSK (it has
a conjugate feature) and a QPSK (it has none).

LIMITS. Synthetic noise measures the method, not Bill's receiver; the real
numbers come from running this on his own profile. A learned model trained
at test scale proves the plumbing, not the method. Each window is one tile:
the false-alarm rate is per window, not per second. Cost: the cyclic
proposer and the cyclic picture are the slow parts (seconds a window at
2.4 MS/s); the defaults are sized for a coffee break, the Thorough preset
for an evening.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from atk_diffusion.detect import fuse as F

log = logging.getLogger(__name__)

NAME = "cyclic_snr"
DEFAULT_CLASSES = ("dmr", "p25", "pocsag", "ref_bpsk", "ref_qpsk")
DEFAULT_SNRS = (-15.0, -12.0, -9.0, -6.0, -3.0, 0.0, 3.0)
SEED_SALT = 0x5CA1AB1E
#: drawing order on the page (the fuser last, brightest)
METHODS = ("energy", "cyclic", "waterfall", "cyclic_learned", "fuser")


def threshold_for(noise_scores, pfa: float) -> tuple[float, float]:
    """(threshold, realised rate): the lowest threshold at which at most
    `pfa` of the noise scores are at or above it."""
    v = np.sort(np.asarray(noise_scores, float))[::-1]
    n = v.size
    if n == 0:
        return -math.inf, 0.0
    c = int(math.floor(float(pfa) * n))
    if c >= n:
        return -math.inf, 1.0
    # strictly above the (c+1)-th highest noise score; when that one found
    # nothing at all (−∞), any matched proposal counts
    thr = float(np.nextafter(v[c], math.inf)) if math.isfinite(v[c]) else -1e300
    realised = float(np.mean(v >= thr))
    return thr, realised


def _single_regions(dets_by_finder: dict, name: str, span) -> list:
    out = []
    for p in F.as_proposals({name: dets_by_finder.get(name) or []}):
        so = p.finder == "cyclic_learned"
        r = F.Region(p.t0, p.t1, float(span[0]) if so else p.f_lo,
                     float(span[1]) if so else p.f_hi, [p], span_only=so)
        out.append((r, p.score))
    return out


def method_scores(dets_by_finder: dict, fuser, span, center_hz: float,
                  truth: dict | None, present) -> dict:
    """{method: best score} — matched to `truth`, or anywhere when None."""
    out = {}
    for name in present:
        best = -math.inf
        for r, s in _single_regions(dets_by_finder, name, span):
            if truth is None or F.truth_matches(r, truth):
                best = max(best, s)
        out[name] = best
    if fuser is not None:
        best = -math.inf
        for r, p in fuser.fuse(dets_by_finder, span, center_hz):
            if truth is None or F.truth_matches(r, truth):
                best = max(best, p)
        out["fuser"] = best
    return out


def _default_signal(prof, fs, n, rng):
    from atk_diffusion.dsp import impair as _impair
    from atk_diffusion.synth import native as _native
    measured = _impair.is_measured(prof.impairments)

    def rx(x):
        if measured:
            return _impair.apply_impairments(x, fs, prof.impairments, rng,
                                             adc_bits=prof.adc_bits or None,
                                             datatype=prof.datatype)
        return x

    def signal(cls, snr, off):
        x, lab = _native.generate(cls, fs, n, snr, rng, carrier_offset_hz=off)
        return rx(x), lab

    def noise():
        pn = 10 ** (_native.DEFAULT_NOISE_DBFS / 10.0)
        return rx(_native.noise(n, pn, rng))
    words = ("the profile's measured receiver impairments" if measured else
             "a textbook receiver (this profile's impairments are unmeasured)")
    return signal, noise, words


def truth_of(lab: dict, fs: float, center_hz: float = 0.0) -> dict:
    from atk_diffusion.cyclo import picture as _pic
    from atk_diffusion.detect import classes as _classes
    c = _classes.get(lab["cls"])
    return {"t0": lab["sample_start"] / fs,
            "t1": (lab["sample_start"] + lab["sample_count"]) / fs,
            "f_lo": center_hz + float(lab["f_lo_hz"]),
            "f_hi": center_hz + float(lab["f_hi_hz"]),
            "cls": lab["cls"],
            "alphas": _pic.features_of(float(lab.get("symbol_rate_hz") or 0.0),
                                       float(lab.get("carrier_offset_hz") or 0.0),
                                       bool(c.conjugate) if c else False)}


def run(rf=None, profile: str = "rtlsdr_2400000_cu8", *,
        classes=DEFAULT_CLASSES, snrs_db=DEFAULT_SNRS, trials: int = 10,
        noise_trials: int = 40, pfa: float = 0.05, waterfall=None,
        cyclic_model=None, fuser=None, window_seconds: float | None = None,
        seed: int = 0, out_dir=None, progress=None, finders=None,
        make_signal=None, make_noise=None, fs: float | None = None) -> dict:
    """Run the measurement (module docstring). `finders`, `make_signal` and
    `make_noise` are for tests: a Finders-like object with `.run(x, fs,
    center)` and `.present`, `make_signal(cls, snr, offset) -> (x, label)`,
    `make_noise() -> x`."""
    from atk_diffusion import profiles as _profiles
    t_start = time.time()
    pid = str(profile)
    prof = (_profiles.load_profile(rf, pid) if rf is not None
            else _profiles.new_profile(pid))
    fs = float(fs or prof.sample_rate)
    secs = float(window_seconds or prof.stft.tile_seconds)
    n = int(round(secs * fs))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), SEED_SALT]))
    rx_words = "supplied by the caller"
    if make_signal is None or make_noise is None:
        sig, noi, rx_words = _default_signal(prof, fs, n, rng)
        make_signal = make_signal or sig
        make_noise = make_noise or noi
    if finders is None:
        finders = F.Finders(prof, waterfall, cyclic_model)
    fz = None
    if fuser is not None:
        fz = fuser if hasattr(fuser, "fuse") else F.Fuser.load(fuser, pid)
    present = tuple(finders.present)
    methods = [m for m in METHODS if m in present or (m == "fuser" and fz)]
    span = (-fs / 2.0, fs / 2.0)
    total = noise_trials + len(classes) * len(snrs_db) * trials
    done = 0

    def tick(what):
        nonlocal done
        done += 1
        if progress is not None:
            progress(f"{what} [{int(100 * done / max(total, 1))}%]")

    noise = {m: [] for m in methods}
    for k in range(int(noise_trials)):
        x = make_noise()
        dets = finders.run(x, fs, 0.0)
        sc = method_scores(dets, fz, span, 0.0, None, present)
        for m in methods:
            noise[m].append(sc.get(m, -math.inf))
        tick(f"noise window {k + 1}/{noise_trials}")
    thr = {m: threshold_for(noise[m], pfa) for m in methods}
    curves = {m: {} for m in methods}
    skipped = {}
    for cls in classes:
        for m in methods:
            curves[m][cls] = []
        for snr in snrs_db:
            hits = {m: 0 for m in methods}
            ran = 0
            for k in range(int(trials)):
                off = float(rng.uniform(-0.35, 0.35) * fs)
                try:
                    x, lab = make_signal(cls, float(snr), off)
                except Exception as e:                      # noqa: BLE001
                    skipped[cls] = f"{type(e).__name__}: {e}"
                    log.warning("class %s skipped", cls, exc_info=True)
                    break
                tr = truth_of(lab, fs)
                dets = finders.run(x, fs, 0.0)
                sc = method_scores(dets, fz, span, 0.0, tr, present)
                for m in methods:
                    if sc.get(m, -math.inf) >= thr[m][0]:
                        hits[m] += 1
                ran += 1
                tick(f"{cls} at {snr:+g} dB, window {k + 1}/{trials}")
            if cls in skipped:
                break
            for m in methods:
                curves[m][cls].append(hits[m] / ran if ran else None)
        if cls in skipped:
            for m in methods:
                curves[m].pop(cls, None)
    from atk_diffusion.experiments.weak_burst import snr_at_pd
    snrs = [float(s) for s in snrs_db]
    at = {m: {c: {"pd50": snr_at_pd(snrs, v, 0.5), "pd90": snr_at_pd(snrs, v, 0.9)}
              for c, v in curves[m].items()} for m in methods}
    mean_pd = {m: _mean_pd(curves[m]) for m in methods}
    result = {
        "experiment": NAME, "profile": pid, "sample_rate": fs,
        "window_seconds": secs, "pfa": float(pfa), "trials": int(trials),
        "noise_trials": int(noise_trials), "snrs_db": snrs,
        "classes": [c for c in classes if c not in skipped],
        "skipped_classes": skipped, "methods": methods,
        "method_words": {m: F.FINDER_WORDS[m] for m in methods},
        "thresholds": {m: {"threshold": thr[m][0], "realised_pfa": thr[m][1]}
                       for m in methods},
        "curves": curves, "snr_at": at, "mean_pd": mean_pd,
        "receiver": rx_words,
        "finder_errors": dict(getattr(finders, "errors", {}) or {}),
        "models": {"waterfall": str(waterfall or ""),
                   "cyclic_model": str(cyclic_model or ""),
                   "fuser": str(getattr(fz, "name", "") or fuser or "")},
        "held_out": f"windows generated here from seed {seed} salted with "
                    f"{SEED_SALT:#x}; no dataset builder uses that salt",
        "seconds": round(time.time() - t_start, 1),
    }
    result["verdict"] = verdict(result)
    if out_dir is not None or rf is not None:
        try:
            result["reports"] = [str(p) for p in write(rf, pid, result, out_dir)
                                 if p is not None]
            result["files"] = list(result["reports"])      # what the CLI lists
        except Exception:                                   # noqa: BLE001
            log.error("the cyclic experiment's report could not be written",
                      exc_info=True)
    return result


def _mean_pd(per_class: dict) -> float | None:
    vals = [v for vs in per_class.values() for v in vs if v is not None]
    return float(np.mean(vals)) if vals else None


def verdict(result: dict) -> list[str]:
    """Two sentences, written honestly either way."""
    mp = result.get("mean_pd") or {}
    out = []
    c, cl = mp.get("cyclic"), mp.get("cyclic_learned")
    if cl is None:
        out.append("The learned cyclic finder was not measured: no cyclic "
                   "finder model was given.")
    elif c is None:
        out.append(f"The learned cyclic finder averaged Pd {cl:.2f}; the "
                   "non-learned cyclic proposer was not run, so there is "
                   "nothing to compare it with.")
    elif cl > c + 0.02:
        out.append(f"The learned cyclic finder ADDS something over the "
                   f"non-learned cyclic proposer: mean Pd {cl:.2f} against "
                   f"{c:.2f} at the same false-alarm rate.")
    else:
        out.append(f"The learned cyclic finder adds NOTHING over the "
                   f"non-learned cyclic proposer here: mean Pd {cl:.2f} "
                   f"against {c:.2f} at the same false-alarm rate.")
    fu = mp.get("fuser")
    singles = {m: v for m, v in mp.items() if m != "fuser" and v is not None}
    if fu is None:
        out.append("The fuser was not measured: no fuser model was given.")
    elif not singles:
        out.append(f"The fuser averaged Pd {fu:.2f}; no single finder was "
                   "measured beside it.")
    else:
        best = max(singles, key=singles.get)
        if fu > singles[best] + 0.02:
            out.append(f"The fuser BEATS the best single finder "
                       f"({F.FINDER_WORDS[best]}): mean Pd {fu:.2f} against "
                       f"{singles[best]:.2f}.")
        else:
            out.append(f"The fuser does NOT beat the best single finder "
                       f"({F.FINDER_WORDS[best]}): mean Pd {fu:.2f} against "
                       f"{singles[best]:.2f}.")
    return out


def report_lines(result: dict) -> list[str]:
    lines = list(result.get("verdict") or [])
    for m in result.get("methods") or []:
        th = result["thresholds"][m]
        mp = result["mean_pd"].get(m)
        lines.append(f"{F.FINDER_WORDS[m]}: mean Pd "
                     f"{'n/a' if mp is None else f'{mp:.2f}'}, realised "
                     f"false-alarm rate {th['realised_pfa']:.3f}")
    if result.get("skipped_classes"):
        lines.append("skipped: " + "; ".join(f"{k} ({v})" for k, v in
                                             result["skipped_classes"].items()))
    return lines


def write(rf, profile: str, result: dict, out_dir=None):
    from atk_diffusion.experiments import weak_burst as W
    d = Path(out_dir) if out_dir is not None else W.report_dir(rf, profile, NAME)
    d.mkdir(parents=True, exist_ok=True)
    detail = ["| method | class | " + " | ".join(f"{s:+g} dB" for s in
                                                 result["snrs_db"]) + " |",
              "|---|---|" + "---|" * len(result["snrs_db"])]
    for m in result["methods"]:
        for c, v in result["curves"][m].items():
            detail.append(f"| {m} | {c} | " + " | ".join(
                "—" if p is None else f"{p:.2f}" for p in v) + " |")
    md, js, det = W.write_report(d, NAME, result, report_lines(result), detail, rf=rf)
    cv = d / "curves.json"
    cv.write_text(json.dumps(W._clean({k: result[k] for k in (
        "profile", "snrs_db", "classes", "methods", "method_words", "curves",
        "thresholds", "mean_pd", "verdict", "pfa", "receiver", "held_out")}),
        indent=2), encoding="utf-8")
    return md, js, det, cv
