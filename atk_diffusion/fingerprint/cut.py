# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Fingerprints from a CUT — the route "fingerprint — add to the library or
match against it" (plan C1; DETECTION_DESIGN §4.2 step 4).

The measurements (`features.extract`) and the library with its honest
UNKNOWN (`library.EmitterLibrary`) are built; this is the step that takes a
cut folder to them, and back to the operator in words:

    fingerprint_of(cf)            the cut's Fingerprint (MEASURED tier)
    add_cut(rf, cf, label)        enrol: to the emitter named `label` when
                                  one exists through this receiver, else a
                                  new one; a sighting is recorded
    match_cut(rf, cf)             [(label, score, why)], nearest first, an
                                  UNKNOWN row first when nothing is close

HONEST SCORES. `score` is how far INSIDE the library's threshold the
distance falls: 1 − distance / threshold, clipped to 0..1 — 0 at the
threshold or beyond. It is not a probability, and `why` says what it is,
which features drove it, the SNR, how many observations the emitter has,
whether the threshold was calibrated on real radios, and every feature the
cut could not give.

THE OPEN-SET CHECK. BUILD_STATUS's honest limit: on simulated radios a
stranger was matched as a known radio — the RMS z-score hides one feature
that is far off. `match_cut` therefore turns a match into UNKNOWN when any
single shared feature is more than `Z_FEATURE_MAX` spreads from the
emitter, and says which feature. A match stays a PROPOSAL either way
(provenance "proposed"): only a decode of the radio's own identity
confirms who it is.

Training the learned, channel-resilient fingerprint (`learn.fingerprint`)
at full size waits on Bill's GPU; this route is the classical half.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from atk_diffusion.fingerprint import features as _F
from atk_diffusion.fingerprint import library as _L

log = logging.getLogger("atk_diffusion.fingerprint.cut")

#: One shared feature further than this many spreads from the emitter makes
#: the match UNKNOWN, whatever the RMS distance says.
Z_FEATURE_MAX = 6.0
#: Candidates returned besides the nearest.
MAX_ROWS = 5


class FingerprintRefused(ValueError):
    """The cut cannot be fingerprinted or matched; the message says why."""


def _centre(meta: dict) -> float | None:
    c = float((meta.get("captures") or [{}])[0].get("core:frequency", 0.0) or 0.0)
    return c or None


def _bandwidth(analysis: dict) -> float:
    m = analysis.get("measurements") or {}
    bw = float((m.get("occupied_bandwidth") or {}).get("value_hz") or 0.0)
    if not bw:
        box = (analysis.get("cut") or {}).get("box") or {}
        bw = abs(float(box.get("f_hi_hz", 0) or 0) - float(box.get("f_lo_hz", 0) or 0))
    return bw


def fingerprint_of(cf, input_name: str = "original", symbol_rate: float | None = None):
    """The cut's fingerprint, at the cut's own rate (the box at 0 Hz)."""
    iq, fs, meta = cf.load(input_name)
    x = iq if np.ndim(iq) == 1 else iq[0]
    a = cf.analysis
    if symbol_rate is None:
        sr = (a.get("measurements") or {}).get("symbol_rate") or {}
        symbol_rate = float(sr["value_hz"]) if sr.get("known") and sr.get("value_hz") else None
    bw = _bandwidth(a) or 0.0
    chan_bw = max(bw, 1_000.0)
    spacing = max(1.25 * chan_bw, chan_bw + 1_000.0)
    if 2.5 * spacing > float(fs):
        spacing = float(fs) / 2.5
        chan_bw = min(chan_bw, 0.8 * spacing)
    try:
        fp = _F.extract(x, float(fs), _centre(meta), symbol_rate=symbol_rate,
                        channel_bw=chan_bw, channel_spacing=spacing,
                        profile=cf.profile)
    except ValueError as exc:
        raise FingerprintRefused(f"this cut cannot be fingerprinted: {exc}") from None
    tier = str(meta.get("global", {}).get("atk:tier", "record"))
    if tier != "record":
        fp.notes.append(f"measured on a {tier.upper()} signal, not on the record — "
                        "a cleaned signal's imperfections are partly the cleaner's")
    return fp


def _when(cf) -> str:
    epoch = (cf.analysis.get("cut") or {}).get("epoch")
    if epoch:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(epoch)))
    return (cf.analysis.get("cut") or {}).get("cut_at", "") or ""


def _measured_words(fp) -> str:
    got = [n for n in _F.NAMES if fp.values.get(n) is not None]
    miss = [n for n in _F.NAMES if fp.values.get(n) is None]
    return (f"{len(got)} of {len(_F.NAMES)} features measured"
            + (f" (not measurable here: {', '.join(miss)})" if miss else ""))


def add_cut(rf, cf, label: str, *, input_name: str = "original",
            emitter_id: str | None = None, who: str = "") -> dict:
    """Enrol the cut. `label` names the radio ("Bill's handheld A"): an
    emitter of that name through this receiver gets the observation, else a
    new emitter is made with it."""
    label = str(label or "").strip()
    if not label and not emitter_id:
        raise FingerprintRefused("name the radio to add it to the library "
                                 "(e.g. \"handheld A\")")
    fp = fingerprint_of(cf, input_name)
    lib = _L.EmitterLibrary(rf)
    if not emitter_id and label:
        for em in lib.emitters.values():
            if em.profile == fp.profile and em.name.lower() == label.lower():
                emitter_id = em.emitter_id
                break
    try:
        eid = lib.add(fp, emitter_id, name=label, when=_when(cf))
    except ValueError as exc:
        raise FingerprintRefused(str(exc)) from None
    lib.add_sighting(eid, _when(cf) or None, None, None, _centre(cf.load(input_name)[2]),
                     distance=None, profile=fp.profile, cut=cf.path.name, by=who or "")
    where = lib.save()
    em = lib.emitters[eid]
    words = (f"added to {em.name or eid} ({eid}) — now {em.observations()} "
             f"observation(s); {_measured_words(fp)}; SNR {fp.snr_db:.1f} dB")
    log.info("fingerprint: %s from %s", words, cf.path.name)
    return {"emitter_id": eid, "name": em.name, "observations": em.observations(),
            "fingerprint": fp.to_json(), "library": where, "words": words,
            "tier": "measured", "notes": list(fp.notes)}


def _why(lib, fp, eid: str, d: float, thr: float, k: int, z: dict) -> str:
    em = lib.emitters[eid]
    top = sorted(z.items(), key=lambda kv: -abs(kv[1]))[:3]
    drivers = ", ".join(f"{n} {v:+.1f}σ" for n, v in top) or "no feature in common"
    cal = lib.calibration or {}
    if cal.get("unknown_rejected") is not None:
        cal_w = (f"threshold calibrated: {100 * cal.get('known_accepted', 0):.0f} % of "
                 f"known radios accepted, {100 * cal['unknown_rejected']:.0f} % of "
                 "strangers rejected")
    elif cal.get("known_accepted") is not None:
        cal_w = "threshold calibrated on known radios only — stranger rejection not measured"
    else:
        cal_w = ("threshold NOT calibrated on real radios (chi-square default) — "
                 "strangers may match; treat as a proposal")
    return (f"distance {d:.2f} against threshold {thr:.2f} over {k} feature(s); "
            f"largest differences {drivers}; {em.observations()} observation(s) of "
            f"{em.name or eid}; SNR {fp.snr_db:.1f} dB; {cal_w}")


def match_cut(rf, cf, *, input_name: str = "original", record: bool = True) -> dict:
    """Match the cut against the library. Returns {"rows": [(label, score,
    why)], "match": Match fields, "words", "fingerprint"}. The first row is
    the answer: UNKNOWN when nothing is close (or the open-set check
    fails), else the proposed emitter."""
    fp = fingerprint_of(cf, input_name)
    lib = _L.EmitterLibrary(rf)
    try:
        m = lib.match(fp)
    except _L.ProfileRefused as exc:
        raise FingerprintRefused(str(exc)) from None
    rows: list[tuple] = []
    if not m.candidates:
        rows.append((_L.UNKNOWN, 0.0, m.words or "nothing to match against"))
        words = f"UNKNOWN — {m.words}" if m.words else "UNKNOWN"
        return {"rows": rows, "words": words, "match": m.__dict__,
                "fingerprint": fp.to_json(), "tier": "proposed"}
    thr = float(m.threshold)
    answer_id = m.emitter_id
    open_set = ""
    if answer_id != _L.UNKNOWN:
        z = lib.feature_z(fp, answer_id)
        far = [(n, v) for n, v in z.items() if abs(v) > Z_FEATURE_MAX]
        if far:
            n, v = max(far, key=lambda kv: abs(kv[1]))
            open_set = (f"UNKNOWN by the open-set check: {n} is {v:+.1f} spreads "
                        f"from {m.name or answer_id} (more than {Z_FEATURE_MAX:g}), "
                        "although the overall distance was inside the threshold")
            answer_id = _L.UNKNOWN
    if answer_id == _L.UNKNOWN:
        rows.append((_L.UNKNOWN, 0.0, open_set or m.words))
    for eid, name, d in m.candidates[:MAX_ROWS]:
        z = lib.feature_z(fp, eid)
        k = len(z)
        score = max(0.0, min(1.0, 1.0 - d / thr)) if math.isfinite(thr) and thr > 0 else 0.0
        rows.append((name or eid, round(score, 3), _why(lib, fp, eid, d, thr, k, z)))
    if answer_id == _L.UNKNOWN:
        words = open_set or m.words
    else:
        words = m.words + " — a PROPOSAL: only a decode of the radio's own identity confirms it"
    if record and answer_id != _L.UNKNOWN:
        lib.add_sighting(answer_id, _when(cf) or None, None, None, _centre(cf.load(input_name)[2]),
                         distance=float(m.distance), profile=fp.profile, cut=cf.path.name)
        lib.save()
    log.info("fingerprint match on %s: %s", cf.path.name, words)
    return {"rows": rows, "words": words, "answer": answer_id,
            "match": {"emitter_id": m.emitter_id, "name": m.name, "distance": m.distance,
                      "threshold": m.threshold, "features_compared": m.features_compared,
                      "words": m.words},
            "open_set": open_set, "fingerprint": fp.to_json(), "tier": "proposed",
            "notes": list(fp.notes)}
