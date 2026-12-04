# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The measurement that decides (ATK multi-waterfall plan, M7).

Pd against SNR at a FIXED false-alarm rate, per class, on held-out windows
(a seed salt no dataset builder uses), for every method the plan built:

  energy_<k>x       the band's energy over a KNOWN floor, integrated k windows
  accumulated_<k>x  the calming cyclic accumulator's significance at the
                    class's own cycle frequency (symbol rate; for BPSK-class
                    also the conjugate carrier line), k windows of dwell —
                    Pd against SNR against TIME ON CHANNEL
  learned / stack / fuser   the trained finders, through `cyclic_snr` when
                    their models are given (merged under their names)
  xcorr             the coherent pair against one receiver (`detect.xcorr`)
  breathe           the occupied-bandwidth error of breathing, against SNR
  dehop             the dehopped record's significance over the best hop's

Every method's threshold comes from the SAME noise windows of its own
statistic, so the false-alarm rate is honest and equal. Energy is given the
same dwell as the accumulator: time is a lever for both, and the verdict
says which one it serves better. The verdict sentences are written either
way — "this adds nothing" is a result.

    r = run(rf, profile, classes=("dmr", "bpsk", "qpsk"), dwells=(1, 4, 16))
    r["verdict"], r["snr_at"], r["curves"]
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from atk_diffusion.detect import significance as _sig

log = logging.getLogger(__name__)

NAME = "multi_waterfall"
SEED_SALT = 0x4D57          # "MW": no dataset builder uses it
FS = 48_000.0
DEFAULT_CLASSES = ("dmr", "bpsk", "qpsk")
DEFAULT_SNRS = (-27, -24, -21, -18, -15, -12, -9, -6, -3, 0)
DEFAULT_DWELLS = (1, 4, 16)

#: (symbol rate, occupied bandwidth, kind, conjugate feature?)
CLASS_SPECS = {"dmr": (4_800.0, 8_300.0, "c4fm", False),
               "p25": (4_800.0, 8_100.0, "c4fm", False),
               "bpsk": (4_800.0, 6_480.0, "bpsk", True),
               "qpsk": (4_800.0, 6_480.0, "qpsk", False)}


def _rrc(beta, sps, span=10):
    n = np.arange(-span * sps // 2, span * sps // 2 + 1) / float(sps)
    h = np.empty(n.size)
    for i, t in enumerate(n):
        if abs(t) < 1e-12:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif abs(abs(4 * beta * t) - 1) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                        + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = ((np.sin(np.pi * t * (1 - beta)) + 4 * beta * t * np.cos(np.pi * t * (1 + beta)))
                    / (np.pi * t * (1 - (4 * beta * t) ** 2)))
    return h / np.sqrt(np.sum(h ** 2))


def make_signal(cls: str, n: int, rng, fc: float = 1_200.0) -> np.ndarray:
    """Unit-power class stand-in at FS with carrier offset fc."""
    rate, _bw, kind, _c = CLASS_SPECS[cls]
    sps = int(round(FS / rate))
    nsym = n // sps + 24
    if kind == "c4fm":
        sym = rng.choice([-3.0, -1.0, 1.0, 3.0], nsym)
        up = np.repeat(sym, sps)
        k = np.arange(-4 * sps, 4 * sps + 1) / sps
        h = np.sinc(k) * np.cos(np.pi * 0.2 * k) / np.maximum(1 - (0.4 * k) ** 2, 1e-3)
        f = np.convolve(up, h / h.sum(), mode="same") * 600.0
        x = np.exp(2j * np.pi * np.cumsum(f) / FS)[:n]
    else:
        a = (rng.choice([-1.0, 1.0], nsym).astype(complex) if kind == "bpsk" else
             (rng.choice([-1, 1], nsym) + 1j * rng.choice([-1, 1], nsym)) / np.sqrt(2))
        up = np.zeros(nsym * sps, complex)
        up[::sps] = a
        x = np.convolve(up, _rrc(0.35, sps), mode="same")[:n]
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    return x * np.exp(2j * np.pi * fc * np.arange(n) / FS)


def _noise(rng, n):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)


def energy_stat(x: np.ndarray, fc: float, bw: float, nfft: int = 256) -> float:
    """The band's mean power over a KNOWN floor (unit complex noise → 1 per
    bin); the band is the class's occupied bandwidth around its carrier."""
    m = x.size // nfft
    P = np.mean(np.abs(np.fft.fft(x[: m * nfft].reshape(m, nfft) * np.hanning(nfft), axis=1)) ** 2,
                axis=0) / np.sum(np.hanning(nfft) ** 2)
    f = np.fft.fftfreq(nfft, 1 / FS)
    band = np.abs(f - fc) <= bw / 2
    return float(P[band].mean())


def cyclic_stat(x: np.ndarray, cls: str, fc: float, segment: int = 8192) -> float:
    """The accumulator's significance at the class's own cycle frequency
    (± 1 bin): the symbol rate, and for BPSK-class also 2·fc conjugate."""
    from atk_diffusion.cyclo import accumulate as A
    rate, _bw, _k, conj = CLASS_SPECS[cls]
    seg = int(min(segment, 2 ** int(math.log2(max(256, x.size // 2)))))
    acc = A.CyclicAccumulator(FS, A.AccumulatorGeometry(segment=seg, conj=conj))
    acc.push(x)
    st = acc.state(features=False)
    a = st.alphas
    j = int(np.argmin(np.abs(a - rate)))
    best = float(st.significance[0, 0, max(0, j - 1):j + 2].max())
    if conj:
        j = int(np.argmin(np.abs(a - 2 * fc)))
        best = max(best, float(st.significance[0, 1, max(0, j - 1):j + 2].max()))
    return best


def run(rf=None, profile: str = "rtlsdr_2400000_cu8", *, classes=DEFAULT_CLASSES,
        snrs_db=DEFAULT_SNRS, dwells=DEFAULT_DWELLS, window_s: float = 1.0,
        trials: int = 10, noise_trials: int = 40, pfa: float = 0.05, seed: int = 0,
        learned: dict | None = None, xcorr: bool = True, breathe: bool = True,
        dehop: bool = False, out_dir=None, progress=None) -> dict:
    """Run the measurement (module docstring). `learned`: {"waterfall",
    "cyclic_model", "fuser"} model folders for `cyclic_snr` (the stack
    finder goes in as "waterfall")."""
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), SEED_SALT]))
    n1 = int(window_s * FS)
    methods = [f"{kind}_{k}x" for k in dwells for kind in ("energy", "accumulated")]
    fc = 1_200.0

    def stats(x, cls):
        out = {}
        rate, bw, _k, _c = CLASS_SPECS[cls]
        for k in dwells:
            y = x[: k * n1]
            out[f"energy_{k}x"] = energy_stat(y, fc, bw)
            out[f"accumulated_{k}x"] = cyclic_stat(y, cls, fc)
        return out

    nmax = max(dwells) * n1
    thr = {}
    for cls in classes:                     # thresholds per class (the band differs)
        null = {m: [] for m in methods}
        for _ in range(int(noise_trials)):
            for m, v in stats(_noise(rng, nmax), cls).items():
                null[m].append(v)
        thr[cls] = {m: float(np.quantile(null[m], 1 - pfa)) for m in methods}
        if progress:
            progress(f"thresholds for {cls}")
    curves = {m: {c: [] for c in classes} for m in methods}
    for cls in classes:
        _rate, bw, _k, _c = CLASS_SPECS[cls]
        for snr in snrs_db:
            amp = math.sqrt(10 ** (snr / 10) * bw / FS)          # in-band SNR
            hits = {m: 0 for m in methods}
            for _ in range(int(trials)):
                x = amp * make_signal(cls, nmax, rng, fc) + _noise(rng, nmax)
                for m, v in stats(x, cls).items():
                    hits[m] += int(v > thr[cls][m])
            for m in methods:
                curves[m][cls].append(hits[m] / trials)
            if progress:
                progress(f"{cls} at {snr:+g} dB")
    from atk_diffusion.experiments.weak_burst import snr_at_pd

    def at50(v):
        r = snr_at_pd([float(s) for s in snrs_db], v, 0.5)
        return r.get("snr_db") if isinstance(r, dict) else r
    snr_at = {m: {c: at50(v) for c, v in curves[m].items()} for m in methods}
    floor_hit = sorted({m for m in methods for v in curves[m].values() if v and v[0] >= 0.5})
    result = {"experiment": NAME, "profile": str(profile), "sample_rate": FS,
              "window_seconds": window_s, "dwells": list(dwells), "pfa": pfa,
              "trials": trials, "noise_trials": noise_trials,
              "snrs_db": [float(s) for s in snrs_db], "classes": list(classes),
              "methods": methods, "curves": curves, "snr_at": snr_at,
              "colours": {m: _sig.METHOD_COLOURS["energy" if m.startswith("energy")
                                                 else "accumulated"] for m in methods},
              "held_out": f"windows from seed {seed} salted with {SEED_SALT:#x}",
              "at_lowest_snr": floor_hit}
    if learned and any(learned.values()):
        try:
            from atk_diffusion.experiments import cyclic_snr as CS
            cr = CS.run(rf, profile, snrs_db=tuple(snrs_db), trials=trials,
                        noise_trials=noise_trials, pfa=pfa, **learned, seed=seed)
            for m in cr["methods"]:
                if m in ("waterfall", "cyclic_learned", "fuser"):
                    name = {"waterfall": "learned_or_stack", "cyclic_learned": "cyclic_learned",
                            "fuser": "fused"}[m]
                    result["methods"].append(name)
                    result["curves"][name] = cr["curves"][m]
                    result["snr_at"][name] = {c: v.get("pd50", {}).get("snr_db") if isinstance(
                        v.get("pd50"), dict) else v.get("pd50") for c, v in cr["snr_at"][m].items()}
            result["learned_note"] = "the learned finders come from cyclic_snr on its own classes"
        except Exception as e:                                    # noqa: BLE001
            log.warning("the learned finders could not be measured", exc_info=True)
            result["learned_note"] = f"not measured: {type(e).__name__}: {e}"
    if xcorr:
        from atk_diffusion.detect import xcorr as X
        r = X.simulate_pd(np.arange(-24, -13, 1.0), X.PairSim(rho=0.0), trials=max(40, trials * 6),
                          noise_trials=max(200, noise_trials * 10), seed=seed)
        result["xcorr"] = r
    if breathe:
        from atk_diffusion.cyclo import breathe as B
        err = []
        for snr in snrs_db:
            x = math.sqrt(10 ** (snr / 10) * 6_480.0 / FS) * make_signal("qpsk", 60 * n1, rng, fc)
            b = B.breathe(x + _noise(rng, x.size), FS, 4_800.0, nfft=256)
            occ = b.best.get("occupied_hz")
            err.append(None if occ is None else abs(occ / 6_480.0 - 1.0))
        result["breathe"] = {"snrs_db": [float(s) for s in snrs_db], "bandwidth_error": err,
                             "dwell_s": 60 * window_s, "class": "qpsk RRC 0.35"}
    if dehop:
        try:
            from atk_diffusion.cyclo import hops as Hh
            result["dehop"] = _dehop_gain(Hh, rng)
        except Exception as e:                                    # noqa: BLE001
            log.warning("dehop measurement failed", exc_info=True)
            result["dehop"] = {"error": str(e)}
    result["verdict"] = verdict(result)
    result["seconds"] = round(time.time() - t0, 1)
    if out_dir is not None or rf is not None:
        try:
            result["reports"] = [str(p) for p in write(rf, profile, result, out_dir)]
            result["files"] = list(result["reports"])        # what the CLI lists
        except Exception:                                         # noqa: BLE001
            log.error("the multi-waterfall report could not be written", exc_info=True)
    return result


def _dehop_gain(Hh, rng) -> dict:
    fs = 400_000.0
    n = int(fs * 8)
    hopset = [k * 25e3 for k in range(-6, 7) if k != 0]
    x = np.zeros(n, complex)
    dwell = int(fs / 50)
    sps = 80
    for s0 in range(0, n - dwell + 1, dwell):
        a = rng.choice([-1.0, 1.0], dwell // sps + 2).astype(complex)
        up = np.zeros((dwell // sps + 2) * sps, complex)
        up[::sps] = a
        seg = np.convolve(up, _rrc(0.35, sps), mode="same")[:dwell]
        seg /= np.sqrt(np.mean(np.abs(seg) ** 2))
        fcx = float(rng.choice(hopset))
        x[s0:s0 + dwell] = (math.sqrt(2 * 6750 / fs) * seg
                            * np.exp(2j * np.pi * fcx * (s0 + np.arange(dwell)) / fs))
    x += _noise(rng, n)
    rep = Hh.hop_survey(x.astype(np.complex64), fs, 25e3)
    return {"rate_hz": rep.rate_hz, "hops": len(rep.hops), "dehop_significance": rep.dehop_significance,
            "best_single_hop": rep.best_single_hop_significance,
            "gain": rep.dehop_significance - rep.best_single_hop_significance,
            "words": rep.words()}


def _mean(d: dict):
    v = [x for x in d.values() if x is not None]
    return float(np.mean(v)) if v else None


def _pair_means(da: dict, db: dict) -> tuple:
    """Means over the classes where BOTH curves reached Pd 0.5 (a class one
    method never reaches would otherwise bias the comparison)."""
    common = [c for c in da if da.get(c) is not None and db.get(c) is not None]
    if not common:
        return None, None, []
    return (float(np.mean([da[c] for c in common])),
            float(np.mean([db[c] for c in common])), common)


def verdict(r: dict) -> list:
    """The sentences, written either way."""
    out = []
    at = r["snr_at"]
    if int(r.get("trials", 0)) < 10:
        out.append(f"Only {r.get('trials')} trials a point: these curves are a smoke test, "
                   "not a result — run the Normal preset before quoting a number.")
    for k in r["dwells"]:
        e, a, common = _pair_means(at.get(f"energy_{k}x", {}), at.get(f"accumulated_{k}x", {}))
        never = [c for c, v in at.get(f"accumulated_{k}x", {}).items() if v is None]
        if never:
            out.append(f"At {k}× dwell the cyclic accumulator never reached Pd 0.5 for "
                       f"{', '.join(never)} in the SNRs tried.")
        if e is None or a is None:
            out.append(f"At {k}× dwell one of energy / accumulated never reached Pd 0.5 in "
                       "the SNRs tried — widen the SNR range before reading anything into it.")
            continue
        if a < e - 0.5:
            out.append(f"At {k}× dwell the cyclic accumulator reaches Pd 0.5 {e - a:.1f} dB below "
                       f"energy with a known floor ({a:+.1f} against {e:+.1f} dB, mean over classes).")
        elif a > e + 0.5:
            out.append(f"At {k}× dwell energy with a known floor beats the cyclic accumulator by "
                       f"{a - e:.1f} dB ({e:+.1f} against {a:+.1f} dB over {', '.join(common)}): "
                       "the cyclic channel's worth here is identification and immunity to a "
                       "wrong floor, not sensitivity.")
        else:
            out.append(f"At {k}× dwell energy and the cyclic accumulator are level ({e:+.1f} / "
                       f"{a:+.1f} dB).")
    if r.get("at_lowest_snr"):
        out.append("Caution: " + ", ".join(r["at_lowest_snr"]) + " already passed Pd 0.5 at the "
                   "lowest SNR tried, so their numbers are upper bounds — extend --snrs lower.")
    d = r["dwells"]
    if len(d) > 1:
        a0, a1, _c = _pair_means(at.get(f"accumulated_{d[0]}x", {}),
                                 at.get(f"accumulated_{d[-1]}x", {}))
        if a0 is not None and a1 is not None:
            th = 2.5 * math.log10(d[-1] / d[0])
            out.append(f"Time on channel: {d[0]}× → {d[-1]}× dwell moved the accumulator's Pd-0.5 "
                       f"point by {a0 - a1:.1f} dB (incoherent theory ≈ {th:.1f} dB of input SNR).")
    for name in ("learned_or_stack", "cyclic_learned", "fused"):
        if name in at:
            v = _mean(at[name])
            out.append(f"{name}: Pd 0.5 at {v:+.1f} dB (mean)." if v is not None
                       else f"{name}: never reached Pd 0.5 — it adds nothing measurable here.")
    if "xcorr" in r:
        out.append(r["xcorr"]["words"])
    if "breathe" in r:
        e = [x for x in r["breathe"]["bandwidth_error"] if x is not None]
        if e:
            out.append(f"Breathing: occupied-bandwidth error {min(e) * 100:.0f}–{max(e) * 100:.0f} % "
                       f"over the SNRs where a clock was found ({r['breathe']['dwell_s']:.0f} s).")
    if "dehop" in r and "gain" in r["dehop"]:
        out.append(f"Dehop: the stitched record scores {r['dehop']['gain']:.1f} above the best "
                   "single hop.")
    return out


def write(rf, profile: str, result: dict, out_dir=None) -> list:
    from atk_diffusion.experiments import weak_burst as W
    d = Path(out_dir) if out_dir is not None else W.report_dir(rf, profile, NAME)
    d.mkdir(parents=True, exist_ok=True)
    detail = ["| method | class | " + " | ".join(f"{s:+g} dB" for s in result["snrs_db"]) + " |",
              "|---|---|" + "---|" * len(result["snrs_db"])]
    for m in result["methods"]:
        for c, v in result["curves"].get(m, {}).items():
            detail.append(f"| {m} | {c} | " + " | ".join("—" if p is None else f"{p:.2f}"
                                                        for p in v) + " |")
    md, js, det = W.write_report(d, NAME, result, result["verdict"], detail, rf=rf)
    cv = d / "curves.json"
    cv.write_text(json.dumps(W._clean({k: result.get(k) for k in (
        "profile", "snrs_db", "classes", "methods", "curves", "snr_at", "colours",
        "dwells", "verdict", "pfa", "held_out", "xcorr", "breathe", "dehop",
        "at_lowest_snr")}), indent=2),
        encoding="utf-8")
    return [md, js, det, cv]
