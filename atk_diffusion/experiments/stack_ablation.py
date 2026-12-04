# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The stack finder's ablation — what each channel is worth (ATK
multi-waterfall plan, M4).

Stacking views of the same samples creates no new information; it lets the
network SEE structure the energy picture hides. Every channel therefore has
to earn its place: the stack finder is retrained (Quick preset) with one
channel removed at a time, each model is measured at a fixed false-alarm
rate (`experiments.cyclic_snr` with that model as the learned finder), and
the table says, per channel, how many dB of SNR at Pd 0.5 the full stack
loses without it. A channel whose removal costs nothing (within the
measurement's own spread) is SAID to add nothing.

    plan = ablation_plan(profile, dataset, channels, preset="quick")
    # … ATK runs plan["jobs"] (train) then plan["measure"] (one per model) …
    table = ablation_table(full_result, {channel: result_without_it, …})
    write_table(table, out_dir)
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

log = logging.getLogger(__name__)

PRESETS = {"quick": {"epochs": 2, "trials": 3, "scenes": 8},
           "normal": {"epochs": 24, "trials": 10, "scenes": 200},
           "thorough": {"epochs": 48, "trials": 30, "scenes": 600}}

#: A loss smaller than this (dB at Pd 0.5) is within the measurement's
#: spread at the Quick preset and is reported as "adds nothing measurable".
NOTHING_DB = 1.0


def ablation_plan(profile: str, dataset: str, channels: list, preset: str = "quick",
                  name: str = "stack") -> dict:
    """The training commands (the full stack, then one per channel left out)
    and the measurement each model gets — toolkit command lines after
    `atkdiff`, for ATK's job door."""
    p = PRESETS[preset]
    jobs = [{"model": f"{name}_full", "drop": None,
             "args": ["train", "proposer_stack", "--profile", profile, "--dataset", dataset,
                      "--name", f"{name}_full", "--epochs", str(p["epochs"])]}]
    for c in channels:
        jobs.append({"model": f"{name}_no_{c}", "drop": c,
                     "args": ["train", "proposer_stack", "--profile", profile,
                              "--dataset", dataset, "--name", f"{name}_no_{c}",
                              "--epochs", str(p["epochs"]), "--drop-channel", c]})
    measure = [{"model": j["model"],
                "args": ["experiment", "cyclic-snr", "--profile", profile,
                         "--trials", str(p["trials"]), "--waterfall", j["model"]]}
               for j in jobs]
    return {"preset": preset, "channels": list(channels), "jobs": jobs,
            "measure": measure}


def _pd50(result: dict, method: str = "waterfall") -> float | None:
    at = (result.get("snr_at") or {}).get(method) or {}
    vals = [v.get("pd50") for v in at.values() if v.get("pd50") is not None]
    return float(sum(vals) / len(vals)) if vals else None


def ablation_table(full: dict, without: dict, method: str = "waterfall") -> dict:
    """{rows: [{channel, pd50_full_db, pd50_without_db, worth_db, verdict}],
    words}. worth = how much WORSE (higher SNR needed) the stack is without
    the channel; positive = the channel earns its place."""
    base = _pd50(full, method)
    rows = []
    for ch, res in without.items():
        p = _pd50(res, method)
        worth = (p - base) if (p is not None and base is not None) else None
        if worth is None:
            verdict = "not measured (a curve did not reach Pd 0.5)"
        elif worth >= NOTHING_DB:
            verdict = f"earns its place: {worth:.1f} dB"
        elif worth <= -NOTHING_DB:
            verdict = f"HURTS: the stack is {-worth:.1f} dB better without it"
        else:
            verdict = "adds nothing measurable"
        rows.append({"channel": ch, "pd50_full_db": base, "pd50_without_db": p,
                     "worth_db": worth, "verdict": verdict})
    rows.sort(key=lambda r: -(r["worth_db"] if r["worth_db"] is not None else -math.inf))
    useful = [r["channel"] for r in rows if (r["worth_db"] or 0) >= NOTHING_DB]
    words = (f"of {len(rows)} channels, {len(useful)} earn their place"
             + (f" ({', '.join(useful)})" if useful else "")
             + "; the rest add nothing measurable at this preset — said, not hidden.")
    return {"method": method, "full_pd50_db": base, "rows": rows, "words": words}


def write_table(table: dict, out_dir) -> list:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    js = d / "stack_ablation.json"
    js.write_text(json.dumps(table, indent=1), encoding="utf-8")
    lines = ["# Stack ablation — what each channel is worth", "",
             f"Full stack: SNR at Pd 0.5 = {table['full_pd50_db']} dB", "",
             "| channel | without it (dB) | worth (dB) | verdict |", "|---|---|---|---|"]
    for r in table["rows"]:
        w = "—" if r["worth_db"] is None else f"{r['worth_db']:+.1f}"
        p = "—" if r["pd50_without_db"] is None else f"{r['pd50_without_db']:.1f}"
        lines.append(f"| {r['channel']} | {p} | {w} | {r['verdict']} |")
    lines += ["", table["words"], ""]
    md = d / "stack_ablation.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    log.info("stack ablation table written: %s", md)
    return [js, md]
