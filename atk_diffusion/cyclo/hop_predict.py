# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Learning a hopper's pattern — is its timing regular, is its order
predictable — so the receiver can FOLLOW it (keep only the channel it will be
on, saving the recording) and so DF can INTEGRATE across its hops.

Bill, 2026-12-04: *"once it learns the hop pattern if its regular, it has an
option to follow hop, as that would save recording space … If the hop order
is predictable, df becomes way more accurate."*

TIMING. The hop clock is fitted to the followed hops' start times: a period
from the median start gap (refined over every gap that is a whole number of
periods, so missed hops do not bend it), a phase from the circular mean of
the starts modulo the period, and the jitter (rms of each start's distance
from its slot). Every hop then has a SLOT index — a missed hop is a gap in
the slots, not an error in the order.

ORDER. Over the hopset indices by slot, two models are tried:
  cycle — the order repeats every L slots (L = 1 … 512, scored only where
          both slot k and k+L were seen);
  step  — each hop is the last plus a fixed number of channels, wrapped
          round the hopset (a sweep, the simplest "pseudo-random" plan).
Each is LEARNED ON THE FIRST HALF of the slots and SCORED ON THE SECOND —
predictability is what the pattern got right on hops it never saw, never
how well it fits the hops it was fitted to. Below `min_score` (0.9 by
default) the order is called unpredictable and only the timing is used.

    pat = learn(hops)                     # hops from hops.hops_from / hop_job
    pat.regular, pat.predictable, pat.score, pat.words()
    pat.slot_of(t), pat.slot_window(k), pat.predict(k)  # → centre_hz or None
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

MIN_HOPS = 12
MAX_CYCLE = 512


@dataclass
class HopPattern:
    period_s: float = 0.0
    phase_s: float = 0.0
    jitter_s: float = 0.0
    dwell_s: float = 0.0
    hopset_hz: list = field(default_factory=list)
    regular: bool = False
    model: str = "none"              # "cycle", "step" or "none"
    cycle: list = field(default_factory=list)   # hopset index per slot mod L (-1 unknown)
    step: int = 0
    anchor_slot: int = 0
    anchor_index: int = 0
    score: float = 0.0               # held-out accuracy of the order
    tested: int = 0                  # held-out hops it was scored on
    slots_seen: int = 0
    predictable: bool = False
    notes: list = field(default_factory=list)

    # -- timing -----------------------------------------------------------------
    def slot_of(self, t: float) -> int:
        return int(round((float(t) - self.phase_s) / self.period_s)) if self.period_s else 0

    def slot_window(self, k: int, guard_s: float = 0.0) -> tuple:
        """(t0, t1) of slot k's dwell, widened by guard_s each side."""
        t0 = self.phase_s + k * self.period_s
        return t0 - guard_s, t0 + self.dwell_s + guard_s

    # -- order ------------------------------------------------------------------
    def predict_index(self, k: int) -> int | None:
        if self.model == "cycle" and self.cycle:
            v = self.cycle[k % len(self.cycle)]
            return None if v < 0 else int(v)
        if self.model == "step" and self.hopset_hz:
            return int((self.anchor_index + self.step * (k - self.anchor_slot)) % len(self.hopset_hz))
        return None

    def predict(self, k: int) -> float | None:
        i = self.predict_index(k)
        return None if i is None else float(self.hopset_hz[i])

    def words(self) -> str:
        if not self.period_s:
            return "no hop timing learned (fewer than %d hops followed)" % MIN_HOPS
        t = (f"hop clock {1 / self.period_s:,.2f} hops/s (period {self.period_s * 1e3:,.2f} ms, "
             f"jitter {self.jitter_s * 1e3:,.2f} ms — {'regular' if self.regular else 'NOT regular'})")
        n = max(1, len(self.hopset_hz))
        if not self.predictable:
            o = (f"order NOT predictable — the best model got {self.score * 100:.0f} % right on "
                 f"{self.tested} hops it never saw (chance is about {100 / n:.0f} %)")
        elif self.model == "cycle":
            o = (f"order repeats every {len(self.cycle)} hops — {self.score * 100:.0f} % right on "
                 f"{self.tested} hops it never saw")
        else:
            o = (f"order steps {self.step:+d} channel(s) a hop round the {n}-channel set — "
                 f"{self.score * 100:.0f} % right on {self.tested} hops it never saw")
        verdict = ("FOLLOWABLE: the receiver can keep only the predicted channel"
                   if self.regular and self.predictable else
                   "not followable: keep the whole span (or DF every burst)")
        return f"{t}; {o}; {verdict}."


def _fit_clock(starts: np.ndarray, resolution_s: float = 0.0) -> tuple:
    d = np.diff(np.sort(starts))
    d = d[d > 0]
    if d.size < 3:
        return 0.0, 0.0, 0.0
    d = d[d >= max(float(resolution_s), 1e-9)]
    if d.size < 3:
        return 0.0, 0.0, 0.0
    p0 = float(np.median(d))
    if p0 <= 0:
        return 0.0, 0.0, 0.0
    # the period from a periodogram of the start times (the pulse-interval
    # method): |Σ exp(j2π·t/T)| over T — missed hops do not move it and start
    # jitter averages out (a median gap on starts measured to a 5 ms window,
    # with a quarter of the hops missing, came out 22.4 ms for 20 — measured).
    # T/2, T/3 … score as well as T, so the LONGEST near-top T is the period.
    span = float(starts.max() - starts.min())
    T = np.exp(np.linspace(np.log(0.4 * p0), np.log(2.5 * p0), 6000))
    sc = np.abs(np.exp(2j * np.pi * starts[None, :] / T[:, None]).mean(axis=1))
    top = float(sc.max())
    cand = np.flatnonzero(sc >= 0.85 * top)
    p = float(T[cand.max()])
    # local refine round the chosen peak (the grid is coarse beside the span)
    fine = np.linspace(p * (1 - 2 * p / max(span, p)), p * (1 + 2 * p / max(span, p)), 801)
    scf = np.abs(np.exp(2j * np.pi * starts[None, :] / fine[:, None]).mean(axis=1))
    p = float(fine[int(np.argmax(scf))])
    z = np.exp(2j * np.pi * starts / p).mean()
    phase = (math.atan2(z.imag, z.real) % (2 * np.pi)) * p / (2 * np.pi)
    # the period from a straight-line fit of start against slot over every
    # hop (outliers out, twice): a period off by 0.1 % drifts a whole slot in
    # a thousand hops, and following lives on it
    for _ in range(3):
        k = np.round((starts - phase) / p)
        r = starts - (phase + k * p)
        mad = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        ok = np.abs(r - np.median(r)) <= max(3 * mad, 0.02 * p, 1.5 * float(resolution_s))
        if ok.sum() < 3 or np.ptp(k[ok]) == 0:
            break
        slope, icpt = np.polyfit(k[ok], starts[ok], 1)
        p, phase = float(slope), float(icpt)
    phase = phase % p
    k = np.round((starts - phase) / p)
    resid = starts - (phase + k * p)
    # robust: a hop the follower merged with its neighbour, or started a
    # window early, is an outlier, not jitter — the median absolute residual
    # (as a Gaussian sigma) and a phase re-centred on the median
    phase += float(np.median(resid))
    resid = starts - (phase + np.round((starts - phase) / p) * p)
    return p, phase, float(1.4826 * np.median(np.abs(resid)))


def _seq(slots: np.ndarray, idx: np.ndarray) -> dict:
    """slot → hopset index (a slot seen twice keeps its first)."""
    out = {}
    for s, i in zip(slots.tolist(), idx.tolist()):
        out.setdefault(int(s), int(i))
    return out


def _cycle_model(train: dict, test: dict, n_hopset: int) -> tuple:
    """Best cycle length on train (fraction of (k, k+L) pairs agreeing), then
    its accuracy on test. Returns (score, tested, L, cycle)."""
    if len(train) < 2 * 2:
        return 0.0, 0, 0, []
    keys = np.array(sorted(train))
    span = int(keys[-1] - keys[0])
    scores = {}
    for L in range(1, min(MAX_CYCLE, max(1, span // 2)) + 1):
        agree = tot = 0
        for k in keys:
            j = train.get(int(k) + L)
            if j is not None:
                tot += 1
                agree += int(j == train[int(k)])
        if tot >= max(4, len(keys) // 4):
            scores[L] = agree / tot
    if not scores:
        return 0.0, 0, 0, []
    top = max(scores.values())
    L = min(L_ for L_, v in scores.items() if v >= top - 0.02)   # the shortest that does as well
    cyc = [-1] * L
    votes = [dict() for _ in range(L)]
    for k, i in train.items():
        v = votes[k % L]
        v[i] = v.get(i, 0) + 1
    for r in range(L):
        if votes[r]:
            cyc[r] = max(votes[r], key=votes[r].get)
    right = tested = 0
    for k, i in test.items():
        p = cyc[k % L]
        if p >= 0:
            tested += 1
            right += int(p == i)
    return (right / tested if tested else 0.0), tested, L, cyc


def _step_model(train: dict, test: dict, n_hopset: int) -> tuple:
    """A fixed step round the hopset. Returns (score, tested, step, anchor_slot, anchor_index)."""
    keys = sorted(train)
    cand = {}
    for a, b in zip(keys[:-1], keys[1:]):
        gap = b - a
        if gap == 1:
            s = (train[b] - train[a]) % n_hopset
            cand[s] = cand.get(s, 0) + 1
    if not cand:
        return 0.0, 0, 0, 0, 0
    step = max(cand, key=cand.get)
    k0 = keys[0]
    i0 = train[k0]
    right = tested = 0
    for k, i in test.items():
        tested += 1
        right += int((i0 + step * (k - k0)) % n_hopset == i)
    return (right / tested if tested else 0.0), tested, int(step if step <= n_hopset // 2 else step - n_hopset), int(k0), int(i0)


def learn(hops: list, min_score: float = 0.9, max_jitter_frac: float = 0.15,
          resolution_s: float = 0.0) -> HopPattern:
    """The pattern of one emitter's followed hops [{t0, t1, centre_hz}, …].
    `resolution_s`: how finely the hop starts were measured (the follower's
    window) — jitter up to 3/4 of it is the measurement, not the hopper."""
    pat = HopPattern()
    if len(hops) < MIN_HOPS:
        pat.notes.append(f"only {len(hops)} hops — at least {MIN_HOPS} are needed")
        return pat
    starts = np.array([h["t0"] for h in hops], float)
    durs = np.array([h["t1"] - h["t0"] for h in hops], float)
    p, ph, jit = _fit_clock(starts, resolution_s)
    if not p:
        pat.notes.append("no hop clock")
        return pat
    pat.period_s, pat.phase_s, pat.jitter_s = p, ph, jit
    pat.dwell_s = float(min(np.median(durs), p))
    # a start measured on a window of resolution r is off by up to r (where
    # the burst's energy first clears the line) — that is the measurement
    pat.regular = jit <= max(max_jitter_frac * p, 0.75 * float(resolution_s))
    hopset = sorted({round(float(h["centre_hz"]), 1) for h in hops})
    pat.hopset_hz = hopset
    idx_of = {f: i for i, f in enumerate(hopset)}
    slots = np.round((starts - ph) / p).astype(np.int64)
    idx = np.array([idx_of[round(float(h["centre_hz"]), 1)] for h in hops])
    seq = _seq(slots, idx)
    pat.slots_seen = len(seq)
    keys = sorted(seq)
    half = keys[len(keys) // 2]
    train = {k: v for k, v in seq.items() if k < half}
    test = {k: v for k, v in seq.items() if k >= half}
    c_score, c_tested, L, cyc = _cycle_model(train, test, len(hopset))
    s_score, s_tested, step, k0, i0 = _step_model(train, test, len(hopset))
    if s_score >= c_score and s_tested:
        pat.model, pat.score, pat.tested = "step", s_score, s_tested
        pat.step, pat.anchor_slot, pat.anchor_index = step, k0, i0
        # re-anchor on all the hops for prediction going forward
    elif c_tested:
        pat.model, pat.score, pat.tested = "cycle", c_score, c_tested
        # the cycle relearned from every hop (the score stays the held-out one)
        votes = [dict() for _ in range(L)]
        for k, i in seq.items():
            votes[k % L][i] = votes[k % L].get(i, 0) + 1
        pat.cycle = [max(v, key=v.get) if v else -1 for v in votes]
    pat.predictable = pat.score >= min_score and pat.tested >= 6
    if not pat.predictable:
        pat.notes.append(f"order not predictable (best {pat.score * 100:.0f} % on held-out hops)")
    log.info("hop pattern: %s", pat.words())
    return pat


def refine_starts(hops: list, Y: np.ndarray, fs_c: float, window_samples: int) -> list:
    """Each hop's start to the SAMPLE, not the follower's window: in its own
    channel, round the window it was first seen in, the step in the envelope
    — the split that maximises (mean power after − mean power before), from
    cumulative sums. The follower's window quantises a start to ~10 ms, and
    a hop clock fitted to quantised starts is biased (measured 2026-12-04:
    19.98 ms against 20.00 — a whole slot of drift in 1000 hops). Returns
    new hop dicts with t0 (and t1 by the same shift) refined."""
    Y = np.atleast_2d(Y)
    w = max(8, int(window_samples))
    half = max(4, w // 2)
    out = []
    for h in hops:
        c = int(h["channel"])
        a = int(round(h["t0"] * fs_c))
        lo, hi = max(half, a - w), min(Y.shape[1] - half, a + w)
        if hi <= lo:
            out.append(dict(h))
            continue
        p = Y[c, lo - half:hi + half].real ** 2 + Y[c, lo - half:hi + half].imag ** 2
        cs = np.concatenate([[0.0], np.cumsum(p, dtype=np.float64)])
        m = np.arange(half, half + (hi - lo))
        after = (cs[m + half] - cs[m]) / half
        before = (cs[m] - cs[m - half]) / half
        j = int(np.argmax(after - before))
        t0 = (lo + j) / fs_c
        d = dict(h)
        shift = t0 - h["t0"]
        d["t0"], d["t1"] = t0, h["t1"] + shift
        out.append(d)
    return out


def snap_centres(hops: list, tol_hz: float) -> list:
    """Measured burst centres wander (a centroid, a few hundred Hz): centres
    within tol_hz of each other become one channel at their median, so the
    pattern sees a hopset, not a cloud."""
    fs_ = sorted(float(h["centre_hz"]) for h in hops)
    groups, cur = [], [fs_[0]] if fs_ else []
    for f in fs_[1:]:
        if f - cur[-1] <= tol_hz:
            cur.append(f)
        else:
            groups.append(cur)
            cur = [f]
    if cur:
        groups.append(cur)
    reps = [float(np.median(g)) for g in groups]
    out = []
    for h in hops:
        d = dict(h)
        d["centre_hz"] = round(min(reps, key=lambda r: abs(r - float(h["centre_hz"]))), 1)
        out.append(d)
    return out
