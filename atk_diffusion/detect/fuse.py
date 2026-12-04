# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The fuser: one calibrated score for a region from every finder that saw
it (ATK Model Training plan, P5 step 4).

Bill, 2026-10-28: *"enabling machine learning along multiple detection
vectors."* Four finders look at a span, and they fail differently:

  energy          CFAR on the waterfall (`dsp.cfar.energy_proposer`) —
                  anything with power, nothing below the floor
  cyclic          the non-learned cyclic proposer (`cyclo.proposer`) — known
                  symbol rates below the floor, nothing it does not know
  waterfall       the learned 2D proposer (`proposer2d`) — structure on the
                  waterfall; can hallucinate
  cyclic_learned  the learned cyclic finder (`proposer_cyclic`) — structure
                  in the cyclic picture; says when and at what rate, not
                  where in frequency

THE REGION. Time-frequency proposals of the first three that overlap
(IoU ≥ 0.1) are one region; its box is their union. A cyclic_learned box
joins every region it overlaps in time whose bandwidth could carry its rate
(non-conjugate: rate ≤ 1.5 × bandwidth and ≥ bandwidth / 8; conjugate: the
carrier α/2 inside the region, give or take its width). One that joins
nothing becomes a region of its own covering the whole span, flagged
`span_only`: the fuser may still trust it, but it cannot say where.

THE FEATURES (`FEATURES`, in order): each finder's best score in the region
(energy dB/20, log(1 + cyclic margin), the two learned confidences), a
present/absent flag per finder, the mean box overlap between finders that
saw it, how many finders saw it, the class table's prior for the region's
bandwidth, and `span_only`. Standardised by the training set's mean and
spread (stored with the weights).

THE MODEL. The plan: *"start with logistic regression … a tiny MLP only if
it beats that."* `fit_fuser` fits L2-regularised logistic regression by
Newton's method, then a one-hidden-layer MLP (8 tanh units), and keeps the
MLP only when its log loss on the val split is at least 2 % lower; the card
says which and by how much. Logistic regression is calibrated by
construction; the card carries the measured calibration anyway (log loss,
Brier score, expected calibration error, AUC) on the held-out split, beside
each finder's own AUC on the same regions, so it is plain whether fusing
beats the best single finder.

Numpy only (no PyTorch); running the finders needs what each finder needs.
atkdsp's plan lists a "learned fuser" in C: this Python one comes first and
is its reference — same features, same order, weights in plain JSON.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

KIND = "fuser"
WEIGHTS_FILE = "fuser.json"
FINDERS = ("energy", "cyclic", "waterfall", "cyclic_learned")
TF_FINDERS = ("energy", "cyclic", "waterfall")
FEATURES = ("energy_snr", "cyclic_margin", "waterfall_conf",
            "cyclic_learned_conf", "has_energy", "has_cyclic",
            "has_waterfall", "has_cyclic_learned", "overlap", "n_finders",
            "class_prior", "span_only")
FINDER_WORDS = {
    "energy": "energy (CFAR on the waterfall)",
    "cyclic": "cyclic (non-learned, known symbol rates)",
    "waterfall": "waterfall (learned 2D proposer)",
    "cyclic_learned": "cyclic picture (learned cyclic finder)",
    "fuser": "fuser (all of them, one score)",
}
LINK_IOU = 0.1
MLP_MARGIN = 0.02


# ---------------------------------------------------------------------------
# proposals and regions
# ---------------------------------------------------------------------------
@dataclass
class Proposal:
    finder: str
    t0: float
    t1: float
    f_lo: float
    f_hi: float
    score: float
    alpha_hz: float | None = None
    conjugate: bool = False


@dataclass
class Region:
    t0: float
    t1: float
    f_lo: float
    f_hi: float
    members: list = field(default_factory=list)
    span_only: bool = False

    @property
    def bw(self) -> float:
        return max(0.0, self.f_hi - self.f_lo)

    def best(self, finder: str) -> Proposal | None:
        got = [m for m in self.members if m.finder == finder]
        return max(got, key=lambda m: m.score) if got else None

    def finders(self) -> list:
        return sorted({m.finder for m in self.members})

    def to_json(self) -> dict:
        return {"t0": self.t0, "t1": self.t1, "f_lo": self.f_lo, "f_hi": self.f_hi,
                "span_only": self.span_only, "finders": self.finders()}


def score_of(finder: str, det) -> float:
    """One monotone number per proposal: bigger is more confident."""
    if finder == "energy":
        v = getattr(det, "snr_db", None)
        return float(v) if v is not None and math.isfinite(v) else 0.0
    if finder == "cyclic":
        m = (getattr(det, "measurements", None) or {}).get("margin")
        if m is not None and math.isfinite(float(m)):
            return float(m)
        c = getattr(det, "confidence", None)
        return float(c) if c is not None else 0.0
    c = getattr(det, "confidence", None)
    return float(c) if c is not None else 0.0


def as_proposals(dets_by_finder: dict) -> list:
    out = []
    for name in FINDERS:
        for d in dets_by_finder.get(name) or []:
            meas = getattr(d, "measurements", None) or {}
            out.append(Proposal(name, float(d.t0), float(d.t1), float(d.f_lo),
                                float(d.f_hi), score_of(name, d),
                                getattr(d, "alpha_hz", None),
                                bool(meas.get("conjugate", False))))
    return out


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def iou_tf(a, b) -> float:
    it = _overlap(a.t0, a.t1, b.t0, b.t1)
    if it <= 0:
        return 0.0
    i = it * _overlap(a.f_lo, a.f_hi, b.f_lo, b.f_hi)
    ua = (a.t1 - a.t0) * (a.f_hi - a.f_lo) + (b.t1 - b.t0) * (b.f_hi - b.f_lo) - i
    return float(i / ua) if ua > 0 else 0.0


def _plausible(p: Proposal, r: Region, center_hz: float) -> bool:
    if _overlap(p.t0, p.t1, r.t0, r.t1) <= 0 or r.span_only:
        return False
    a = abs(float(p.alpha_hz or 0.0))
    bw = max(r.bw, 1.0)
    if not p.conjugate:
        return bw / 8.0 <= a <= 1.5 * bw
    fc = center_hz + 0.5 * float(p.alpha_hz or 0.0)
    return r.f_lo - bw <= fc <= r.f_hi + bw


def regions(props: list, span: tuple, center_hz: float = 0.0,
            link_iou: float = LINK_IOU) -> list:
    """Group proposals into regions (module docstring)."""
    tf = [p for p in props if p.finder in TF_FINDERS]
    parent = list(range(len(tf)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(tf)):
        for j in range(i + 1, len(tf)):
            if iou_tf(tf[i], tf[j]) >= link_iou:
                parent[find(i)] = find(j)
    groups: dict = {}
    for i, p in enumerate(tf):
        groups.setdefault(find(i), []).append(p)
    out = []
    for ms in groups.values():
        out.append(Region(min(m.t0 for m in ms), max(m.t1 for m in ms),
                          min(m.f_lo for m in ms), max(m.f_hi for m in ms),
                          list(ms)))
    for p in props:
        if p.finder != "cyclic_learned":
            continue
        hit = [r for r in out if _plausible(p, r, center_hz)]
        for r in hit:
            r.members.append(p)
        if not hit:
            out.append(Region(p.t0, p.t1, float(span[0]), float(span[1]), [p],
                              span_only=True))
    return out


_PRIOR_BW = None


def bandwidth_prior(bw_hz: float) -> float:
    """How well a bandwidth matches some class in the class table: the best
    of exp(−½ (log₂(bw / class bw))²) over the listed classes (1 = an exact
    match, 0.6 = a factor of two off)."""
    global _PRIOR_BW
    if _PRIOR_BW is None:
        try:
            from atk_diffusion.detect import classes as _classes
            _PRIOR_BW = np.array([c.bandwidth_hz for c in _classes.CLASSES
                                  if c.bandwidth_hz and not c.negative], float)
        except Exception:                                   # noqa: BLE001
            log.warning("class table unavailable: the bandwidth prior is 0.5",
                        exc_info=True)
            _PRIOR_BW = np.zeros(0)
    if bw_hz <= 0 or _PRIOR_BW.size == 0:
        return 0.5
    z = np.log2(float(bw_hz) / _PRIOR_BW)
    return float(np.max(np.exp(-0.5 * z * z)))


def features(r: Region) -> np.ndarray:
    v = np.zeros(len(FEATURES), np.float64)
    be = r.best("energy")
    bc = r.best("cyclic")
    bw = r.best("waterfall")
    bl = r.best("cyclic_learned")
    v[0] = float(np.clip(be.score / 20.0, 0.0, 3.0)) if be else 0.0
    v[1] = math.log1p(max(bc.score, 0.0)) if bc else 0.0
    v[2] = bw.score if bw else 0.0
    v[3] = bl.score if bl else 0.0
    v[4:8] = [be is not None, bc is not None, bw is not None, bl is not None]
    tfb = [b for b in (be, bc, bw) if b is not None]
    if len(tfb) >= 2:
        pairs = [iou_tf(tfb[i], tfb[j]) for i in range(len(tfb))
                 for j in range(i + 1, len(tfb))]
        v[8] = float(np.mean(pairs))
    v[9] = float(sum(v[4:8]))
    v[10] = 0.5 if r.span_only else bandwidth_prior(r.bw)
    v[11] = float(r.span_only)
    return v


# ---------------------------------------------------------------------------
# truth
# ---------------------------------------------------------------------------
def truth_matches(r: Region, truth: dict, tol_frac: float = 0.05,
                  tol_hz: float = 50.0) -> bool:
    """Does a region (or a single finder's proposal turned into one) cover a
    true signal? Time must overlap. A frequency region must overlap the
    signal's band by IoU ≥ 0.1 or contain its centre; a span-only region (a
    cyclic box with no frequency) must carry one of the signal's cycle
    frequencies within 5 % (or `tol_hz`)."""
    if _overlap(r.t0, r.t1, truth["t0"], truth["t1"]) <= 0:
        return False
    if r.span_only:
        feats = truth.get("alphas") or []
        for p in r.members:
            if p.alpha_hz is None:
                continue
            for a, cj in feats:
                if bool(cj) == bool(p.conjugate) and \
                        abs(float(p.alpha_hz) - a) <= max(tol_hz, tol_frac * abs(a)):
                    return True
        return False
    fc = 0.5 * (truth["f_lo"] + truth["f_hi"])
    if r.f_lo <= fc <= r.f_hi:
        return True
    fi = _overlap(r.f_lo, r.f_hi, truth["f_lo"], truth["f_hi"])
    fu = max(r.f_hi, truth["f_hi"]) - min(r.f_lo, truth["f_lo"])
    return fu > 0 and fi / fu >= 0.1


def label_regions(regs: list, truths: list) -> np.ndarray:
    return np.array([1.0 if any(truth_matches(r, t) for t in truths) else 0.0
                     for r in regs])


# ---------------------------------------------------------------------------
# the models (numpy)
# ---------------------------------------------------------------------------
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X):
        X = np.asarray(X, float)
        sd = X.std(axis=0)
        return cls(X.mean(axis=0), np.where(sd > 1e-9, sd, 1.0))

    def apply(self, X):
        return (np.asarray(X, float) - self.mean) / self.std


class LogisticFuser:
    kind = "logistic"

    def __init__(self, l2: float = 1e-2):
        self.l2 = float(l2)
        self.w = None
        self.b = 0.0

    def fit(self, X, y, iters: int = 50):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = X.shape
        A = np.hstack([X, np.ones((n, 1))])
        w = np.zeros(d + 1)
        reg = np.full(d + 1, self.l2 * max(n, 1))
        reg[-1] = 0.0
        for _ in range(iters):
            p = _sigmoid(A @ w)
            g = A.T @ (p - y) + reg * w
            W = p * (1 - p)
            H = A.T @ (A * W[:, None]) + np.diag(reg) + 1e-9 * np.eye(d + 1)
            step = np.linalg.solve(H, g)
            w -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.w, self.b = w[:-1], float(w[-1])
        return self

    def predict(self, X):
        return _sigmoid(np.asarray(X, float) @ self.w + self.b)

    def to_json(self):
        return {"kind": self.kind, "l2": self.l2, "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_json(cls, d):
        m = cls(d.get("l2", 1e-2))
        m.w, m.b = np.asarray(d["w"], float), float(d["b"])
        return m


class MlpFuser:
    """One hidden layer of tanh units, full-batch Adam, L2. Small on
    purpose: it has to beat logistic regression on val to be kept."""
    kind = "mlp"

    def __init__(self, hidden: int = 8, l2: float = 1e-3, steps: int = 3000,
                 lr: float = 0.02, seed: int = 0):
        self.h, self.l2, self.steps, self.lr, self.seed = hidden, l2, steps, lr, seed
        self.W1 = self.b1 = self.W2 = None
        self.b2 = 0.0

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = X.shape
        rng = np.random.default_rng(self.seed)
        P = [rng.normal(0, 1 / math.sqrt(d), (d, self.h)), np.zeros(self.h),
             rng.normal(0, 1 / math.sqrt(self.h), self.h), np.zeros(1)]
        m = [np.zeros_like(p) for p in P]
        v = [np.zeros_like(p) for p in P]
        for t in range(1, self.steps + 1):
            H = np.tanh(X @ P[0] + P[1])
            p = _sigmoid(H @ P[2] + P[3][0])
            e = (p - y) / max(n, 1)
            g2 = H.T @ e + self.l2 * P[2]
            gb2 = np.array([e.sum()])
            dH = np.outer(e, P[2]) * (1 - H * H)
            g0 = X.T @ dH + self.l2 * P[0]
            gb1 = dH.sum(axis=0)
            for k, g in enumerate((g0, gb1, g2, gb2)):
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                mh = m[k] / (1 - 0.9 ** t)
                vh = v[k] / (1 - 0.999 ** t)
                P[k] = P[k] - self.lr * mh / (np.sqrt(vh) + 1e-8)
        self.W1, self.b1, self.W2, self.b2 = P[0], P[1], P[2], float(P[3][0])
        return self

    def predict(self, X):
        H = np.tanh(np.asarray(X, float) @ self.W1 + self.b1)
        return _sigmoid(H @ self.W2 + self.b2)

    def to_json(self):
        return {"kind": self.kind, "hidden": self.h, "l2": self.l2,
                "W1": self.W1.tolist(), "b1": self.b1.tolist(),
                "W2": self.W2.tolist(), "b2": self.b2}

    @classmethod
    def from_json(cls, d):
        m = cls(int(d.get("hidden", 8)), float(d.get("l2", 1e-3)))
        m.W1 = np.asarray(d["W1"], float)
        m.b1 = np.asarray(d["b1"], float)
        m.W2 = np.asarray(d["W2"], float)
        m.b2 = float(d["b2"])
        return m


def metrics(p, y, bins: int = 10) -> dict:
    """Log loss, Brier, ECE (equal-width bins) and AUC (rank form)."""
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    n = int(y.size)
    if n == 0:
        return {"n": 0}
    ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        sel = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= 1))
        if sel.any():
            ece += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return {"n": n, "positives": int(y.sum()), "log_loss": ll, "brier": brier,
            "ece": float(ece), "auc": auc(p, y)}


def auc(score, y) -> float | None:
    s = np.asarray(score, float)
    y = np.asarray(y, float)
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size)
    ss = s[order]
    i = 0
    while i < s.size:                         # average ranks over ties
        j = i
        while j + 1 < s.size and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def fit_fuser(X, y, Xv=None, yv=None, seed: int = 0) -> tuple:
    """(model, scaler, words, report). Logistic regression first; the MLP is
    kept only if its val log loss is ≥ 2 % lower."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if X.shape[0] < 4 or y.sum() == 0 or y.sum() == y.size:
        raise ValueError(f"the fuser needs regions of both kinds to learn from: "
                         f"{int(y.size)} regions, {int(y.sum())} true. Build a "
                         "larger dataset, or run the finders with looser "
                         "thresholds so they propose more.")
    sc = Scaler.fit(X)
    lr = LogisticFuser().fit(sc.apply(X), y)
    rep = {"logistic": {}, "mlp": {}}
    if Xv is None or len(Xv) == 0 or np.asarray(yv).sum() in (0, len(yv)):
        rep["logistic"]["train"] = metrics(lr.predict(sc.apply(X)), y)
        return lr, sc, ("logistic regression (no val split with both kinds, so "
                        "the MLP was not tried)"), rep
    Xv = np.asarray(Xv, float)
    yv = np.asarray(yv, float)
    m_lr = metrics(lr.predict(sc.apply(Xv)), yv)
    mlp = MlpFuser(seed=seed).fit(sc.apply(X), y)
    m_mlp = metrics(mlp.predict(sc.apply(Xv)), yv)
    rep["logistic"]["val"] = m_lr
    rep["mlp"]["val"] = m_mlp
    if m_mlp["log_loss"] < (1 - MLP_MARGIN) * m_lr["log_loss"]:
        return mlp, sc, (f"the MLP: its val log loss {m_mlp['log_loss']:.4f} beat "
                         f"logistic regression's {m_lr['log_loss']:.4f} by more "
                         "than 2 %"), rep
    return lr, sc, (f"logistic regression: the MLP's val log loss "
                    f"{m_mlp['log_loss']:.4f} did not beat its "
                    f"{m_lr['log_loss']:.4f} by 2 %"), rep


def model_from_json(d: dict):
    return MlpFuser.from_json(d) if d.get("kind") == "mlp" else LogisticFuser.from_json(d)


class Fuser:
    """A trained fuser: regions in, (region, probability) out."""

    def __init__(self, model, scaler: Scaler, finders=FINDERS, name: str = ""):
        self.model, self.scaler = model, scaler
        self.finders = tuple(finders)
        self.name = name

    def fuse(self, dets_by_finder: dict, span: tuple, center_hz: float = 0.0
             ) -> list:
        regs = regions(as_proposals(dets_by_finder), span, center_hz)
        if not regs:
            return []
        X = np.stack([features(r) for r in regs])
        p = self.model.predict(self.scaler.apply(X))
        return list(zip(regs, [float(v) for v in p]))

    def to_json(self) -> dict:
        return {"features": list(FEATURES), "finders": list(self.finders),
                "scaler": {"mean": self.scaler.mean.tolist(),
                           "std": self.scaler.std.tolist()},
                "model": self.model.to_json()}

    @classmethod
    def from_json(cls, d: dict, name: str = "") -> "Fuser":
        if list(d.get("features") or []) != list(FEATURES):
            raise ValueError("this fuser was saved with another feature list; "
                             "retrain it")
        sc = Scaler(np.asarray(d["scaler"]["mean"], float),
                    np.asarray(d["scaler"]["std"], float))
        return cls(model_from_json(d["model"]), sc, d.get("finders") or FINDERS, name)

    @classmethod
    def load(cls, model_dir, profile: str | None = None) -> "Fuser":
        from atk_diffusion import cards as _cards
        card = _cards.load(model_dir, expect_kind=KIND, for_profile=profile)
        p = Path(model_dir) / card.weights["file"]
        return cls.from_json(json.loads(p.read_text("utf-8")), card.name)


# ---------------------------------------------------------------------------
# running the finders on a span
# ---------------------------------------------------------------------------
class Finders:
    """The four finders on one span. Each learned finder is optional (None:
    not run, and its features read absent). Thresholds are deliberately
    LOOSE: the fuser decides; a finder only proposes."""

    def __init__(self, profile, waterfall=None, cyclic_model=None,
                 energy_pfa: float = 0.05, cyclic_pfa: float = 0.5,
                 run_cyclic: bool = True, floor=None):
        self.prof = profile
        self.pid = str(getattr(profile, "id", profile))
        self.energy_pfa, self.cyclic_pfa = float(energy_pfa), float(cyclic_pfa)
        self.run_cyclic = bool(run_cyclic)
        self.floor = floor
        self.waterfall = None
        self.cyclic_model = None
        self.waterfall_is_stack = False
        if waterfall is not None:
            # a stack finder (multi-waterfall M4) takes the waterfall's place:
            # it is the learned finder on every detector's waterfall at once
            from atk_diffusion import cards as _cards
            try:
                kind = _cards.load(waterfall).kind
            except Exception:                               # noqa: BLE001
                kind = ""
            if kind == "proposer_stack":
                from atk_diffusion.detect.stack_finder import StackFinder
                self.waterfall = StackFinder(waterfall, self.pid)
                self.waterfall_is_stack = True
            else:
                from atk_diffusion.detect.onnx_models import Proposer2D
                self.waterfall = Proposer2D(waterfall, self.pid)
        if cyclic_model is not None:
            from atk_diffusion.detect.cyclic_finder import CyclicFinder
            self.cyclic_model = CyclicFinder(cyclic_model, self.pid)
        self.errors: dict = {}

    @property
    def present(self) -> tuple:
        out = ["energy"]
        if self.run_cyclic:
            out.append("cyclic")
        if self.waterfall is not None:
            out.append("waterfall")
        if self.cyclic_model is not None:
            out.append("cyclic_learned")
        return tuple(out)

    def _note(self, name: str, e: Exception) -> None:
        self.errors[name] = f"{type(e).__name__}: {e}"
        log.warning("finder %s failed on a span", name, exc_info=True)

    def run(self, x, fs: float, center_hz: float = 0.0) -> dict:
        from atk_diffusion.dsp import cfar as _cfar
        from atk_diffusion.dsp import stft as _stft
        out = {k: [] for k in FINDERS}
        tl = list(_stft.tiles(x, fs, center_hz, self.prof.stft, floor=self.floor,
                              profile=self.pid))
        for t in tl:
            try:
                out["energy"] += _cfar.energy_proposer(t, pfa=self.energy_pfa,
                                                       profile=self.pid)
            except Exception as e:                          # noqa: BLE001
                self._note("energy", e)
            if self.waterfall is not None:
                try:
                    if self.waterfall_is_stack:
                        s0 = max(0, int(round(t.t0 * fs)))
                        s1 = min(len(x), int(round(t.t1 * fs)))
                        out["waterfall"] += self.waterfall.run(
                            x[s0:s1], fs, center_hz, t0=s0 / fs, min_score=0.0)
                    else:
                        out["waterfall"] += self.waterfall.run(t, min_score=0.0)
                except Exception as e:                      # noqa: BLE001
                    self._note("waterfall", e)
            if self.cyclic_model is not None:
                s0 = max(0, int(round(t.t0 * fs)))
                s1 = min(len(x), int(round(t.t1 * fs)))
                try:
                    out["cyclic_learned"] += self.cyclic_model.run(
                        x[s0:s1], fs, center_hz, t0=s0 / fs, min_score=0.0)
                except Exception as e:                      # noqa: BLE001
                    self._note("cyclic_learned", e)
        if self.run_cyclic:
            try:
                from atk_diffusion.cyclo.proposer import cyclic_proposer
                out["cyclic"] = cyclic_proposer(x, fs, center_hz, self.prof,
                                                pfa=self.cyclic_pfa)
            except Exception as e:                          # noqa: BLE001
                self._note("cyclic", e)
        return out


# ---------------------------------------------------------------------------
# training from a wideband dataset
# ---------------------------------------------------------------------------
def truths_from_annotations(anns, fs: float, center_hz: float) -> list:
    from atk_diffusion.cyclo import picture as _pic
    from atk_diffusion.detect import classes as _classes
    out = []
    for a in anns:
        if a.freq_lower_edge is None or a.freq_upper_edge is None:
            continue
        c = _classes.get(a.label)
        if c is not None and c.negative:
            continue
        ex = a.extra or {}
        out.append({"t0": a.sample_start / fs,
                    "t1": (a.sample_start + a.sample_count) / fs,
                    "f_lo": float(a.freq_lower_edge), "f_hi": float(a.freq_upper_edge),
                    "cls": a.label,
                    "alphas": _pic.features_of(
                        float(ex.get("atk:symbol_rate", 0.0) or 0.0),
                        float(ex.get("atk:carrier_offset_hz", 0.0) or 0.0),
                        bool(c.conjugate) if c else False)})
    return out


def scene_rows(finders: Finders, x, fs: float, center_hz: float,
               truths: list) -> tuple:
    """(features (n, F), labels (n,)) for one span."""
    dets = finders.run(x, fs, center_hz)
    regs = regions(as_proposals(dets), (center_hz - fs / 2, center_hz + fs / 2),
                   center_hz)
    if not regs:
        return np.zeros((0, len(FEATURES))), np.zeros(0)
    X = np.stack([features(r) for r in regs])
    return X, label_regions(regs, truths)


def train(rf, profile: str, dataset_dir, out_name: str, *, waterfall=None,
          cyclic_model=None, run_cyclic: bool = True, max_scenes: int | None = None,
          seed: int = 0, overwrite: bool = False, progress=None) -> Path:
    """Run the finders on every scene of a wideband dataset of `profile`,
    group their proposals into regions, label each region against the
    dataset's truth, fit the fuser on `train`, choose LR or MLP on `val`,
    measure it on `test` beside each finder alone, and save it with its card.
    Returns the model folder."""
    from atk_diffusion import cards as _cards
    from atk_diffusion import profiles as _profiles
    from atk_diffusion import sigmf as _sigmf
    from atk_diffusion.learn import common as K
    m = K.open_dataset(dataset_dir, profile, "wideband", rf=rf)
    prof = _profiles.load_profile(rf, profile)
    fs = float(m["sample_rate"])
    fnd = Finders(prof, waterfall, cyclic_model, run_cyclic=run_cyclic)
    model_dir = K.new_model_dir(rf, profile, out_name, overwrite=overwrite)
    data = {}
    for split in ("train", "val", "test"):
        metas = sorted((Path(dataset_dir) / split).glob("scene_*.sigmf-meta"))
        if max_scenes:
            metas = metas[: int(max_scenes)]
        Xs, ys = [], []
        for k, mp in enumerate(metas):
            base = _sigmf.base_of(mp)
            meta = _sigmf.read_meta(mp)
            x = _sigmf.load(base)
            cen = float(_sigmf.center_of(meta))
            tr = truths_from_annotations(_sigmf.annotations(meta), fs, cen)
            X, y = scene_rows(fnd, x, fs, cen, tr)
            Xs.append(X)
            ys.append(y)
            if progress is not None:
                progress(f"fuser: {split} scene {k + 1}/{len(metas)} "
                         f"({len(y)} regions) [{int(100 * (k + 1) / max(len(metas), 1))}%]")
        data[split] = (np.concatenate(Xs) if Xs else np.zeros((0, len(FEATURES))),
                       np.concatenate(ys) if ys else np.zeros(0))
    Xt, yt = data["train"]
    Xv, yv = data["val"]
    model, sc, words, rep = fit_fuser(Xt, yt, Xv, yv, seed=seed)
    fz = Fuser(model, sc, fnd.present, out_name)
    held = "test" if len(data["test"][1]) else ("val" if len(yv) else "train")
    Xh, yh = data[held]
    met = metrics(model.predict(sc.apply(Xh)), yh) if len(yh) else {"n": 0}
    singles = {}
    cols = {"energy": 0, "cyclic": 1, "waterfall": 2, "cyclic_learned": 3}
    for name in fnd.present:
        singles[name] = auc(Xh[:, cols[name]], yh) if len(yh) else None
    best_name = max((k for k in singles if singles[k] is not None),
                    key=lambda k: singles[k], default=None)
    verdict = verdict_words(met.get("auc"), best_name,
                            singles.get(best_name) if best_name else None, held)
    (model_dir / WEIGHTS_FILE).write_text(json.dumps(fz.to_json(), indent=2),
                                          encoding="utf-8")
    card = _cards.new_card(
        out_name, KIND, profile,
        input={"features": list(FEATURES), "finders": list(fnd.present),
               "finder_words": {k: FINDER_WORDS[k] for k in fnd.present},
               "model": model.kind, "link_iou": LINK_IOU,
               "waterfall_model": str(waterfall) if waterfall else "",
               "cyclic_model": str(cyclic_model) if cyclic_model else "",
               "energy_pfa": fnd.energy_pfa, "cyclic_pfa": fnd.cyclic_pfa},
        datasets=[{"name": m.get("name"), "kind": "wideband",
                   "splits": {k: int(len(v[1])) for k, v in data.items()}}],
        metrics={"heldout_split": held, **{f"fused_{k}": v for k, v in met.items()},
                 "single_finder_auc": singles, "choice": words,
                 "model_selection": rep, "finder_errors": dict(fnd.errors),
                 "verdict": verdict},
        license="all rights reserved (see LICENSE)", trained_on="CPU (numpy)",
        notes=["region-level numbers: each region is one place the finders "
               "proposed something; the SNR curves (experiment cyclic-snr) are "
               "the measurement that matters",
               "finders not given here (" + ", ".join(
                   f for f in FINDERS if f not in fnd.present) + ") read absent "
               "in every region" if len(fnd.present) < len(FINDERS) else
               "all four finders were present", verdict])
    _cards.save(model_dir, card, WEIGHTS_FILE)
    try:
        rf.record(model_dir / _cards.CARD_FILE, f"model:{KIND}", out_name)
    except Exception:                                       # noqa: BLE001
        log.debug("write log unavailable", exc_info=True)
    log.info("fuser %s saved: %s", out_name, verdict)
    return model_dir


def verdict_words(fused_auc, best_name, best_auc, split: str) -> str:
    if fused_auc is None or best_auc is None:
        return (f"no verdict: the {split} split did not have regions of both "
                "kinds to score")
    if fused_auc > best_auc + 0.005:
        return (f"the fuser separates true regions from false ones better than "
                f"the best single finder ({FINDER_WORDS[best_name]}): AUC "
                f"{fused_auc:.3f} against {best_auc:.3f} on {split}")
    return (f"the fuser does NOT beat the best single finder "
            f"({FINDER_WORDS[best_name]}): AUC {fused_auc:.3f} against "
            f"{best_auc:.3f} on {split} — fusing adds nothing here")
