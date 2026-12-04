# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Run a trained cyclic finder (`proposer_cyclic`) on a span
(ATK Model Training plan, P5).

    f = CyclicFinder(model_dir, profile)
    dets = f.run(x, fs, center_hz, t0=0.0)        # list[Detection]

The span is turned into the cyclic picture with the geometry written on the
model's card (`card.input.picture`), the ONNX graph is run on it, and each
box becomes a Detection whose time is the box's rows and whose `alpha_hz` is
the cycle frequency at the box's centre column.

FREQUENCY, HONESTLY. The cyclic picture has no frequency axis: a box says
when a clock was present and at what rate, not where in the span. Its
`f_lo`/`f_hi` are therefore the whole span, and
`measurements["picture"] = "cyclic"` says so; on the conjugate half the
carrier offset (α / 2) is reported as `measurements["carrier_offset_hz"]`.
The fuser (`detect.fuse`) is what joins it to a frequency box.

Sources is `("learned",)` (the PROPOSERS vocabulary of `detect.boxes`), with
`measurements["finder"] = "cyclic_learned"`.

Needs onnxruntime (the core environment has it); no PyTorch.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from atk_diffusion import cards as _cards
from atk_diffusion.cyclo import picture as _pic
from atk_diffusion.detect import classes as _classes
from atk_diffusion.detect.boxes import Detection

log = logging.getLogger(__name__)

KIND = "proposer_cyclic"


class CyclicFinder:
    """A trained cyclic finder, loaded through its card."""

    def __init__(self, model_dir, profile: str | None = None, threads: int = 0,
                 min_score: float | None = None):
        from atk_diffusion.detect import onnx_models as _om
        self.model_dir = Path(model_dir)
        pid = None if profile is None else str(getattr(profile, "id", profile))
        self.card = _cards.load(self.model_dir, expect_kind=KIND, for_profile=pid)
        inp = self.card.input or {}
        pic = inp.get("picture") or {}
        if pic.get("picture") != "cyclic":
            raise _cards.CardRefusal(f"{self.card.name}'s card has no cyclic "
                                     "picture geometry (input.picture)")
        self.geom = _pic.CyclicGeometry.from_json(pic.get("geometry"))
        self.picture = pic
        self.session = _om.make_session(_cards.weights_path(self.model_dir,
                                                            self.card), threads)
        _om.check_io(self.session, *_om.PROPOSER_IO,
                     what=f"the cyclic finder {self.card.name}")
        self.normalize = inp.get("normalize")
        self._norm = _om.normalize_tile
        self.families = list(inp.get("families") or _classes.FAMILIES)
        cal = self.card.calibration or {}
        self.min_score = float(min_score if min_score is not None
                               else cal.get("min_score", 0.3))
        self.last_ms = None

    @property
    def name(self) -> str:
        return self.card.name

    def run(self, x, fs: float, center_hz: float = 0.0, t0: float = 0.0,
            min_score: float | None = None) -> list[Detection]:
        fs = float(fs)
        want = float(self.picture.get("sample_rate") or fs)
        if abs(want - fs) > 1e-6 * max(fs, 1.0):
            raise ValueError(f"the cyclic finder {self.card.name} was trained at "
                             f"{want:,.0f} S/s; this span is {fs:,.0f} S/s")
        ct = _pic.cyclic_tile(x, fs, self.geom, t0=t0)
        img = ct.side_by_side()
        feed = self._norm(img, self.normalize)[None, None].astype(np.float32)
        tic = time.perf_counter()
        boxes, scores, labels = self.session.run(["boxes", "scores", "labels"],
                                                 {"tile": feed})
        self.last_ms = (time.perf_counter() - tic) * 1e3
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        scores = np.asarray(scores, np.float64).ravel()
        labels = np.asarray(labels).ravel().astype(np.int64)
        thr = self.min_score if min_score is None else float(min_score)
        rows, cols = img.shape
        out = []
        for (r0, c0, r1, c1), s, lab in zip(boxes, scores, labels):
            if not np.isfinite([r0, c0, r1, c1, s]).all() or s < thr:
                continue
            r0, r1 = sorted((min(max(r0, 0.0), rows), min(max(r1, 0.0), rows)))
            c0, c1 = sorted((min(max(c0, 0.0), cols), min(max(c1, 0.0), cols)))
            if r1 - r0 <= 0 or c1 - c0 <= 0:
                continue
            alpha, conj = _pic.alpha_of(0.5 * (c0 + c1), fs, ct.row_seconds, self.geom)
            fam = (self.families[lab] if 0 <= lab < len(self.families)
                   and self.families[lab] in _classes.FAMILIES else "unknown")
            meas = {"finder": "cyclic_learned", "picture": "cyclic",
                    "model": self.card.name, "conjugate": bool(conj),
                    "alpha_hz": float(alpha),
                    "frequency_note": "the cyclic picture has no frequency "
                                      "axis: this box covers the whole span"}
            if conj:
                meas["carrier_offset_hz"] = 0.5 * float(alpha)
            out.append(Detection(
                t0=ct.t0 + r0 * ct.row_seconds, t1=ct.t0 + r1 * ct.row_seconds,
                f_lo=float(center_hz) - fs / 2.0, f_hi=float(center_hz) + fs / 2.0,
                sources=("learned",), family=fam, confidence=round(float(s), 4),
                alpha_hz=float(alpha), integration_s=ct.row_seconds,
                profile=self.card.profile, measurements=meas))
        return out
