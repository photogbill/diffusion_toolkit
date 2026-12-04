# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Run a trained stack finder (`proposer_stack`) on a span → Detections
(ATK multi-waterfall plan, M4). The span is turned into the stack the card
was trained on (its StackGeometry and channel list; a stack of another
composition is refused), laid on the tile grid, and the boxes map back to
time × frequency — the stack shares the spectrogram tile's grid, so unlike
the cyclic finder its boxes DO say where the signal sits."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from atk_diffusion import cards as _cards
from atk_diffusion.detect import classes as _classes
from atk_diffusion.detect import stack as _stk
from atk_diffusion.detect.boxes import Detection
from atk_diffusion.learn.proposer_stack import KIND, check_composition

log = logging.getLogger(__name__)


class StackFinder:
    def __init__(self, model_dir, profile: str | None = None, threads: int = 0,
                 min_score: float | None = None):
        from atk_diffusion.detect import onnx_models as _om
        self.model_dir = Path(model_dir)
        pid = None if profile is None else str(getattr(profile, "id", profile))
        self.card = _cards.load(self.model_dir, expect_kind=KIND, for_profile=pid)
        inp = self.card.input or {}
        st = inp.get("stack") or {}
        if st.get("picture") != "stack":
            raise _cards.CardRefusal(f"{self.card.name}'s card has no stack geometry")
        self.geom = _stk.StackGeometry.from_json(st.get("geometry"))
        self.groups = st.get("groups")
        self.channels_all = list(st.get("channels") or [])
        tile = inp.get("tile") or {}
        self.channels = list(tile.get("channels") or self.channels_all)
        self.rows = int(tile.get("rows") or 512)
        self.session = _om.make_session(_cards.weights_path(self.model_dir, self.card),
                                        threads)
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
            min_score: float | None = None) -> list:
        st = _stk.stack_tile(x, fs, self.geom, self.groups, t0=t0)
        check_composition(self.channels_all, st.channels)
        keep = [st.channels.index(c) for c in self.channels]
        img = st.upsampled(self.rows)[keep]
        feed = self._norm(img, self.normalize)[None].astype(np.float32)
        tic = time.perf_counter()
        boxes, scores, labels = self.session.run(["boxes", "scores", "labels"],
                                                 {"tile": feed})
        self.last_ms = (time.perf_counter() - tic) * 1e3
        rows, bins = img.shape[-2:]
        dt = (st.t1 - st.t0) / rows
        df = float(fs) / bins
        thr = self.min_score if min_score is None else float(min_score)
        out = []
        for (r0, b0, r1, b1), s, lab in zip(np.asarray(boxes, float).reshape(-1, 4),
                                            np.asarray(scores, float).ravel(),
                                            np.asarray(labels).ravel().astype(int)):
            if not np.isfinite([r0, b0, r1, b1, s]).all() or s < thr:
                continue
            r0, r1 = sorted((np.clip(r0, 0, rows), np.clip(r1, 0, rows)))
            b0, b1 = sorted((np.clip(b0, 0, bins), np.clip(b1, 0, bins)))
            if r1 <= r0 or b1 <= b0:
                continue
            fam = (self.families[lab] if 0 <= lab < len(self.families)
                   and self.families[lab] in _classes.FAMILIES else "unknown")
            out.append(Detection(
                t0=st.t0 + r0 * dt, t1=st.t0 + r1 * dt,
                f_lo=float(center_hz) - fs / 2 + b0 * df, f_hi=float(center_hz) - fs / 2 + b1 * df,
                sources=("learned",), family=fam, confidence=round(float(s), 4),
                profile=self.card.profile,
                measurements={"finder": "stack", "model": self.card.name,
                              "channels": self.channels}))
        return out
