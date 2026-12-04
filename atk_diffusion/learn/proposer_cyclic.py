# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The cyclic finder: the 2D proposer's FCOS, trained on the cyclic picture
(ATK Model Training plan, P5 step 3).

    train(rf, profile, dataset_dir, out_name, epochs=24, **kw) -> model dir

What is missing in the toolkit, in the plan's words: *"a learned finder that
looks at the cyclic domain."* The non-learned cyclic proposer
(`cyclo.proposer`) finds signals below the energy floor whose symbol rate it
already knows from the class table, and nothing else. This finder looks at a
picture of the cyclic domain (`cyclo.picture`: time × cycle frequency,
non-conjugate | conjugate side by side) and learns what a clock looks like
there, the way the 2D proposer learns what a signal looks like on a
waterfall.

REUSE, NOT A FORK. The model, the training loop, the ONNX export and its
verification, the held-out scoring and the Platt calibration are
`learn.proposer2d`'s, unchanged; this module only

  * finds the cyclic view of a wideband dataset (`<dataset>\\cyclic\\`, written
    by `synth wideband --cyclic`) and refuses anything that is not one;
  * passes `kind="proposer_cyclic"`, so the card says what the model looks
    at and a cyclic finder can never be loaded as a waterfall proposer (and
    the other way round): `detect.onnx_models.Proposer2D` refuses this card,
    `detect.cyclic_finder.CyclicFinder` refuses a proposer2d card.

The card's `input.picture` carries the picture's geometry (rows, integration
per row, α resolution, both α axes) so a finder never meets a picture of
another geometry. Time-reversal augmentation applies; the frequency flip
does not (it would swap the two halves — `learn.data.WidebandTiles`).

WHAT A BOX MEANS HERE: rows are time slices of the tile (coarse — each row
integrates ~1/16 of the tile); columns are cycle frequency. A box says WHEN
a clock was present and AT WHAT RATE (or, on the conjugate half, at twice
what carrier offset). It does not say where in the span the signal sits:
the fuser (`detect.fuse`) joins it to the frequency boxes of the other
finders.

LIMITS, stated. Trained here only at test scale. Whether it adds anything
over the non-learned cyclic proposer is exactly what
`experiments.cyclic_snr` measures; the verdict is written either way.
"""

from __future__ import annotations

import logging
from pathlib import Path

from atk_diffusion.learn import common as K

log = logging.getLogger(__name__)

KIND = "proposer_cyclic"
MANIFEST = "manifest.json"


def cyclic_dir(dataset_dir) -> Path:
    """The cyclic view of a wideband dataset: `<dataset>\\cyclic` when it has
    one, else the folder itself (when it is the cyclic view already)."""
    d = Path(dataset_dir)
    if (d / "cyclic" / MANIFEST).exists():
        return d / "cyclic"
    return d


def check_cyclic(dataset_dir) -> dict:
    """The cyclic view's manifest, or a refusal in words."""
    d = cyclic_dir(dataset_dir)
    try:
        m = K.load_manifest(d)
    except Exception as e:                                  # noqa: BLE001
        raise K.DatasetRefused(
            f"{Path(dataset_dir).name} has no cyclic picture ({e}). Build the "
            "wideband dataset again with the cyclic picture on "
            "(`synth wideband --cyclic`, or the Cyclic finder tab's Build).") from None
    if m.get("picture") != "cyclic":
        raise K.DatasetRefused(
            f"{m.get('name', d.name)!r} is a spectrogram dataset, not a cyclic "
            "picture. Build it with the cyclic picture on (`synth wideband "
            "--cyclic`); the cyclic view is written beside it in cyclic\\.")
    return m


def train(rf, profile: str, dataset_dir, out_name: str, epochs: int = 24,
          **kw) -> Path:
    """Train the cyclic finder on the cyclic view of a wideband dataset of
    `profile`. Every keyword is `learn.proposer2d.train`'s."""
    check_cyclic(dataset_dir)
    d = cyclic_dir(dataset_dir)
    log.info("training the cyclic finder %s on %s", out_name, d)
    from atk_diffusion.learn import proposer2d
    return proposer2d.train(rf, profile, d, out_name, epochs, kind=KIND, **kw)
