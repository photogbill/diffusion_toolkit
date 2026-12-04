# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The stack finder — the 2D proposer's FCOS on every detector's waterfall at
once (ATK multi-waterfall plan, M4).

REUSE, NOT FORK: `learn.proposer2d.train(kind="proposer_stack")` with the
backbone's `in_ch` = the number of stack channels and one `TileNorm` per
channel applied inside the graph (`proposer2d.build_model(in_ch=…,
channel_norms=…, channels=…)`). The card records the channel list and its
order (`input.tile.channels`, `arch.channels`); `check_composition` refuses
a stack of another composition — a model never meets a stack it was not
trained on.

THE ABLATION: `drop` leaves named channels out of training (the data loader
selects the rest, the card says which). `experiments.cyclic_snr.ablation_plan`
retrains with one channel removed at a time and the measurement says what
each channel is worth in dB at Pd 0.5; a channel that adds nothing is said
to add nothing.

LIMITS, stated: trained here only at test scale (the build shell has no
PyTorch); its worth is exactly what the measurement (M7) decides.
"""

from __future__ import annotations

import logging
from pathlib import Path

from atk_diffusion.learn import common as K

log = logging.getLogger(__name__)

KIND = "proposer_stack"
MANIFEST = "manifest.json"


def stack_dir(dataset_dir) -> Path:
    d = Path(dataset_dir)
    if (d / "stack" / MANIFEST).exists():
        return d / "stack"
    return d


def check_stack(dataset_dir) -> dict:
    d = stack_dir(dataset_dir)
    try:
        m = K.load_manifest(d)
    except Exception as e:                                  # noqa: BLE001
        raise K.DatasetRefused(
            f"{Path(dataset_dir).name} has no stack ({e}). Build the wideband "
            "dataset again with the stack on (`synth wideband --stack`).") from None
    if m.get("picture") != "stack":
        raise K.DatasetRefused(f"{m.get('name', d.name)!r} is not a stack dataset; "
                               "build it with `synth wideband --stack`.")
    return m


def keep_indices(channels: list, drop) -> list | None:
    """The channel indices kept when `drop` (names) is left out; None = all."""
    if not drop:
        return None
    drop = {str(c) for c in drop}
    unknown = drop - set(channels)
    if unknown:
        raise ValueError(f"not a channel of this stack: {', '.join(sorted(unknown))} "
                         f"(it has {', '.join(channels)})")
    keep = [i for i, c in enumerate(channels) if c not in drop]
    if not keep:
        raise ValueError("leaving every channel out leaves nothing to train on")
    return keep


def check_composition(card_channels, stack_channels) -> None:
    """Refuse a stack of another composition (names AND order)."""
    a, b = list(card_channels or []), list(stack_channels or [])
    if a != b:
        raise ValueError(f"this stack finder was trained on {a}; this stack is {b}. "
                         "A model never meets a stack of another composition.")


def train(rf, profile: str, dataset_dir, out_name: str, epochs: int = 24, drop=None,
          **kw) -> Path:
    """Train the stack finder on the stack view of a wideband dataset;
    every other keyword is `learn.proposer2d.train`'s."""
    m = check_stack(dataset_dir)
    d = stack_dir(dataset_dir)
    channels = list((m.get("stack") or {}).get("channels") or [])
    keep = keep_indices(channels, drop)
    log.info("training the stack finder %s on %s (channels %s)", out_name, d,
             [channels[i] for i in keep] if keep else channels)
    from atk_diffusion.learn import proposer2d
    return proposer2d.train(rf, profile, d, out_name, epochs, kind=KIND,
                            channels_keep=keep, **kw)
