# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""M3/M4 of the multi-waterfall plan, the parts that run without PyTorch or
scipy: the stack's channels and their nulls, the α-slice telling a clock
from a clockless hump, the tile-grid layout, the composition rule, the
ablation plan and table, the command lines. The training itself (proposer2d
with in_ch, the stack finder) is for Bill's run."""

from __future__ import annotations

import numpy as np
import pytest

from atk_diffusion.detect import significance as S
from atk_diffusion.detect import stack as ST
from atk_diffusion.experiments import stack_ablation as AB
from atk_diffusion.learn.proposer_stack import check_composition, keep_indices
from helpers_cyclo import fsk4

FS = 48_000.0


def _noise(rng, n):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def test_every_channel_is_uniform_on_noise():
    rng = np.random.default_rng(1)
    imgs = []
    for _ in range(3):
        st = ST.stack_tile(_noise(rng, int(FS * 4)), FS, ST.StackGeometry(rows=8, nfft=256))
        imgs.append(st.image)
    allv = np.concatenate(imgs, axis=1)
    assert st.channels[:3] == ["energy", "cfar", "kurtosis"]
    assert any(c.startswith("alpha_") for c in st.channels)
    for i, c in enumerate(st.channels):
        t = S.tail_check(allv[i], (1.0, 2.0))
        for lv, (got, want) in t.items():
            assert 0.5 * want < got < 1.6 * want, (c, lv, got, want)


def test_alpha_slice_tells_a_clock_from_a_clockless_hump():
    """A noise-like hump (no clock) lights the power channels and not the
    α-slices; a 4800 sym/s C4FM (DMR-like) lights its α-slice at its own
    frequency."""
    rng = np.random.default_rng(2)
    n = int(FS * 4)
    z = _noise(rng, n)
    f = np.fft.fftfreq(n, 1 / FS)
    hump = np.fft.ifft(np.fft.fft(_noise(rng, n)) * (np.abs(f - 5_000) < 4_000))
    hump *= np.sqrt(2 * 8_000 / FS) / np.sqrt(np.mean(np.abs(hump) ** 2))
    b = int(256 * (5_000 / FS + 0.5))
    st = ST.stack_tile(hump + z, FS, ST.StackGeometry(rows=8, nfft=256))
    band = {c: float(st.image[i][:, b - 12:b + 12].max()) for i, c in enumerate(st.channels)}
    assert band["cfar"] > 4.0 and max(band[c] for c in band if c.startswith("alpha_")) < 3.5, band
    s = fsk4(FS, 4_800.0, n, rng) * np.exp(2j * np.pi * 5_000 * np.arange(n) / FS)
    st = ST.stack_tile(np.sqrt(10 ** 0.6 * 8_300 / FS) * s + z, FS,
                       ST.StackGeometry(rows=4, nfft=256))
    a = st.channel("alpha_8300")
    thr = S.family_threshold(1e-3, a.size)
    print(f"\n  C4FM +6 dB: alpha_8300 peak {a.max():.1f} (line {thr:.1f}) at bin "
          f"{int(np.argmax(a.max(axis=0)))} (signal at {b})")
    assert a.max() > thr and abs(int(np.argmax(a.max(axis=0))) - b) <= 16


def test_upsampled_lines_up_with_the_tile():
    rng = np.random.default_rng(3)
    st = ST.stack_tile(_noise(rng, int(FS)), FS, ST.StackGeometry(rows=8, nfft=128))
    up = st.upsampled(512)
    assert up.shape == (len(st.channels), 512, 128)
    assert np.array_equal(up[:, :64], np.repeat(st.image[:, :1], 64, axis=1))
    assert "xcorr" in st.meta["missing"] and st.meta["unit"].startswith("significance")


def test_composition_and_drop():
    ch = ["energy", "cfar", "kurtosis", "alpha_8300"]
    check_composition(ch, list(ch))
    with pytest.raises(ValueError):
        check_composition(ch, ch[::-1])
    assert keep_indices(ch, ["cfar"]) == [0, 2, 3]
    assert keep_indices(ch, None) is None
    with pytest.raises(ValueError):
        keep_indices(ch, ["nope"])


def test_ablation_plan_and_table(tmp_path):
    ch = ["energy", "cfar", "alpha_8300"]
    plan = AB.ablation_plan("rtlsdr_2400000_cu8", "ds1", ch)
    assert len(plan["jobs"]) == 4 and "--drop-channel" in plan["jobs"][1]["args"]

    def res(p):
        return {"snr_at": {"waterfall": {"dmr": {"pd50": p}, "p25": {"pd50": p + 1}}}}
    table = AB.ablation_table(res(-6.0), {"energy": res(-5.8), "cfar": res(-3.0),
                                          "alpha_8300": res(-7.5)})
    v = {r["channel"]: r["verdict"] for r in table["rows"]}
    assert v["cfar"].startswith("earns") and v["energy"] == "adds nothing measurable"
    assert v["alpha_8300"].startswith("HURTS")
    paths = AB.write_table(table, tmp_path)
    assert all(p.exists() for p in paths)


def test_command_lines_parse():
    from atk_diffusion.cli import build_parser
    ap = build_parser()
    a = ap.parse_args(["train", "proposer_stack", "--profile", "rtlsdr_2400000_cu8",
                       "--dataset", "d", "--name", "n", "--drop-channel", "cfar"])
    assert a.drop_channel == "cfar"
    a = ap.parse_args(["synth", "wideband", "--profile", "rtlsdr_2400000_cu8",
                       "--name", "n", "--scenes", "2", "--stack", "--stack-rows", "16"])
    assert a.stack and a.stack_rows == 16
