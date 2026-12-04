# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""M5 of the multi-waterfall plan, the toolkit side: the dwell worker with a
scripted IQ source in place of the SDR — the dwell runs, the waterfall
calms, a planted −15 dB feature emerges, the recording and result are
written. numpy only."""

from __future__ import annotations

import io
import json

import numpy as np

from atk_diffusion.cyclo import dwell as D
from atk_diffusion.cli import main


def test_scripted_dwell_emerges_and_writes(tmp_path, rf):
    spec = D.DwellSpec(profile="rtlsdr_2400000_cu8", center_hz=462_562_500.0,
                       input_fs=48_000.0, duration_s=100.0, source="scripted",
                       snr_db=-15.0, out_dir=str(tmp_path / "dw"), row_s=5.0)
    res = D.run(spec, rf)
    rows = np.load(tmp_path / "dw" / "dwell_rows.npz")
    conj_peak = rows["cyclic"][:, 1].max(axis=1)
    print("\n  conjugate significance per row:", conj_peak.round(1).tolist())
    assert conj_peak[-1] > conj_peak[0] + 10 and conj_peak[-1] > res["threshold"]
    f = [x for x in res["features"] if x["conj"]]
    assert f and abs(f[0]["alpha_hz"] - 1_200.0) < 5 and "carrier" in f[0]["words"]
    assert (tmp_path / "dw" / "dwell_result.json").exists()
    rec = res["recording"]
    assert rec and rec.endswith("dwell.sigmf-data") and str(rf.root) in rec
    assert res["recorded_bytes"] > 0 and rows["energy"].shape[1] == 256


def test_stdin_bytes_are_decoded_in_each_format():
    z = np.array([0.5 + 0.25j, -0.5 - 1j], np.complex64)
    assert np.allclose(D.decode(z.tobytes(), "cf32"), z)
    ci16 = (np.array([16384, -8192, -16384, 32767], np.int16)).tobytes()
    assert np.allclose(D.decode(ci16, "ci16"), [0.5 - 0.25j, -0.5 + 0.99997j], atol=1e-4)
    cu8 = bytes([255, 0, 128, 127])
    out = D.decode(cu8, "cu8")
    assert out.size == 2 and abs(out[0].real - 1.0) < 1e-6


def test_stdin_dwell_and_the_cli(tmp_path):
    rng = np.random.default_rng(3)
    raw = ((rng.standard_normal(96_000) * 20 + 127.5).clip(0, 255).astype(np.uint8)).tobytes()
    spec = D.DwellSpec(profile="rtlsdr_2400000_cu8", center_hz=1e8, input_fs=48_000.0,
                       fmt="cu8", out_dir=str(tmp_path / "s"), record=False, row_s=0.25)
    res = D.run(spec, None, stdin=io.BytesIO(raw))
    assert res["t_s"] > 0.9 and res["features"] == []
    p = tmp_path / "spec.json"
    p.write_text(json.dumps({"profile": "rtlsdr_2400000_cu8", "center_hz": 1e8,
                             "input_fs": 48_000, "duration_s": 3, "source": "scripted",
                             "record": False, "row_s": 1}))
    assert main(["dwell", "run", "--spec", str(p), "--rf-data", str(tmp_path / "rf")]) == 0
    assert (tmp_path / "dwell_result.json").exists()


def test_candidate_classes_for_4800():
    names = D.candidate_classes(4_800.0, False)
    assert {"p25", "dmr"} <= set(names), names
    assert D.candidate_classes(1_200.0, True) == []


def test_scripted_pair_dwell_keeps_the_cross_spectrum(tmp_path):
    spec = D.DwellSpec(profile="x", center_hz=1e8, input_fs=48_000.0, duration_s=12.0,
                       source="scripted", snr_db=-10.0, out_dir=str(tmp_path), record=False,
                       row_s=4.0, pair=True)
    res = D.run(spec)
    rows = np.load(tmp_path / "dwell_rows.npz")
    assert rows["xcorr"].shape[1] == 256 and res["xcorr"]["best_significance"] > 10
    z = np.array([[1 + 1j, 2 + 0j], [3 - 1j, 4 + 4j]], np.complex64)   # a0 b0, a1 b1
    out = D.decode(z.tobytes(), "cf32x2")
    assert out.shape == (2, 2) and out[1, 1] == 4 + 4j
