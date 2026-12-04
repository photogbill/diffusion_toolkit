# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""M7 of the multi-waterfall plan: the measurement runs end to end on a tiny
setting, writes its curves and its verdict either way. numpy only."""

from __future__ import annotations

import json

from atk_diffusion.cli import main
from atk_diffusion.experiments import multi_waterfall as M


def test_tiny_measurement_writes_curves_and_verdict(tmp_path):
    r = M.run(None, classes=("bpsk",), snrs_db=(-24, -12, 0), dwells=(1, 2),
              window_s=0.25, trials=4, noise_trials=10, xcorr=False, breathe=True,
              out_dir=tmp_path)
    assert set(r["methods"]) == {"energy_1x", "accumulated_1x", "energy_2x", "accumulated_2x"}
    assert all(len(r["curves"][m]["bpsk"]) == 3 for m in r["methods"])
    assert r["verdict"] and any("dwell" in s for s in r["verdict"])
    cv = json.loads((tmp_path / "curves.json").read_text())
    assert cv["colours"]["energy_1x"] == "#e0e0e0" and "breathe" in cv


def test_the_command_line(tmp_path):
    rc = main(["experiment", "multi-waterfall", "--profile", "rtlsdr_2400000_cu8",
               "--rf-data", str(tmp_path / "rf"), "--classes", "qpsk", "--snrs=-12,0",
               "--dwells", "1", "--window", "0.25", "--trials", "2", "--noise-trials", "6"])
    assert rc == 0
    assert list((tmp_path / "rf").rglob("curves.json"))
