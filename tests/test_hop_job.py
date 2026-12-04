"""The hop page's worker (multi-waterfall MH step 4): the scripted hopper
followed and dehopped, the files the page draws, two hoppers in two colours,
a recording, and the CLI. numpy only."""

import json
import subprocess
import sys

import numpy as np

from atk_diffusion.cyclo import hop_job as J
from atk_diffusion.cyclo import hops as H


def test_scripted_hopper_is_followed_and_written(tmp_path):
    spec = J.HopSpec(source="scripted", out_dir=str(tmp_path), seconds=6.0, snr_db=3.0)
    res = J.run(spec)
    assert res["ok"] and len(res["emitters"]) == 1
    em = res["emitters"][0]
    assert abs(em["rate_hz"] - 5_000.0) < 50
    assert em["colour"] == H.EMITTER_COLOURS[0]
    assert em["dehop_significance"] > em["best_single_hop_significance"]
    acc = em["accuracy"]
    assert acc["hit_rate"] > 0.7 and acc["false_rate"] < 0.1, acc
    assert abs(em["hop_rate_hz"] - 50.0) < 3
    z = np.load(tmp_path / "hops_rows.npz")
    assert z["energy"].ndim == 2 and z["f"].size == z["energy"].shape[1]
    assert z["dehop_cyc_0"].shape[0] > 3
    assert (tmp_path / em["dehopped"]).stat().st_size > 0
    st = json.loads((tmp_path / "hops_state.json").read_text())
    assert st["stage"] == "done"
    assert "incoherent" in res["limits"]


def test_two_hoppers_two_colours(tmp_path):
    spec = J.HopSpec(source="scripted", out_dir=str(tmp_path), seconds=6.0, snr_db=6.0,
                     second_rate_hz=3_200.0)
    res = J.run(spec)
    rates = sorted(e["rate_hz"] for e in res["emitters"])
    assert len(rates) == 2 and abs(rates[0] - 3_200) < 60 and abs(rates[1] - 5_000) < 60
    assert len({e["colour"] for e in res["emitters"]}) == 2
    for e in res["emitters"]:
        assert e["accuracy"]["hit_rate"] > 0.5, e["accuracy"]


def test_noise_follows_nothing(tmp_path):
    res = J.run(J.HopSpec(source="scripted", out_dir=str(tmp_path), seconds=4.0,
                          snr_db=-300.0, seed=4))
    assert res["emitters"] == [] and "no symbol rate" in res["words"]


def test_recording_and_cli(tmp_path):
    spec = J.HopSpec(source="scripted", seconds=3.0, snr_db=6.0)
    x, _truth = J.scripted_hopper(spec)
    raw = tmp_path / "rec.cf32"
    x.astype(np.complex64).tofile(raw)
    sp = J.HopSpec(source="file", path=str(raw), fmt="cf32", input_fs=spec.input_fs,
                   center_hz=100e6, out_dir=str(tmp_path / "job"))
    (tmp_path / "job").mkdir()
    sp.save(tmp_path / "job" / "spec.json")
    r = subprocess.run([sys.executable, "-m", "atk_diffusion", "hops", "run",
                        "--spec", str(tmp_path / "job" / "spec.json")],
                       capture_output=True, text=True, timeout=160)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads((tmp_path / "job" / "hops_result.json").read_text())
    assert res["emitters"] and abs(res["center_hz"] - 100e6) < 1
    assert all(abs(h["centre_hz"] - 100e6) < 0.2e6 for h in res["hops"])
