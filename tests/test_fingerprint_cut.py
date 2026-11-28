# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The fingerprint route on CUTS (plan C1): tiny synthetic emitters — two
radios of one model and a stranger — cut, enrolled, matched, with honest
scores and the open-set check. Full-size learned training waits on the GPU."""

from __future__ import annotations

import numpy as np
import pytest

from atk_diffusion import paths
from atk_diffusion.cut import cut as C
from atk_diffusion.experiments import fingerprint_eval as FE
from atk_diffusion.fingerprint import cut as FC
from atk_diffusion.fingerprint import library as L

PID = "rtlsdr_240000_cu8"
FS = 240_000.0
CENTER = 446.0e6
BOX = {"t0_s": 0.0, "t1_s": 0.2, "f_lo_hz": CENTER - 6e3, "f_hi_hz": CENTER + 6e3}


def _cut(rf, radio, rng, snr=28.0):
    x = FE.simulate_burst(radio, rng, fs=FS, center_hz=CENTER, duration_s=0.2,
                          snr_db=snr, lead_s=0.03)
    return C.make_cut(x, FS, CENTER, BOX, PID, rf, source={"epoch": 1.7e9})


@pytest.fixture()
def rf(tmp_path):
    return paths.RfData(tmp_path / "rf_data", create=True)


def test_enrol_then_match_the_right_radio(rf):
    a, b = FE.same_model_pair(4, 2)
    rng = np.random.default_rng(10)
    for _ in range(6):
        FC.add_cut(rf, _cut(rf, a, rng), "handheld A")
        FC.add_cut(rf, _cut(rf, b, rng), "handheld B")
    lib = L.EmitterLibrary(rf)
    assert sorted(e.name for e in lib.emitters.values()) == ["handheld A", "handheld B"]
    assert all(e.observations() == 6 for e in lib.emitters.values())
    res = FC.match_cut(rf, _cut(rf, a, rng))
    label, score, why = res["rows"][0]
    assert label == "handheld A", res["words"]
    assert 0.0 <= score <= 1.0 and "threshold" in why and "SNR" in why
    assert "PROPOSAL" in res["words"] and res["tier"] == "proposed"


def test_empty_library_is_unknown_and_nameless_add_refused(rf):
    a = FE.same_model_pair(5, 1)[0]
    rng = np.random.default_rng(11)
    cf = _cut(rf, a, rng)
    res = FC.match_cut(rf, cf)
    assert res["rows"][0][0] == L.UNKNOWN
    with pytest.raises(FC.FingerprintRefused, match="name the radio"):
        FC.add_cut(rf, cf, "")


def test_open_set_check_names_the_feature():
    lib = L.EmitterLibrary.__new__(L.EmitterLibrary)
    lib.emitters, lib.sightings, lib.threshold, lib.calibration = {}, [], None, {}
    from atk_diffusion.fingerprint.features import NAMES, Fingerprint
    em = L.Emitter("EMT-0001", "A", PID)
    rng = np.random.default_rng(1)
    base = {n: 0.0 for n in NAMES}
    for _ in range(8):
        em.add(np.array([base[n] + 0.01 * rng.standard_normal() for n in NAMES]))
    lib.emitters[em.emitter_id] = em
    far = dict(base, cfo_ppm=5.0)
    z = lib.feature_z(Fingerprint(far, profile=PID), "EMT-0001")
    assert abs(z["cfo_ppm"]) > FC.Z_FEATURE_MAX
