"""The DF Hopper (Bill, 2026-12-04): every burst between two frequencies
DF'd with its bandwidth measured; a predictable order integrated over every
hop. A scripted hopper on a five-element circle (the Kraken's), steered at
each hop's own frequency. Uses atkdf's estimator when it imports (Bill's
environment), the built-in circle otherwise — the scripted array is built
from the same manifold, so either is self-consistent."""

import numpy as np

from atk_diffusion.cyclo import hop_df as D
from atk_diffusion.cyclo import hop_job as J

FS, FC = 400_000.0, 446.0e6


def _err(a, b):
    return (a - b + 180) % 360 - 180


def test_random_order_every_burst_is_dfd(tmp_path):
    res = J.run(J.HopSpec(source="scripted", out_dir=str(tmp_path), seconds=4.0, snr_db=3.0,
                          order="random", df=True, center_hz=FC, bearing_deg=70.0,
                          f_lo_hz=FC - 160e3, f_hi_hz=FC + 160e3))
    b = res["bursts"]
    assert len(b) >= 160                                   # of 200 hops
    err = np.array([_err(x["theta_deg"], 70.0) for x in b])
    assert np.sqrt(np.mean(err ** 2)) < 3.0
    e0 = res["emitters"][0]
    assert 4_500 < e0["bw_hz"] < 7_500 and abs(_err(e0["theta_deg"], 70.0)) < 1.0
    assert not res["integrated"] and all(res["f_lo_hz"] <= x["f_hz"] <= res["f_hi_hz"] for x in b)


def test_predictable_order_integrates_every_hop(tmp_path):
    res = J.run(J.HopSpec(source="scripted", out_dir=str(tmp_path), seconds=4.0, snr_db=-4.0,
                          order="cycle", df=True, center_hz=FC, bearing_deg=70.0))
    assert res["pattern"]["predictable"]
    it = res["integrated"]
    assert it["hops"] > len(res["bursts"])                 # hops too weak to see alone count too
    assert abs(_err(it["theta_deg"], 70.0)) < 1.0
    assert it["statistical_sigma_deg"] < 0.5
    single = np.array([_err(x["theta_deg"], 70.0) for x in res["bursts"]])
    assert abs(_err(it["theta_deg"], 70.0)) < np.sqrt(np.mean(single ** 2))


def test_two_hoppers_two_bearings():
    man, geo, _w = D.make_array({"n": 5, "radius_m": 0.18})
    Xa, _ = D.scripted_array(FS, 3.0, FC, 70.0, 6.0, order="random", manifold=man, seed=1)
    Xb, _ = D.scripted_array(FS, 3.0, FC, 200.0, 6.0, rate_hz=3_200.0, hop_rate=37.0,
                             order="random", manifold=man, seed=2)
    noise = Xb - Xb                                        # (both carry unit noise: keep the sum's level)
    X = (Xa + Xb + noise) / np.sqrt(2)
    cm = D.cell_map(X, FS, FC)
    bursts = D.df_bursts(cm, man, geo)
    em = D.group_emitters(bursts)
    big = [e for e in em if e["bursts"] >= 20]
    assert len(big) >= 2
    found = sorted(e["theta_deg"] for e in big[:2])
    assert abs(_err(found[0], 70.0)) < 3.0 and abs(_err(found[1], 200.0)) < 3.0


def test_occupied_bandwidth_interpolates():
    e = np.zeros(20)
    e[8:12] = 1.0
    bw, c = D.occupied_bw(e, 1_000.0)
    assert 3_400 < bw < 4_000 and abs(c - 10.0) < 0.01


def test_kraken_channels_reach_the_estimator_in_element_order(tmp_path):
    """cf32 × 5 on stdin in RECEIVER-channel order, a cabling map that is not
    the identity: the bearing must still be the true one."""
    import io
    cmap = [2, 0, 1, 4, 3]                                  # element e is fed by channel cmap[e]
    arr = {"kind": "uca", "n": 5, "radius_m": 0.18, "channel_of_element": cmap}
    man, _geo, _w = D.make_array({"n": 5, "radius_m": 0.18})
    Xel, _ = D.scripted_array(FS, 2.0, FC, 135.0, 6.0, order="random", manifold=man, seed=5)
    chans = np.empty_like(Xel)
    for e, c in enumerate(cmap):
        chans[c] = Xel[e]
    raw = np.ascontiguousarray(chans.T).astype(np.complex64).tobytes()
    res = J.run(J.HopSpec(source="stdin", out_dir=str(tmp_path), input_fs=FS, center_hz=FC,
                          max_seconds=2.0, df=True, array=arr), stdin=io.BytesIO(raw))
    assert res["emitters"] and abs(_err(res["emitters"][0]["theta_deg"], 135.0)) < 2.0
