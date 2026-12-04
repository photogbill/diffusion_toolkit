# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""Model Training plan P4: signal by ear — the demodulators, the log-mel
picture, the type's listening card, the verdict's honesty and the CLI.
Quick, numpy only (the trainer needs PyTorch)."""

from __future__ import annotations

import numpy as np
import pytest

from atk_diffusion.library import audio as A


def _tone_power(a, sr, f):
    S = np.abs(np.fft.rfft(a)) ** 2
    fr = np.fft.rfftfreq(a.size, 1 / sr)
    k = np.argmin(np.abs(fr - f))
    return S[max(0, k - 2):k + 3].sum() / S.sum()


def test_demodulators_recover_a_tone():
    fs, n, f = 48_000.0, 48_000, 1000.0
    t = np.arange(n) / fs
    msg = np.sin(2 * np.pi * f * t)
    fm = np.exp(1j * 2 * np.pi * 2500 * np.cumsum(msg) / fs)
    assert _tone_power(A.demodulate(fm, fs, "nfm"), fs, f) > 0.8
    am = (1 + 0.5 * msg).astype(complex)
    assert _tone_power(A.demodulate(am, fs, "am"), fs, f) > 0.8
    usb = np.exp(1j * 2 * np.pi * f * t)          # a tone above the carrier
    assert np.std(A.demodulate(usb, fs, "usb")) > 0.5
    assert np.std(A.demodulate(usb, fs, "lsb")) < 0.05   # the other side is cut
    with pytest.raises(ValueError):
        A.demodulate(usb, fs, "cw")


def test_example_has_a_fixed_shape():
    fs = 24_000.0
    x = np.exp(1j * 2 * np.pi * 300 * np.arange(int(fs * 3.1)) / fs)
    a, lm = A.example(x, fs, "nfm")
    assert a.size == int(A.SECONDS * A.AUDIO_RATE)
    short = x[: int(fs * 0.4)]
    a2, lm2 = A.example(short, fs, "am")
    assert lm.shape == lm2.shape and lm.shape[0] == A.N_MELS
    assert np.isfinite(lm).all()
    assert A.resample(np.ones(48_000), 48_000, 8_000).size == 8_000


def test_listening_card(tmp_path):
    from atk_diffusion.library import store
    from atk_diffusion.paths import RfData
    rf = RfData(tmp_path, create=True)
    pid = "rtlsdr_2400000_cu8"
    lib = store.TrainingLibrary(rf, pid)
    lib.new_type("pager_x", label="A pager", family="fsk")
    assert A.get_listen(lib, "pager_x") == {"clear": False, "mode": "nfm"}
    A.set_listen(rf, pid, "pager_x", True, "am")
    rows = A.listening(rf, pid)
    assert rows[0]["type"] == "pager_x" and rows[0]["clear"] and rows[0]["mode"] == "am"
    with pytest.raises(store.LibraryError):
        A.set_listen(rf, pid, "pager_x", True, "cw")
    with pytest.raises(Exception):
        A.set_listen(rf, pid, "nope", True, "nfm")
    with pytest.raises(store.LibraryError):
        A.build_audio_dataset(rf, pid, "none", types=())


def test_the_verdict_says_where_listening_adds_and_where_not():
    from atk_diffusion.learn import audioclass as AC
    pt = {"dmr": {"audio": 0.95, "iq": 0.70}, "nfm": {"audio": 0.80, "iq": 0.79},
          "p25": {"audio": 0.40, "iq": 0.90}, "mine": {"audio": 0.9, "iq": None},
          "noise": {"audio": 1.0, "iq": None}}
    v = AC.verdict(pt)
    assert "ADDS something for dmr" in v and "adds nothing for nfm" in v
    assert "worse than the I/Q recognizer for p25" in v and "No I/Q comparison for mine" in v
    assert "noise" not in v.split("No I/Q")[-1]
    v = AC.verdict({"dmr": {"audio": 0.9, "iq": None}})
    assert "how well it hears" in v
    acc = AC.per_type_accuracy([0, 1, 1, 0], [0, 1, 0, 0], ["a", "b"])
    assert acc["a"]["accuracy"] == pytest.approx(2 / 3) and acc["b"]["n"] == 1


def test_cli_knows_by_ear():
    from atk_diffusion import cards, cli
    assert "audioclass" in cli.TRAIN_KINDS and "audioclass" in cards.KINDS
    ap = cli.build_parser()
    a = ap.parse_args(["library", "listen", "--profile", "rtlsdr_2400000_cu8",
                       "--type", "t", "--mode", "usb"])
    assert a.mode == "usb" and not a.not_clear
    a = ap.parse_args(["library", "audio", "--profile", "rtlsdr_2400000_cu8",
                       "--name", "n"])
    assert a.seconds == 2.0
    a = ap.parse_args(["train", "audioclass", "--profile", "rtlsdr_2400000_cu8",
                       "--dataset", "d", "--iq-model", "m"])
    assert a.iq_model == "m" and a.epochs == 30
