"""ABI 5's FAM on the card, the toolkit side: scf.fam takes the card only
when it answers and the surface is worth it, and gives numpy's surface
otherwise. No card here: the routing is checked with a numpy stand-in for
atk_gpu.fam; the card itself is refereed by atk_gpu's test_fam_referee.py."""

import numpy as np

from atk_diffusion.cyclo import scf


def _x(n=4000, seed=2):
    r = np.random.default_rng(seed)
    return ((r.standard_normal(n) + 1j * r.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)


def test_cpu_and_auto_agree_without_a_card():
    x = _x()
    a = scf.fam(x, 48_000.0, channel_fft=32, hop=8, engine="cpu")
    b = scf.fam(x, 48_000.0, channel_fft=32, hop=8, engine="auto")
    assert np.array_equal(a.magnitude, b.magnitude) and "card" not in b.method


def test_the_card_route_is_taken_when_it_answers(monkeypatch):
    x = _x()
    ref = scf.fam(x, 48_000.0, channel_fft=32, hop=8, engine="cpu")
    calls = []

    def fake(x_, fs, np_, hop_, p, win, conj, normalized, a_max, n_a, n_f, engine):
        calls.append((np_, hop_, p, n_a, n_f, engine))
        return ref.magnitude.copy()
    monkeypatch.setattr(scf, "_fam_card", fake)
    small = scf.fam(x, 48_000.0, channel_fft=32, hop=8, engine="auto")
    assert not calls and "card" not in small.method          # too small to bother the card
    got = scf.fam(x, 48_000.0, channel_fft=32, hop=8, engine="gpu")
    assert calls and calls[0][:2] == (32, 8) and "on the card" in got.method
    assert np.array_equal(got.magnitude, ref.magnitude) and got.extra["engine"] == "gpu"
    monkeypatch.setattr(scf, "_fam_card", lambda *a, **k: None)
    back = scf.fam(x, 48_000.0, channel_fft=32, hop=8, engine="gpu")
    assert np.array_equal(back.magnitude, ref.magnitude) and "card" not in back.method
