"""ABI 5 on the toolkit side: when the survey's channelizer (Bill's PFB on
the card) and its pyramid are both on the card, the channels go straight
from one to the other. No card here: numpy stand-ins with atk_gpu's
interfaces check the routing and the bookkeeping; the card itself is
refereed by atk_gpu's test_cyclic_referee.py (mg_cyclic.bat)."""

import numpy as np

from atk_diffusion.cyclo import gpu as G
from atk_diffusion.cyclo import pfb as P
from atk_diffusion.cyclo.survey import Survey


class FakeCardPfb:
    """atk_gpu.Pfb's process_keep, on numpy: the last block stays 'on the card'."""

    def __init__(self, inner, max_n):
        self.inner, self.max_n = inner, int(max_n)
        self.last = None

    def process_keep(self, ins, nel=1):
        assert ins[0].size <= self.max_n
        out = self.inner.process_n(ins, nel)
        self.last = out.reshape(-1, out.shape[2])
        return out.shape[2]

    def process_n(self, ins, nel):
        return self.inner.process_n(ins, nel)

    def reset(self):
        self.inner.reset()


class FakeFeed:
    """CyclicSpectra's ABI 5 feed, on numpy: a ring, a segment every n."""

    def __init__(self, C, n):
        self.C, self.n = C, n
        self.ring = np.zeros((C, 0), np.complex64)
        self.segments = []
        self.resets = 0

    def can_feed(self):
        return True

    def feed_pfb(self, pfb, chan_map, w, d):
        self.ring = np.concatenate([self.ring, pfb.last[np.asarray(chan_map)]], axis=1)
        k = 0
        while self.ring.shape[1] >= self.n:
            self.segments.append(self.ring[:, :self.n].copy())
            self.ring = self.ring[:, self.n:]
            k += 1
        return k

    def feed_read(self):
        return self.ring.copy()

    def feed_reset(self):
        self.ring = self.ring[:, :0]
        self.resets += 1

    def reset(self):
        pass


def _card_bank(fs, ch, max_n=5_000):
    bank = P.ChannelBank(fs, ch, engine="numpy")
    bank.pfb = FakeCardPfb(P.NumpyPfb(fs, bank.nchan, bank.os, bank.K, bank.atten, max_nel=2), max_n)
    bank.engine = "gpu"
    return bank


def _noise(n, seed=1):
    r = np.random.default_rng(seed)
    return ((r.standard_normal(n) + 1j * r.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)


def test_resident_blocks_are_the_round_trip_channels():
    fs, ch = 192_000.0, 12_000.0
    x = _noise(50_000)
    ref = P.ChannelBank(fs, ch, engine="numpy").push(x)
    bank = _card_bank(fs, ch)
    assert bank.can_stay_on_card()
    got = []
    made = bank.push_resident(x[:21_111], lambda p: got.append(p.last[bank.chan_map]))
    made += bank.push_resident(x[21_111:], lambda p: got.append(p.last[bank.chan_map]))
    Y = np.concatenate(got, axis=1)
    assert made == Y.shape[1] == ref.shape[1] and bank.pos == x.size
    assert np.max(np.abs(Y - ref)) < 1e-5
    # the seamless move still works after resident pushes
    bank.move_to("numpy", why="test")
    assert bank.engine == "numpy"


def test_card_pyramid_feed_bookkeeping_and_the_ring_comes_home():
    class Acc:
        def __init__(self):
            self.n = 0

        def _decay(self):
            return 0.9

        def note_segment(self, w):
            self.n += 1

        def reset(self, why=""):
            self.n = 0

    cp = G.CardPyramid.__new__(G.CardPyramid)
    cp.C, cp.acc = 3, {0.25: Acc(), 4.0: Acc()}
    cp.handle = FakeFeed(3, 64)
    cp._pending = np.zeros((3, 0), np.complex64)
    pfb = FakeCardPfb(None, 1)
    pfb.last = np.arange(5 * 150, dtype=np.float32).reshape(5, 150).astype(np.complex64)
    k = cp.feed_pfb(pfb, [4, 0, 2])
    assert k == 2 and all(a.n == 2 for a in cp.acc.values())
    w = cp.waiting()
    assert w.shape == (3, 22) and w[0, 0] == pfb.last[4, 128]
    cp.reset("t")
    assert cp.handle.resets == 1 and cp.waiting().shape == (3, 0)


def test_survey_routes_through_the_card_when_both_are_there(tmp_path):
    fs = 192_000.0
    sv = Survey(fs, 0.0, channel_hz=12_000.0, levels_s=(0.25,), engine="cpu",
                tier_file=tmp_path / "none.json")
    assert not sv._resident_ok()                      # CPU: the round trip
    sv.chz = _card_bank(fs, 12_000.0)

    class Pyr:
        engine = "gpu"

        def __init__(self, C, n):
            self.handle = FakeFeed(C, n)
            self.fed = 0

        def can_feed(self):
            return True

        def feed_pfb(self, pfb, chan_map):
            k = self.handle.feed_pfb(pfb, chan_map, None, None)
            self.fed += k
            return k

        def push(self, Y):
            raise AssertionError("the round trip ran")

    sv.pyr = Pyr(sv.chz.channels, 256)
    assert sv._resident_ok()
    sv.push(_noise(40_000))
    hops = sv.chz.hops
    assert sv.pyr.fed == hops // 256 and sv.pyr.fed > 0
    assert "straight into the accumulator" in sv.status()["words"]
