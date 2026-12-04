# Copyright (c) 2026 William R. Duncan. All rights reserved. See LICENSE.
"""The audio recognizer: a small CNN on the log-mel picture of what a signal
SOUNDS like (ATK Model Training plan, P4; train kind `audioclass`).

    train(rf, profile, dataset_dir, out_name, epochs=30, iq_model=None, ...)

The dataset is `library.audio.build_audio_dataset`'s: the ticked signal
types' cuts, demodulated the way each is listened to, as log-mel pictures,
with the library's own train / validation / test roles (validation and test
are REAL recordings only).

THE MODEL. Four conv blocks (3×3, batch norm, ReLU, 2×2 pooling; 16→32→
64→96 channels), global average pooling, dropout, one linear layer. Small
on purpose: the examples are few and the picture is coarse.

THE TOOLKIT'S USUAL HONESTY:
  * temperature scaling on the validation split (the calibrated confidence
    is what the card's threshold is set on);
  * an honest UNKNOWN: the calibrated confidence below which an answer is
    "unknown" is the one that keeps 95 % of the correct validation answers;
    the test numbers report both the plain accuracy and how often the model
    said "unknown";
  * a NOISE class (from the dataset) for "nothing here".

THE QUESTION THAT MATTERS: does listening add anything? When `iq_model` (a
trained 1D classifier, `classifier1d`, for the same receiver) is given,
the SAME held-out test cuts — the dataset keeps their I/Q — are run through
it, and the card's `metrics.per_type` puts the two accuracies side by side
for every type both know; the verdict sentence says, type by type, where
listening beats the I/Q recognizer and where it adds nothing.

Wiring this into live AI Detect as a late voter is NOT in this plan.

Writes `rf_data\\<profile>\\models\\<name>\\`: model.onnx (input `logmel`
[1, 1, n_mels, frames], output `logits`), model.pt, card.json (kind
`audioclass`).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from atk_diffusion import cards as _cards
from atk_diffusion.learn import common as K

log = logging.getLogger(__name__)

KIND = "audioclass"
KEEP_CORRECT = 0.95
ADDS = 0.05                    # five points of accuracy = "listening adds"


def load_split(dataset_dir, split: str) -> dict | None:
    p = Path(dataset_dir) / split / "shard_000.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def per_type_accuracy(pred, label, classes: list) -> dict:
    out = {}
    pred = np.asarray(pred)
    label = np.asarray(label)
    for i, c in enumerate(classes):
        sel = label == i
        out[c] = {"n": int(sel.sum()),
                  "accuracy": float(np.mean(pred[sel] == i)) if sel.any() else None}
    return out


def iq_accuracy(iq_model, profile: str, test: dict, classes: list) -> tuple[dict, str]:
    """The I/Q recognizer on the same held-out cuts: ({type: {n, accuracy}},
    words). A type the I/Q model does not know, or a cut of another rate
    class, is left out and said."""
    from atk_diffusion.detect.onnx_models import Classifier1D
    clf = Classifier1D(iq_model, profile)
    names = list(clf.classes)
    rate = clf.canonical_rate
    iq = test.get("iq")
    if iq is None:
        return {}, "the dataset kept no I/Q for its test cuts"
    out: dict = {}
    keep = [j for j in range(len(test["label"]))
            if classes[int(test["label"][j])] in names
            and (not rate or abs(float(test["iq_rate"][j]) - rate) < 1e-6 * rate)]
    if not keep:
        return {}, (f"the I/Q recognizer {clf.name} knows none of these types at "
                    "their rate class")
    W = int(clf.iq_len)
    wins = np.stack([np.asarray(iq[j])[:W] if iq.shape[1] >= W else
                     np.pad(np.asarray(iq[j]), (0, W - iq.shape[1])) for j in keep])
    res = clf.run(wins)
    for j, top in zip(keep, res.top):
        t = classes[int(test["label"][j])]
        o = out.setdefault(t, {"n": 0, "right": 0})
        o["n"] += 1
        o["right"] += int(top == t)
    for t, o in out.items():
        o["accuracy"] = o["right"] / o["n"] if o["n"] else None
        o.pop("right")
    missing = [c for c in classes if c not in names and c != "noise"]
    words = (f"the I/Q recognizer {clf.name} on the same {len(keep)} held-out cuts"
             + (f"; it does not know {', '.join(missing)}" if missing else ""))
    return out, words


def verdict(per_type: dict) -> str:
    adds, same, worse, alone = [], [], [], []
    for t, r in per_type.items():
        if t == "noise":
            continue
        a, i = r.get("audio"), r.get("iq")
        if a is None:
            continue
        if i is None:
            alone.append(t)
        elif a >= i + ADDS:
            adds.append(f"{t} ({a:.0%} by ear against {i:.0%} by I/Q)")
        elif a <= i - ADDS:
            worse.append(f"{t} ({a:.0%} against {i:.0%})")
        else:
            same.append(t)
    bits = []
    if adds:
        bits.append("Listening ADDS something for " + "; ".join(adds) + ".")
    if same:
        bits.append("It adds nothing for " + ", ".join(same)
                    + " (within five points of the I/Q recognizer).")
    if worse:
        bits.append("It does worse than the I/Q recognizer for " + "; ".join(worse) + ".")
    if alone:
        bits.append("No I/Q comparison for " + ", ".join(alone) + ".")
    if not (adds or same or worse):
        bits.append("No I/Q recognizer was compared, so this says how well it "
                    "hears, not whether hearing adds anything.")
    return " ".join(bits)


def _net(n_classes: int, n_mels: int, frames: int):
    torch = K.require_torch()
    from torch import nn

    def block(ci, co):
        return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co),
                             nn.ReLU(inplace=True), nn.MaxPool2d(2))

    class AudioNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(block(1, 16), block(16, 32), block(32, 64),
                                      block(64, 96))
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, n_classes))

        def forward(self, x):
            h = self.body(x)
            return self.head(h.mean(dim=(2, 3)))
    _ = torch
    return AudioNet()


def train(rf, profile: str, dataset_dir, out_name: str, epochs: int = 30, *,
          iq_model=None, batch_size: int = 32, lr: float = 1e-3,
          device: str = "auto", seed: int = 0, threads: int | None = None,
          overwrite: bool = False, progress=None, should_stop=None) -> Path:
    torch = K.require_torch()
    import torch.nn.functional as Fn
    from atk_diffusion.learn import export as X
    K.set_threads(threads)
    K.seed_everything(seed)
    dev, dev_words = K.pick_device(device)
    m = K.open_dataset(dataset_dir, profile, "audio", rf=rf)
    classes = list(m["classes"])
    tr, va, te = (load_split(dataset_dir, s) for s in ("train", "val", "test"))
    if tr is None or len(tr["label"]) == 0:
        raise K.DatasetRefused(f"{m.get('name')!r} has no training examples")
    model_dir = K.new_model_dir(rf, profile, out_name, overwrite=overwrite)
    run = K.Run.start(rf, profile, f"{KIND}_{out_name}",
                      {"dataset": str(dataset_dir), "epochs": epochs, "lr": lr,
                       "batch_size": batch_size, "seed": seed}, progress)
    run.log(dev_words)
    X_tr = torch.from_numpy(tr["logmel"].astype(np.float32))[:, None]
    y_tr = torch.from_numpy(tr["label"].astype(np.int64))
    mu, sd = float(X_tr.mean()), float(X_tr.std()) or 1.0
    n_mels, frames = X_tr.shape[2], X_tr.shape[3]
    net = _net(len(classes), n_mels, frames).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    counts = np.bincount(tr["label"], minlength=len(classes)).astype(np.float64)
    wts = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(classes),
                       dtype=torch.float32, device=dev)

    def logits_of(arr):
        net.eval()
        out = []
        with torch.no_grad():
            x = torch.from_numpy(arr.astype(np.float32))[:, None]
            for i in range(0, len(x), 128):
                out.append(net(((x[i:i + 128] - mu) / sd).to(dev)).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, len(classes)))

    best, best_state = -1.0, None
    rng = np.random.default_rng(seed)
    for ep in range(int(epochs)):
        if should_stop is not None and should_stop():
            run.log("stopped")
            break
        net.train()
        order = rng.permutation(len(y_tr))
        tot = 0.0
        for i in range(0, len(order), batch_size):
            idx = torch.from_numpy(order[i:i + batch_size])
            xb = ((X_tr[idx] - mu) / sd).to(dev)
            # time shift: a sound is the same sound a little later
            xb = torch.roll(xb, int(rng.integers(-8, 9)), dims=3)
            loss = Fn.cross_entropy(net(xb), y_tr[idx].to(dev), weight=wts)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        acc = None
        if va is not None and len(va["label"]):
            acc = float(np.mean(np.argmax(logits_of(va["logmel"]), 1) == va["label"]))
            if acc > best:
                best = acc
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        run.metric(epoch=ep + 1, loss=tot / len(y_tr), val_acc=acc)
        run.log(f"[{int(90 * (ep + 1) / epochs)}%] epoch {ep + 1}/{epochs} loss "
                f"{tot / len(y_tr):.4f}" + (f", validation accuracy {acc:.3f}"
                                            if acc is not None else ""))
    if best_state is not None:
        net.load_state_dict(best_state)
    # -- calibration and the honest unknown ---------------------------------
    T, thr = 1.0, 0.0
    if va is not None and len(va["label"]):
        zv = torch.from_numpy(logits_of(va["logmel"]))
        yv = torch.from_numpy(va["label"].astype(np.int64))
        t = torch.zeros(1, requires_grad=True)
        o = torch.optim.LBFGS([t], lr=0.1, max_iter=100)

        def closure():
            o.zero_grad()
            ls = Fn.cross_entropy(zv / torch.exp(t), yv)
            ls.backward()
            return ls
        o.step(closure)
        T = float(torch.exp(t))
        pv = torch.softmax(zv / T, 1).numpy()
        ok = np.argmax(pv, 1) == va["label"]
        if ok.any():
            thr = float(np.quantile(pv[ok].max(1), 1.0 - KEEP_CORRECT))
    run.log(f"temperature {T:.3f}; unknown below a calibrated confidence of {thr:.3f}")
    # -- held-out ------------------------------------------------------------
    per_type, overall, unknown_rate, iq_words = {}, None, None, ""
    if te is not None and len(te["label"]):
        z = logits_of(te["logmel"]) / T
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        pred = np.argmax(p, 1)
        overall = float(np.mean(pred == te["label"]))
        unknown_rate = float(np.mean(p.max(1) < thr))
        aud = per_type_accuracy(pred, te["label"], classes)
        iq = {}
        if iq_model:
            try:
                iq, iq_words = iq_accuracy(iq_model, profile, te, classes)
            except Exception as e:                          # noqa: BLE001
                log.warning("the I/Q comparison failed", exc_info=True)
                iq_words = f"the I/Q comparison could not run: {type(e).__name__}: {e}"
        for c in classes:
            per_type[c] = {"n": aud[c]["n"], "audio": aud[c]["accuracy"],
                           "iq": (iq.get(c) or {}).get("accuracy"),
                           "iq_n": (iq.get(c) or {}).get("n", 0)}
    words = verdict(per_type) if per_type else "nothing held out to grade on"
    run.log(words)
    # -- export ------------------------------------------------------------
    net.to("cpu").eval()
    torch.save(net.state_dict(), model_dir / X.TORCH_FILE)

    class Wrapped(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, logmel):
            return self.inner((logmel - mu) / sd)
    sample = torch.from_numpy(tr["logmel"][:1].astype(np.float32))[:, None]
    X.export(Wrapped(net), (sample,), model_dir / X.ONNX_FILE, ("logmel",), ("logits",))
    a = m.get("audio") or {}
    card = _cards.new_card(
        out_name, KIND, profile,
        input={"logmel": {"shape": [1, 1, int(n_mels), int(frames)]},
               "audio": a, "normalize": "inside the graph (mean/std of training)",
               "modes": a.get("modes") or {}},
        classes=[{"name": c, "source": "trained", "examples": int(n)}
                 for c, n in zip(classes, counts)],
        datasets=[K.dataset_entry(dataset_dir, m, ("train", "val", "test"))],
        calibration={"temperature": T, "unknown_threshold": thr,
                     "unknown_rule": f"keeps {KEEP_CORRECT:.0%} of correct "
                                     "validation answers"},
        metrics={"test_accuracy": overall, "test_unknown_rate": unknown_rate,
                 "per_type": per_type, "iq_comparison": iq_words,
                 "best_val_accuracy": best if best >= 0 else None,
                 "verdict": words},
        license="all rights reserved (see LICENSE)", trained_on=dev_words,
        notes=["identifies a signal by how it sounds; one of the last voters — "
               "NOT wired into live AI Detect", words])
    X.save_model(model_dir, card, rf=rf)
    run.finish({"model_dir": str(model_dir), "test_accuracy": overall,
                "verdict": words})
    return model_dir
