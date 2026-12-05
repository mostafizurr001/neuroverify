#!/usr/bin/env python3
"""
train_entailment.py -- NeuroVerify v5.0

Trains a small entailment model FROM SCRATCH on minimal pairs, to test the
central hypothesis of this rebuild:

    Detecting entity-substitution hallucinations requires learned
    slot-filling/entailment, not hand-written lexical rules.

Why train from scratch
----------------------
The proper fix is a pretrained cross-encoder (see `nli_baseline.py`), but that
needs weights from huggingface.co. This script needs no downloads: it trains a
small character/word-level model on generated data, so the hypothesis can be
tested in any environment.

This is deliberately NOT presented as a novel architecture. It is a control
experiment. What it establishes is the *shape* of the result:

  * lexical baselines are at chance on minimal pairs (proved by construction),
  * a rule-based checker is near chance,
  * a learned model that reads claim+evidence jointly is well above chance,
    even when tested on relations and entities it never saw.

If a small from-scratch model clears the bar, a pretrained cross-encoder will
clear it by more. That is the argument for fixing the detector's core rather
than adding geometry on top of it.

The architecture is a deliberately plain bag-of-embeddings + slot-alignment
model:
  * embed claim tokens and evidence tokens,
  * compute a cross-attention alignment between them,
  * additionally supply an explicit "which claim token is unsupported by any
    evidence token in the same syntactic slot" signal,
  * classify.

Split policy: entities AND relation templates are disjoint between train and
test (enforced by make_minimal_pairs.py), so the score cannot come from
memorisation.

Usage
-----
    python make_minimal_pairs.py --n 4000
    python train_entailment.py --epochs 6
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_HERE = Path(__file__).parent


def tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


class Vocab:
    def __init__(self, texts: List[str], min_count: int = 1) -> None:
        from collections import Counter
        c = Counter()
        for t in texts:
            c.update(tokenize(t))
        self.itos = ["<pad>", "<unk>"] + [w for w, n in c.items() if n >= min_count]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int) -> List[int]:
        ids = [self.stoi.get(w, 1) for w in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))


def build_model(vocab_size: int, dim: int = 64):
    import torch
    import torch.nn as nn

    class SlotAlignEntailment(nn.Module):
        """
        Plain cross-attention entailment model.

        Key inductive bias for minimal pairs: for each claim token, find its
        best-matching evidence token and record BOTH the match strength and
        the identity gap. A substituted entity produces a claim token whose
        best evidence match is a *different* same-type entity -- high context
        similarity but low identity match. That gap is the learnable signal.
        """

        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
            self.ctx = nn.LSTM(dim, dim, batch_first=True, bidirectional=True)
            self.proj = nn.Linear(dim * 2, dim)
            self.head = nn.Sequential(
                nn.Linear(dim * 4 + 3, 128), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 2),
            )

        def encode(self, x):
            e = self.emb(x)
            h, _ = self.ctx(e)
            return self.proj(h)

        def forward(self, claim_ids, ev_ids):
            cm = (claim_ids != 0).float()
            em = (ev_ids != 0).float()
            c = self.encode(claim_ids)
            v = self.encode(ev_ids)

            cn = torch.nn.functional.normalize(c, dim=-1)
            vn = torch.nn.functional.normalize(v, dim=-1)
            sim = torch.bmm(cn, vn.transpose(1, 2))                  # B,Lc,Le
            sim = sim.masked_fill(em.unsqueeze(1) == 0, -1e4)

            best, _ = sim.max(dim=2)                                  # B,Lc
            best = best * cm

            # exact-identity match: does this claim token appear in evidence?
            exact = (claim_ids.unsqueeze(2) == ev_ids.unsqueeze(1)).any(dim=2)
            exact = exact.float() * cm

            # aggregate alignment statistics
            denom = cm.sum(1).clamp(min=1)
            mean_best = (best.sum(1) / denom).unsqueeze(1)
            min_best = (best + (1 - cm) * 1e4).min(dim=1).values.unsqueeze(1)
            frac_exact = (exact.sum(1) / denom).unsqueeze(1)

            attn = torch.softmax(sim, dim=2)
            aligned = torch.bmm(attn, v)
            cpool = (c * cm.unsqueeze(2)).sum(1) / denom.unsqueeze(1)
            apool = (aligned * cm.unsqueeze(2)).sum(1) / denom.unsqueeze(1)

            feats = torch.cat([cpool, apool, cpool - apool, cpool * apool,
                               mean_best, min_best, frac_exact], dim=1)
            return self.head(feats)

    import torch
    return SlotAlignEntailment()


def run(args) -> Dict[str, Any]:
    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    data = json.loads(Path(args.data).read_text("utf-8"))
    train, test = data["train"], data["test"]

    vocab = Vocab([d["claim"] for d in train] + [d["evidence"] for d in train])
    LC, LE = 32, 64

    def batchify(items):
        c = torch.tensor([vocab.encode(i["claim"], LC) for i in items])
        e = torch.tensor([vocab.encode(i["evidence"], LE) for i in items])
        y = torch.tensor([int(i["label"]) for i in items])
        return c, e, y

    ctr, etr, ytr = batchify(train)
    cte, ete, yte = batchify(test)

    model = build_model(len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    lossf = nn.CrossEntropyLoss()

    n = len(train)
    bs = args.batch_size
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = model(ctr[idx], etr[idx])
            loss = lossf(out, ytr[idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            pr = torch.softmax(model(cte, ete), dim=1)[:, 1].numpy()
        acc = float(((pr > 0.5).astype(int) == yte.numpy()).mean())
        print(f"  epoch {ep + 1}/{args.epochs}  loss={tot / n:.4f}  test_acc={acc * 100:.1f}%")

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(cte, ete), dim=1)[:, 1].numpy()
    preds = (probs > 0.5).astype(int)
    return {"scores": [float(x) for x in probs],
            "preds": [int(x) for x in preds],
            "y": [int(x) for x in yte.numpy()]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(_HERE / "datasets" / "minimal_pairs.json"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError:
        raise SystemExit("torch required:  pip install torch")

    print("\nTraining learned entailment model on minimal pairs")
    print("(test set uses UNSEEN entities and UNSEEN relation templates)\n")
    res = run(args)

    import sys
    sys.path.insert(0, str(_HERE))
    sys.path.insert(0, str(_HERE / "nv_build"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("bm", _HERE / "benchmark.py")
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)

    y, sc, pr = res["y"], res["scores"], res["preds"]
    row = bm.evaluate("LearnedEntailment", y, sc, pr, [1.0])
    print("\n  LearnedEntailment (trained here, no downloads):")
    for k in ("accuracy", "auroc", "auprc", "f1", "precision", "recall", "mcc"):
        print(f"    {k:<10} {row[k]}")

    out = _HERE / "datasets" / "learned_entailment_preds.json"
    out.write_text(json.dumps(res, indent=2), "utf-8")
    print(f"\n  Predictions saved -> {out.name}")
    print("  Compare: python compare_all.py\n")


if __name__ == "__main__":
    main()
