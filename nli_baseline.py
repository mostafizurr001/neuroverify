"""
nli_baseline.py -- NeuroVerify v5.0

A REAL cross-encoder NLI hallucination detector.

Why this file exists
--------------------
The measured failure of this project is specific and diagnosable. On held-out
minimal pairs (claims differing from a true statement by one substituted
entity), surface features carry no signal:

    feature        hallucinated   factual   gap
    token overlap      0.94        0.92    +0.01
    entity overlap     0.88        0.88    +0.00

The rule-based `evidence_nli.py` scores AUROC 53.1 there -- indistinguishable
from chance -- and a 30-line BM25 term-coverage baseline beats it at 87.8.
The `_ANTONYM_PAIRS` list is the clearest symptom: it fires only on
hand-enumerated pairs (first/second, largest/smallest) and cannot scale to the
open world (Danube/Volga, Venus/Mercury, nitrogen/oxygen).

Detecting "Venus is the closest planet to the Sun" as false requires knowing
which entity belongs in that slot. That is entailment with world knowledge, not
lexical comparison. A cross-encoder NLI model trained on MNLI/FEVER-scale data
has exactly that capability.

This is NOT a novel method. It is the standard strong approach that
`evidence_nli.py` was always a lightweight stand-in for, and it is the honest
way to fix the measured problem -- as opposed to adding architecture on top of
a component that does not work.

Design
------
  * P(contradiction | evidence -> claim) is the hallucination score.
  * Long evidence is split into sentences and scored per-sentence; the final
    score uses max-contradiction (a single refuting sentence is decisive) with
    entailment as a counterweight, which is how the FEVER literature aggregates.
  * The contradiction/entailment indices are read from the model's own
    `config.id2label`, so this works with DeBERTa-MNLI, RoBERTa-MNLI,
    BART-MNLI, or any 3-way NLI checkpoint without hardcoding label order.
  * If `transformers`/`torch`/weights are unavailable it reports UNAVAILABLE.
    It never emits a fabricated number.

Usage
-----
    from nli_baseline import CrossEncoderNLI
    det = CrossEncoderNLI()                      # loads lazily
    if det.available:
        res = det.judge(claim, evidence)
        print(res.score, res.stance, res.rationale)

Evaluate it head-to-head against everything else:

    python nli_baseline.py --eval datasets/holdout_claims.json
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_MODEL = "microsoft/deberta-base-mnli"


@dataclass
class NLIVerdict:
    stance: str                       # supported | refuted | neutral | unavailable
    score: float                      # 0 = supported -> 1 = refuted/hallucinated
    confidence: float
    rationale: str
    p_entail: Optional[float] = None
    p_contra: Optional[float] = None
    p_neutral: Optional[float] = None
    best_sentence: str = ""
    per_sentence: List[Dict[str, Any]] = field(default_factory=list)
    source: str = "cross_encoder_nli"


class CrossEncoderNLI:
    """
    Cross-encoder NLI detector. Loads the model lazily on first use so that
    importing this module is cheap and safe when transformers is absent.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL,
                 max_length: int = 256, device: Optional[str] = None,
                 max_sentences: int = 12) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.max_sentences = max_sentences
        self._device = device
        self._model = None
        self._tok = None
        self._idx: Dict[str, int] = {}
        self._status = "not_loaded"

    # -- lifecycle -------------------------------------------------------------

    @property
    def available(self) -> bool:
        if self._model is None and self._status == "not_loaded":
            self._load()
        return self._model is not None

    @property
    def status(self) -> str:
        return self._status

    def _load(self) -> None:
        try:
            import torch
            from transformers import (AutoTokenizer,
                                      AutoModelForSequenceClassification)
        except ImportError:
            self._status = "transformers/torch not installed"
            return
        try:
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name)
            self._model.eval()
            if self._device is None:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device)
        except Exception as exc:
            self._model = None
            self._status = f"weights unavailable ({type(exc).__name__}: {exc})"
            return

        # Read label order from the checkpoint rather than hardcoding it.
        id2label = {int(k): str(v).lower()
                    for k, v in self._model.config.id2label.items()}
        for i, lab in id2label.items():
            if "contra" in lab:
                self._idx["contradiction"] = i
            elif "entail" in lab:
                self._idx["entailment"] = i
            elif "neutral" in lab:
                self._idx["neutral"] = i
        if "contradiction" not in self._idx or "entailment" not in self._idx:
            self._model = None
            self._status = f"unrecognised label map: {id2label}"
            return
        self._status = f"ok ({self.model_name} on {self._device})"

    # -- inference -------------------------------------------------------------

    def _predict_batch(self, premises: List[str],
                       hypotheses: List[str]) -> np.ndarray:
        import torch
        with torch.no_grad():
            enc = self._tok(premises, hypotheses, return_tensors="pt",
                            truncation=True, padding=True,
                            max_length=self.max_length)
            enc = {k: v.to(self._device) for k, v in enc.items()}
            logits = self._model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
        return probs.cpu().numpy()

    def judge(self, claim: str, evidence: str) -> NLIVerdict:
        """
        Score a claim against evidence. Returns an NLIVerdict whose `score` is
        directly comparable to `evidence_nli.EvidenceNLI.judge(...).score`.
        """
        if not self.available:
            return NLIVerdict(stance="unavailable", score=0.5, confidence=0.0,
                              rationale=f"NLI model unavailable: {self._status}",
                              source="unavailable")
        if not evidence or len(evidence.strip()) < 20:
            return NLIVerdict(stance="neutral", score=0.5, confidence=0.15,
                              rationale="No usable evidence retrieved.")

        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", evidence)
                 if len(s.strip()) > 15][: self.max_sentences]
        if not sents:
            sents = [evidence.strip()[:1000]]

        probs = self._predict_batch(sents, [claim] * len(sents))
        probs = np.asarray(probs)
        # Defensive: if the backend returns a different number of rows than we
        # sent (batching/truncation edge cases), align to the shorter length so
        # argmax indices always address a real sentence.
        if probs.shape[0] != len(sents):
            k = min(probs.shape[0], len(sents))
            probs, sents = probs[:k], sents[:k]
            if k == 0:
                return NLIVerdict(stance="neutral", score=0.5, confidence=0.1,
                                  rationale="NLI backend returned no scores.")
        ci, ei = self._idx["contradiction"], self._idx["entailment"]
        ni = self._idx.get("neutral")

        contra = probs[:, ci]
        entail = probs[:, ei]

        per_sentence = [
            {"sentence": s[:160],
             "p_contradiction": round(float(c), 4),
             "p_entailment": round(float(e), 4)}
            for s, c, e in zip(sents, contra, entail)
        ]

        # Aggregation: a single strongly-refuting sentence is decisive. Note
        # that supporting and refuting sentences often BOTH appear in the same
        # passage (a correction sentence restates the wrong entity in order to
        # correct it), so max_c and max_e can both be high. In fact-checking the
        # contradiction must dominate in that case -- a claim explicitly refuted
        # somewhere in the evidence is false regardless of topical overlap
        # elsewhere. We therefore break ties toward `refuted` rather than
        # letting a high max_e mask it.
        max_c = float(np.max(contra))
        max_e = float(np.max(entail))
        arg_c = int(np.argmax(contra))
        arg_e = int(np.argmax(entail))

        score = float(np.clip(max_c / (max_c + max_e + 1e-9), 0.0, 1.0))

        STRONG = 0.5
        if max_c >= STRONG and max_c >= max_e - 1e-9:
            # Decisive refutation (wins ties against equally-strong entailment).
            stance = "refuted"
            best = sents[arg_c]
            rationale = (f"Evidence contradicts the claim "
                         f"(p_contradiction={max_c:.2f}): \"{best[:110]}\"")
            if max_e >= STRONG:
                rationale += (f" [note: another sentence entails at "
                              f"{max_e:.2f}; contradiction takes precedence]")
                score = max(score, 0.5 + 0.5 * (max_c - max_e))
        elif max_e > STRONG and max_e > max_c:
            stance = "supported"
            best = sents[arg_e]
            rationale = (f"Claim entailed by evidence "
                         f"(p_entailment={max_e:.2f}): \"{best[:110]}\"")
        else:
            stance = "neutral"
            best = sents[arg_c if max_c > max_e else arg_e]
            rationale = (f"No decisive entailment or contradiction "
                         f"(max p_contradiction={max_c:.2f}, "
                         f"max p_entailment={max_e:.2f}).")

        confidence = float(np.clip(abs(max_c - max_e), 0.0, 1.0))
        p_neu = float(np.mean(probs[:, ni])) if ni is not None else None

        return NLIVerdict(
            stance=stance, score=round(score, 4),
            confidence=round(confidence, 4), rationale=rationale,
            p_entail=round(max_e, 4), p_contra=round(max_c, 4),
            p_neutral=(round(p_neu, 4) if p_neu is not None else None),
            best_sentence=best[:200], per_sentence=per_sentence,
        )

    def judge_batch(self, items: List[Dict]) -> Tuple[List[float], List[int], str]:
        """Convenience: score a whole dataset. Matches the baselines.py API."""
        if not self.available:
            return [], [], self._status
        scores, preds = [], []
        for it in items:
            v = self.judge(it["claim"], it["evidence"])
            scores.append(v.score)
            preds.append(1 if v.stance == "refuted" else 0)
        return scores, preds, self._status


# =============================================================================
# CLI: evaluate head-to-head
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Cross-encoder NLI detector (real entailment, not rules)")
    ap.add_argument("--eval", default=None, help="dataset json to evaluate on")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--claim", default=None)
    ap.add_argument("--evidence", default=None)
    args = ap.parse_args()

    det = CrossEncoderNLI(model_name=args.model)

    if args.claim and args.evidence:
        v = det.judge(args.claim, args.evidence)
        print(json.dumps({
            "stance": v.stance, "score": v.score, "confidence": v.confidence,
            "rationale": v.rationale, "source": v.source,
        }, indent=2))
        return

    if not args.eval:
        print(f"Model: {args.model}")
        print(f"Status: {'available' if det.available else det.status}")
        print("\nUsage:")
        print("  python nli_baseline.py --eval datasets/holdout_claims.json")
        print("  python nli_baseline.py --claim '...' --evidence '...'")
        return

    if not det.available:
        print(f"UNAVAILABLE: {det.status}")
        print("\nInstall with:  pip install transformers torch")
        print("Weights download from huggingface.co on first run.")
        return

    here = Path(__file__).parent
    data = json.loads(Path(args.eval).read_text("utf-8"))
    items = data["items"] if isinstance(data, dict) else data
    y = [int(i["label"]) for i in items]

    scores, preds, status = det.judge_batch(items)

    import sys
    sys.path.insert(0, str(here))
    import importlib.util
    spec = importlib.util.spec_from_file_location("bm", here / "benchmark.py")
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)

    row = bm.evaluate(f"CrossEncoderNLI", y, scores, preds, [1.0])
    print(f"\nCrossEncoderNLI ({status}) on {Path(args.eval).name}, n={len(items)}")
    for k in ("accuracy", "auroc", "auprc", "f1", "precision", "recall", "mcc"):
        print(f"  {k:<10} {row[k]}")
    print("\nCompare against `python evaluate.py --dataset "
          f"{args.eval}` for the full table.")


if __name__ == "__main__":
    main()
