"""
meta_fusion.py -- NeuroVerify v5.0

Combines the detection signals into a single verdict. Signals are now the
REAL ones:

  nli          -- grounded claim-vs-evidence contradiction/entailment
  kb           -- curated knowledge-base match
  graph        -- NetworkX entity-relation verification
  consistency  -- self-consistency sampling (LLM only)
  token_uncert -- token logprob uncertainty (LLM w/ logprobs only)

Signals that are "unavailable" for a given query (e.g. no logprobs on
Anthropic, no evidence retrieved) are DROPPED from the fusion and their
weight is redistributed across the available signals -- rather than being
folded in at a fake neutral 0.5. This is the key correctness fix over v4,
which always mixed in the fabricated ERP/entropy signals.

Methods (config.yaml -> fusion.method):
  weighted_average | logistic | max | voting | min_credible

All weights and thresholds come from config.yaml.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from config import NeuroVerifyConfig


@dataclass
class Signal:
    name:        str
    score:       float          # 0 factual -> 1 hallucinated
    label:       str            # 'hallucinated' | 'factual' | 'uncertain'
    confidence:  float = 0.5
    available:   bool = True
    explanation: str = ""


@dataclass
class FusionResult:
    final_score:      float
    final_label:      str
    is_hallucinated:  bool
    method:           str
    signal_scores:    Dict[str, float]
    signal_available: Dict[str, bool]
    dominant_signal:  str
    explanation:      str
    hard_override:    bool = False


VALID_METHODS = {"weighted_average", "logistic", "max", "voting", "min_credible"}


class MetaFusionEngine:
    def __init__(self, cfg: NeuroVerifyConfig) -> None:
        self.cfg = cfg
        self.fcfg = cfg.fusion

        self.method = str(self.fcfg.method)
        if self.method not in VALID_METHODS:
            raise ValueError(f"fusion.method must be one of {VALID_METHODS}")

        raw = self.fcfg.weights.as_dict()
        self._base_weights: Dict[str, float] = {k: float(v) for k, v in raw.items()}

        self.hard_override = float(self.fcfg.hard_override)
        self.logistic_temp = float(self.fcfg.logistic_temp)
        self.conf_threshold = float(self.fcfg.conf_threshold)

    # -- main API -------------------------------------------------------------

    def fuse(self, signals: Dict[str, Signal],
             sensitivity: str = "balanced") -> FusionResult:
        threshold = self._threshold(sensitivity)

        available = {n: s for n, s in signals.items() if s.available}
        if not available:
            # Nothing to go on -> honest "uncertain" at the threshold midpoint.
            return FusionResult(
                final_score=round(threshold, 3), final_label="uncertain",
                is_hallucinated=False, method=f"no_signals({self.method})",
                signal_scores={n: round(s.score, 3) for n, s in signals.items()},
                signal_available={n: s.available for n, s in signals.items()},
                dominant_signal="none",
                explanation="No detection signal was available for this query.",
            )

        # Hard override: a single decisive, high-confidence signal.
        for name, sig in available.items():
            if sig.score >= self.hard_override and sig.confidence >= 0.6:
                return FusionResult(
                    final_score=round(sig.score, 3),
                    final_label="hallucinated", is_hallucinated=True,
                    method=f"hard_override({self.method})",
                    signal_scores={n: round(s.score, 3) for n, s in signals.items()},
                    signal_available={n: s.available for n, s in signals.items()},
                    dominant_signal=name,
                    explanation=(f"Signal '{name}' >= hard_override "
                                 f"({sig.score:.2f} >= {self.hard_override}): "
                                 f"{sig.explanation}"),
                    hard_override=True,
                )

        # Redistribute weights over available signals only.
        weights = self._renorm_weights(available)
        score = self._dispatch(available, weights, threshold)

        label = ("hallucinated" if score > threshold else
                 "factual" if score < threshold * 0.65 else "uncertain")

        dominant = max(
            available.items(),
            key=lambda kv: kv[1].score * weights.get(kv[0], 0.0),
            default=("none", Signal("none", 0.5, "uncertain")),
        )[0]

        return FusionResult(
            final_score=round(score, 3), final_label=label,
            is_hallucinated=label == "hallucinated", method=self.method,
            signal_scores={n: round(s.score, 3) for n, s in signals.items()},
            signal_available={n: s.available for n, s in signals.items()},
            dominant_signal=dominant,
            explanation=self._explain(available, score, label, threshold, weights),
        )

    # -- internals ------------------------------------------------------------

    def _threshold(self, sensitivity: str) -> float:
        try:
            t = self.cfg["sensitivity"].get(sensitivity, {}).get("threshold")
            if isinstance(t, (int, float)):
                return float(t)
        except Exception:
            pass
        return self.cfg.sensitivity_threshold("balanced")

    def _renorm_weights(self, available: Dict[str, Signal]) -> Dict[str, float]:
        sub = {n: self._base_weights.get(n, 0.05) for n in available}
        tot = sum(sub.values())
        if tot <= 0:
            n = len(sub)
            return {k: 1.0 / n for k in sub}
        return {k: v / tot for k, v in sub.items()}

    def _dispatch(self, signals: Dict[str, Signal],
                  weights: Dict[str, float], threshold: float) -> float:
        scores = {n: s.score for n, s in signals.items()}

        if self.method == "weighted_average":
            return self._wavg(scores, weights)

        if self.method == "logistic":
            raw = self._wavg(scores, weights)
            return float(1 / (1 + math.exp(-self.logistic_temp * (raw - threshold))))

        if self.method == "max":
            return float(max(scores.values())) if scores else 0.5

        if self.method == "voting":
            votes = sum(1 for s in signals.values() if s.score > threshold)
            return float(np.clip(votes / max(len(signals), 1), 0.0, 1.0))

        if self.method == "min_credible":
            credible = [s.score for s in signals.values()
                        if s.confidence >= self.conf_threshold]
            return float(min(credible)) if credible else self._wavg(scores, weights)

        return self._wavg(scores, weights)

    @staticmethod
    def _wavg(scores: Dict[str, float], weights: Dict[str, float]) -> float:
        num = sum(scores.get(k, 0.5) * w for k, w in weights.items())
        den = sum(weights.values())
        return float(np.clip(num / max(den, 1e-9), 0.0, 1.0))

    def _explain(self, signals: Dict[str, Signal], score: float,
                 label: str, threshold: float, weights: Dict[str, float]) -> str:
        top = sorted(signals.items(), key=lambda x: x[1].score * weights.get(x[0], 0),
                     reverse=True)[:3]
        parts = [f"{n}={s.score:.2f}(w={weights.get(n, 0):.2f})" for n, s in top]
        return (f"method={self.method}, score={score:.3f}, "
                f"threshold={threshold:.2f}, verdict={label}. "
                f"Top: {', '.join(parts)}")

    # -- factory helpers ------------------------------------------------------

    @staticmethod
    def nli_signal(nli_res, weight_name: str = "nli") -> Signal:
        available = nli_res.stance != "neutral" or nli_res.confidence > 0.3
        return Signal(weight_name, nli_res.score, nli_res.stance,
                      round(nli_res.confidence, 3), available=available,
                      explanation=nli_res.rationale)

    @staticmethod
    def kb_signal(label: str, score: float, expl: str) -> Signal:
        available = label != "uncertain"
        conf = 0.85 if available else 0.30
        return Signal("kb", score, label, conf, available=available, explanation=expl)

    @staticmethod
    def graph_signal(graph_result: Dict[str, Any]) -> Signal:
        label = graph_result.get("label", "uncertain")
        score = float(graph_result.get("score", 0.42))
        conf = 0.80 if graph_result.get("confident") else 0.40
        available = graph_result.get("method", "") not in ("no_evidence",)
        return Signal("graph", score, label, conf, available=available,
                      explanation=graph_result.get("explanation", ""))

    @staticmethod
    def consistency_signal(cons_res) -> Signal:
        available = cons_res.source == "sampled"
        label = ("hallucinated" if cons_res.score > 0.55 else
                 "factual" if cons_res.score < 0.35 else "uncertain")
        conf = 0.6 if available else 0.0
        return Signal("consistency", cons_res.score, label, conf,
                      available=available,
                      explanation=(f"mean_sim={cons_res.mean_sim}"
                                   if available else "no samples"))

    @staticmethod
    def token_uncertainty_signal(uq_res) -> Signal:
        available = uq_res.source == "logprobs"
        label = ("hallucinated" if uq_res.score > 0.55 else
                 "factual" if uq_res.score < 0.35 else "uncertain")
        conf = 0.55 if available else 0.0
        return Signal("token_uncert", uq_res.score, label, conf,
                      available=available,
                      explanation=(f"mean_surprisal={uq_res.mean_surprisal}"
                                   if available else "logprobs unavailable"))
