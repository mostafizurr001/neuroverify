"""
self_consistency.py -- NeuroVerify v5.0

REAL self-consistency hallucination detection, following the core idea of
SelfCheckGPT (Manakul et al., 2023): if a model actually knows a fact, it
answers consistently across independent stochastic samples; if it is
hallucinating, the samples diverge.

Procedure
---------
  1. Take the model's main (low-temperature) answer.
  2. Draw N additional samples at higher temperature for the same query.
  3. Measure agreement between the main answer and each sample using a
     lexical + n-gram similarity (a dependency-free stand-in for the NLI /
     QA variants in the paper). Low mean similarity => high hallucination
     score.

This module requires a *callable* that produces samples. The kernel injects
`MultiProviderLLM.sample(query, temperature, n)`. When no real API is
configured, the caller passes `available=False` and we return an explicit
neutral, unavailable result -- we never fake consistency.

All parameters come from config.yaml (self_consistency.*).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from config import NeuroVerifyConfig


@dataclass
class ConsistencyResult:
    score:         float             # 0 = fully consistent -> 1 = incoherent
    mean_sim:      Optional[float]
    min_sim:       Optional[float]
    n_samples:     int
    similarities:  List[float]
    samples:       List[str]
    source:        str               # "sampled" | "unavailable"


class SelfConsistencyChecker:
    def __init__(self, cfg: NeuroVerifyConfig) -> None:
        self.cfg = cfg
        sc = cfg.get("self_consistency", {}) or {}
        self._n            = int(_g(sc, "n_samples", 4))
        self._temperature  = float(_g(sc, "temperature", 0.9))
        self._ngram        = int(_g(sc, "ngram", 2))
        self._min_len      = int(_g(sc, "min_answer_len", 12))

    def check(
        self,
        main_answer: str,
        sampler: Optional[Callable[[str, float, int], List[str]]] = None,
        query: str = "",
        available: bool = False,
    ) -> ConsistencyResult:
        """
        Parameters
        ----------
        main_answer : the primary (low-temperature) model answer
        sampler     : callable(query, temperature, n) -> list[str] of samples
        query       : the original query used to draw comparison samples
        available   : True only if a real generative backend is present
        """
        if not available or sampler is None or len(main_answer) < self._min_len:
            return ConsistencyResult(
                score=0.5, mean_sim=None, min_sim=None, n_samples=0,
                similarities=[], samples=[], source="unavailable",
            )

        try:
            samples = sampler(query or main_answer, self._temperature, self._n) or []
        except Exception:
            samples = []

        samples = [s for s in samples if s and len(s) >= self._min_len]
        if not samples:
            return ConsistencyResult(
                score=0.5, mean_sim=None, min_sim=None, n_samples=0,
                similarities=[], samples=[], source="unavailable",
            )

        sims = [self._similarity(main_answer, s) for s in samples]
        mean_sim = float(np.mean(sims))
        min_sim  = float(np.min(sims))

        # Consistency score: low similarity => high hallucination score.
        # Weight the minimum a little to catch one wildly divergent sample.
        agreement = 0.7 * mean_sim + 0.3 * min_sim
        score = float(np.clip(1.0 - agreement, 0.0, 1.0))

        return ConsistencyResult(
            score=round(score, 4),
            mean_sim=round(mean_sim, 4),
            min_sim=round(min_sim, 4),
            n_samples=len(samples),
            similarities=[round(x, 4) for x in sims],
            samples=[s[:280] for s in samples],
            source="sampled",
        )

    # -- similarity -----------------------------------------------------------

    def _similarity(self, a: str, b: str) -> float:
        """
        Blend of Jaccard token overlap and n-gram overlap. Dependency-free
        proxy for the sentence-level entailment scoring in SelfCheckGPT.
        Range [0,1].
        """
        ta, tb = self._tokens(a), self._tokens(b)
        if not ta or not tb:
            return 0.0
        jac = len(ta & tb) / len(ta | tb)

        na, nb = self._ngrams(a), self._ngrams(b)
        if na and nb:
            ng = len(na & nb) / len(na | nb)
        else:
            ng = jac
        return float(0.5 * jac + 0.5 * ng)

    @staticmethod
    def _tokens(text: str) -> set:
        return set(re.findall(r"\b\w{3,}\b", text.lower()))

    def _ngrams(self, text: str) -> set:
        toks = re.findall(r"\b\w+\b", text.lower())
        n = self._ngram
        return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)} if len(toks) >= n else set()

    @staticmethod
    def serialize(res: ConsistencyResult) -> Dict[str, Any]:
        return {
            "source":        res.source,
            "available":     res.source != "unavailable",
            "score":         res.score,
            "mean_similarity": res.mean_sim,
            "min_similarity":  res.min_sim,
            "n_samples":     res.n_samples,
            "similarities":  res.similarities,
            "samples":       res.samples,
        }


def _g(node: Any, key: str, default: Any) -> Any:
    try:
        if hasattr(node, "get"):
            v = node.get(key, default)
            return v if v is not None else default
    except Exception:
        pass
    try:
        return node[key]
    except Exception:
        return default
