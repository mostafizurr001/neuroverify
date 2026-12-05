"""
token_uncertainty.py -- NeuroVerify v5.0

REAL token-level uncertainty signals derived from an LLM's own token
log-probabilities. This module REPLACES the v4 "synthetic EEG / N400 / P600"
layer, which computed pseudo-signals from md5(word) hashes and measured
nothing about hallucination.

The methods here are grounded in the actual hallucination-detection
literature:

  * Predictive entropy / mean token log-probability
    (Malinin & Gales 2021; Kadavath et al. 2022 "P(True)").
  * Max / min token surprisal -- a single very-low-probability token is a
    strong local hallucination marker.
  * Length-normalised sequence log-probability.
  * "Windowed" minimum-probability (à la SelfCheckGPT's min-prob variant),
    which is more robust than the mean for spotting a single fabricated span.

When real per-token logprobs are available (OpenAI/Groq `logprobs=True`,
or any local model), we use them directly. When they are NOT available
(e.g. Anthropic API does not expose logprobs, or the grounded simulator is
active), every field below is filled with an explicit
`source="unavailable"` marker and a neutral 0.5 score -- we never fabricate
a confident number. This honesty is the whole point of the rewrite.

All thresholds come from config.yaml (token_uncertainty.*).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from config import NeuroVerifyConfig


# --- Data containers ----------------------------------------------------------

@dataclass
class TokenSignal:
    """Per-token uncertainty record built from a real logprob (or marked unavailable)."""
    token:        str
    position:     int
    logprob:      Optional[float]   # natural-log probability of the chosen token
    prob:         Optional[float]   # exp(logprob)
    surprisal:    Optional[float]   # -logprob, in nats
    entropy:      Optional[float]   # entropy of the top-k distribution at this step
    is_low_prob:  bool              # flagged as a locally surprising token
    source:       str               # "logprobs" | "unavailable"


@dataclass
class UncertaintyResult:
    mean_logprob:      Optional[float]
    mean_surprisal:    Optional[float]
    max_surprisal:     Optional[float]
    seq_logprob:       Optional[float]   # length-normalised
    mean_entropy:      Optional[float]
    min_prob:          Optional[float]   # single least-likely token
    windowed_min_prob: Optional[float]   # mean of window-minima
    n_low_prob:        int
    score:             float             # 0 = confident/factual -> 1 = uncertain/hallucinated
    source:            str               # "logprobs" | "unavailable"
    tokens:            List[TokenSignal] = field(default_factory=list)


class TokenUncertaintyAnalyzer:
    """
    Turns a list of real logprob records into calibrated uncertainty signals.

    Expected input format for `analyze(logprob_tokens=...)` -- a list of dicts,
    each: {"token": str, "logprob": float, "top_logprobs": {tok: logprob, ...}}
    `top_logprobs` is optional; when present we compute true step-entropy.
    """

    def __init__(self, cfg: NeuroVerifyConfig) -> None:
        self.cfg = cfg
        tc = cfg.get("token_uncertainty", {}) or {}
        # dot-access wrapper -> use .get with defaults so missing keys are safe
        self._surprisal_scale = float(_g(tc, "surprisal_scale", 6.0))   # nats mapped to [0,1]
        self._low_prob_thresh = float(_g(tc, "low_prob_threshold", 0.10))
        self._window          = int(_g(tc, "window", 5))
        self._w_surprisal     = float(_g(tc, "weight_surprisal", 0.40))
        self._w_minprob       = float(_g(tc, "weight_min_prob", 0.35))
        self._w_entropy       = float(_g(tc, "weight_entropy", 0.25))
        self._entropy_scale   = float(_g(tc, "entropy_scale", 3.0))     # nats mapped to [0,1]

    # -- public ---------------------------------------------------------------

    def analyze(
        self,
        logprob_tokens: Optional[List[Dict[str, Any]]] = None,
    ) -> UncertaintyResult:
        """
        Analyze real logprob tokens. If `logprob_tokens` is None or empty,
        returns an explicit "unavailable" result with a neutral 0.5 score --
        it does NOT invent numbers.
        """
        if not logprob_tokens:
            return self._unavailable()

        sigs: List[TokenSignal] = []
        for i, rec in enumerate(logprob_tokens):
            lp = rec.get("logprob")
            if lp is None:
                continue
            lp = float(lp)
            prob = math.exp(lp) if lp > -700 else 0.0
            surprisal = -lp
            ent = self._step_entropy(rec.get("top_logprobs"))
            sigs.append(TokenSignal(
                token=str(rec.get("token", "")),
                position=i,
                logprob=round(lp, 5),
                prob=round(prob, 6),
                surprisal=round(surprisal, 5),
                entropy=(round(ent, 5) if ent is not None else None),
                is_low_prob=prob < self._low_prob_thresh,
                source="logprobs",
            ))

        if not sigs:
            return self._unavailable()

        probs      = np.array([s.prob for s in sigs], dtype=float)
        logprobs   = np.array([s.logprob for s in sigs], dtype=float)
        surprisals = np.array([s.surprisal for s in sigs], dtype=float)
        ents       = [s.entropy for s in sigs if s.entropy is not None]

        mean_lp    = float(np.mean(logprobs))
        mean_surp  = float(np.mean(surprisals))
        max_surp   = float(np.max(surprisals))
        seq_lp     = float(np.mean(logprobs))           # length-normalised seq logprob
        mean_ent   = float(np.mean(ents)) if ents else None
        min_prob   = float(np.min(probs))
        win_min    = self._windowed_min_prob(probs)
        n_low      = int(np.sum(probs < self._low_prob_thresh))

        score = self._score(mean_surp, win_min, mean_ent)

        return UncertaintyResult(
            mean_logprob=round(mean_lp, 5),
            mean_surprisal=round(mean_surp, 5),
            max_surprisal=round(max_surp, 5),
            seq_logprob=round(seq_lp, 5),
            mean_entropy=(round(mean_ent, 5) if mean_ent is not None else None),
            min_prob=round(min_prob, 6),
            windowed_min_prob=round(win_min, 6),
            n_low_prob=n_low,
            score=round(score, 4),
            source="logprobs",
            tokens=sigs,
        )

    # -- scoring --------------------------------------------------------------

    def _score(
        self,
        mean_surprisal: float,
        windowed_min_prob: float,
        mean_entropy: Optional[float],
    ) -> float:
        """
        Combine surprisal, min-prob and (optional) entropy into a
        hallucination-uncertainty score in [0,1]. Higher = more likely
        hallucinated/uncertain.
        """
        # Surprisal signal: map mean nats through a saturating curve.
        surp_sig = float(np.clip(mean_surprisal / self._surprisal_scale, 0.0, 1.0))

        # Min-prob signal: a low windowed-min probability => high uncertainty.
        # windowed_min_prob in [0,1]; invert.
        minprob_sig = float(np.clip(1.0 - windowed_min_prob, 0.0, 1.0))

        if mean_entropy is not None:
            ent_sig = float(np.clip(mean_entropy / self._entropy_scale, 0.0, 1.0))
            total_w = self._w_surprisal + self._w_minprob + self._w_entropy
            raw = (self._w_surprisal * surp_sig
                   + self._w_minprob * minprob_sig
                   + self._w_entropy * ent_sig) / total_w
        else:
            # No entropy -> renormalise over the two available weights.
            total_w = self._w_surprisal + self._w_minprob
            raw = (self._w_surprisal * surp_sig
                   + self._w_minprob * minprob_sig) / total_w

        return float(np.clip(raw, 0.0, 1.0))

    # -- helpers --------------------------------------------------------------

    def _windowed_min_prob(self, probs: np.ndarray) -> float:
        """
        Mean of per-window minimum probabilities. Robust to a single
        fabricated span in an otherwise-confident generation.
        """
        n = len(probs)
        if n == 0:
            return 0.5
        w = max(1, min(self._window, n))
        mins = [float(np.min(probs[i:i + w])) for i in range(0, n, w)]
        return float(np.mean(mins)) if mins else float(np.min(probs))

    @staticmethod
    def _step_entropy(top_logprobs: Optional[Dict[str, float]]) -> Optional[float]:
        """
        True Shannon entropy (nats) of the top-k next-token distribution at a
        single decoding step. Returns None when the provider gives no top-k.
        The top-k is a truncation of the full vocab, so this is a lower bound
        on the true entropy -- documented, not hidden.
        """
        if not top_logprobs:
            return None
        lps = np.array(list(top_logprobs.values()), dtype=float)
        ps = np.exp(lps)
        s = ps.sum()
        if s <= 0:
            return None
        ps = ps / s
        return float(-np.sum(ps * np.log(ps + 1e-12)))

    def _unavailable(self) -> UncertaintyResult:
        return UncertaintyResult(
            mean_logprob=None, mean_surprisal=None, max_surprisal=None,
            seq_logprob=None, mean_entropy=None, min_prob=None,
            windowed_min_prob=None, n_low_prob=0,
            score=0.5, source="unavailable", tokens=[],
        )

    # -- serialisation --------------------------------------------------------

    @staticmethod
    def serialize(res: UncertaintyResult, max_tokens: int = 200) -> Dict[str, Any]:
        return {
            "source":             res.source,
            "available":          res.source != "unavailable",
            "mean_logprob":       res.mean_logprob,
            "mean_surprisal":     res.mean_surprisal,
            "max_surprisal":      res.max_surprisal,
            "seq_logprob":        res.seq_logprob,
            "mean_entropy":       res.mean_entropy,
            "min_prob":           res.min_prob,
            "windowed_min_prob":  res.windowed_min_prob,
            "n_low_prob":         res.n_low_prob,
            "score":              res.score,
            "tokens": [
                {
                    "token":       t.token,
                    "position":    t.position,
                    "logprob":     t.logprob,
                    "prob":        t.prob,
                    "surprisal":   t.surprisal,
                    "entropy":     t.entropy,
                    "is_low_prob": t.is_low_prob,
                }
                for t in res.tokens[:max_tokens]
            ],
        }


def _g(node: Any, key: str, default: Any) -> Any:
    """Safe getter that works on both _D config wrappers and plain dicts."""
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
