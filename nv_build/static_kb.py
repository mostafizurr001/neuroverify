"""
static_kb.py -- NeuroVerify v5.0

Curated knowledge-base check. Matches a claim against:
  * known-false patterns (keyword sets that indicate a specific error)
  * curated true facts (keyword-indexed, scored by token overlap)

This is a real, deterministic, explainable lookup. Unlike v4, the scores
here are simple and honest: a false-pattern hit is a high hallucination
score; a strong curated-fact overlap is a low one; otherwise "uncertain"
and we defer to retrieval + NLI. No md5 jitter is used to manufacture
score spread.

All data loaded via config from data/*.json.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np

from config import NeuroVerifyConfig


class StaticKB:
    def __init__(self, cfg: NeuroVerifyConfig) -> None:
        self.cfg = cfg
        markers = cfg.markers or {}
        kb_raw = cfg.knowledge_base or []

        self._false: List[Tuple[List[str], str]] = []
        for entry in markers.get("false_patterns", []):
            if isinstance(entry, dict):
                kw = [str(k).lower() for k in entry.get("keywords", [])]
                txt = str(entry.get("text", ""))
                if kw and txt:
                    self._false.append((kw, txt))

        self._idx: Dict[str, List[str]] = {}
        for entry in kb_raw:
            if not isinstance(entry, dict):
                continue
            txt = str(entry.get("text", ""))
            for kw in entry.get("keywords", []):
                self._idx.setdefault(str(kw).lower(), []).append(txt)

    def check(self, text: str) -> Tuple[str, float, str]:
        """
        Returns (label, score, explanation).
        label in {'hallucinated', 'factual', 'uncertain'};
        score: 0.0 factual -> 1.0 hallucinated.
        """
        tl = text.lower()
        words = set(re.findall(r"\b\w{3,}\b", tl))

        # 1. Known-false pattern (all keywords present).
        for kws, fact_text in self._false:
            if all(k in tl for k in kws):
                return ("hallucinated", 0.80,
                        f"Matches known-false pattern: '{fact_text[:80]}'")

        # 2. Curated-fact overlap.
        matched: List[str] = []
        for w in words:
            matched.extend(self._idx.get(w, []))

        if matched:
            best = 0.0
            best_fact = ""
            for fact in matched[:8]:
                fw = set(re.findall(r"\b\w{3,}\b", fact.lower()))
                ov = len(words & fw) / max(len(words), 1)
                if ov > best:
                    best, best_fact = ov, fact
            if best > 0.50:
                score = float(np.clip(0.22 - best * 0.15, 0.06, 0.22))
                return ("factual", round(score, 3),
                        f"Supported by curated fact (overlap={best:.2f})")

        return ("uncertain", 0.42, "No KB match -- deferring to retrieval + NLI")
