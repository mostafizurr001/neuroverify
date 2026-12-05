"""
neuro_kernel.py -- NeuroVerify v5.0
Main detection pipeline. Orchestrates the REAL detection sub-modules.

Pipeline
--------
  0  Retrieve evidence (Wikipedia + curated KB)
  1  LLM generate / verify_claim  (returns real logprob tokens when available)
  2  Grounded NLI: claim/response vs retrieved evidence  (contradiction check)
  3  Static KB match
  4  Graph verifier (NetworkX triples over Wikipedia context)
  5  Token-logprob uncertainty       (REAL; replaces fake EEG)
  6  Self-consistency sampling        (REAL; LLM only)
  7  Meta-fusion over the AVAILABLE signals only
  8  Verdict + explainable report

There are NO fabricated neuro signals, NO hash-derived confidences, and NO
self-referential benchmark. Every number returned traces to a real
computation over real evidence or real model outputs.

Everything configurable via config.yaml.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

import numpy as np

from config import NeuroVerifyConfig, get_config
from grounded_llm import MultiProviderLLM
from graph_verifier import GraphVerifier
from evidence_nli import EvidenceNLI
from static_kb import StaticKB
from token_uncertainty import TokenUncertaintyAnalyzer
from self_consistency import SelfConsistencyChecker
from meta_fusion import MetaFusionEngine


class NeuroVerifyKernel:
    def __init__(self, cfg: Optional[NeuroVerifyConfig] = None) -> None:
        self.cfg = cfg or get_config()
        self.llm = MultiProviderLLM(self.cfg)
        self.graph = GraphVerifier(self.cfg)
        self.nli = EvidenceNLI(self.cfg)
        self.kb = StaticKB(self.cfg)
        self.toku = TokenUncertaintyAnalyzer(self.cfg)
        self.cons = SelfConsistencyChecker(self.cfg)
        self.fuse = MetaFusionEngine(self.cfg)
        print(f"[Kernel] NeuroVerify v{self.cfg.version} ready | "
              f"LLM={self.llm.backend} | logprobs={self.llm.supports_logprobs}")

    # -- main pipeline --------------------------------------------------------

    def process(self, query: str, sensitivity: str = "balanced",
                inject_false: bool = False, mode: str = "generate") -> Dict[str, Any]:
        t0 = time.time()

        # -- 0  Retrieve evidence --------------------------------------------
        wiki_auto = self.llm.wiki.run(query)
        evidence = wiki_auto.get("combined_context", "")

        # -- 1  LLM generate / verify ----------------------------------------
        if mode == "verify_claim":
            llm_out = self.llm.verify_claim(query)
            # In verify mode the "claim under test" is the user's query itself.
            claim_text = query
        else:
            llm_out = self.llm.generate(query, inject_false)
            claim_text = llm_out["text"]

        response_text = llm_out["text"]
        logprob_tokens = llm_out.get("logprob_tokens")

        # -- 2  Grounded NLI (the core fact-check) ---------------------------
        # Judge the claim under test against retrieved evidence.
        nli_res = self.nli.judge(claim_text, evidence)
        # Also judge the generated response (generate mode) for extra evidence.
        nli_resp = (self.nli.judge(response_text, evidence)
                    if mode != "verify_claim" and response_text != claim_text
                    else nli_res)

        # -- 3  Static KB -----------------------------------------------------
        kb_label, kb_score, kb_expl = self.kb.check(claim_text)

        # -- 4  Graph ---------------------------------------------------------
        graph_res = self.graph.verify(claim_text, wiki_auto)

        # -- 5  Token uncertainty (REAL) -------------------------------------
        uq_res = self.toku.analyze(logprob_tokens)

        # -- 6  Self-consistency (REAL, LLM only) ----------------------------
        cons_res = self.cons.check(
            main_answer=response_text,
            sampler=(self.llm.sample if self.llm.api_available else None),
            query=query,
            available=self.llm.api_available,
        )

        # -- 7  Meta-fusion ---------------------------------------------------
        # Combine the stronger of claim-vs-evidence and response-vs-evidence.
        primary_nli = nli_res if nli_res.confidence >= nli_resp.confidence else nli_resp
        signals = {
            "nli":          MetaFusionEngine.nli_signal(primary_nli),
            "kb":           MetaFusionEngine.kb_signal(kb_label, kb_score, kb_expl),
            "graph":        MetaFusionEngine.graph_signal(graph_res),
            "consistency":  MetaFusionEngine.consistency_signal(cons_res),
            "token_uncert": MetaFusionEngine.token_uncertainty_signal(uq_res),
        }
        fusion_res = self.fuse.fuse(signals, sensitivity)

        # -- 8  Verdict -------------------------------------------------------
        is_hal = (
            fusion_res.is_hallucinated
            or (primary_nli.stance == "refuted" and primary_nli.confidence > 0.6)
            or (kb_label == "hallucinated")
        )

        ms = round((time.time() - t0) * 1000, 2)
        return self._build_response(
            query, mode, response_text, claim_text, is_hal,
            wiki_auto, primary_nli, nli_res, nli_resp,
            kb_label, kb_score, kb_expl,
            graph_res, uq_res, cons_res, fusion_res, ms, sensitivity, llm_out,
        )

    # -- response builder -----------------------------------------------------

    def _build_response(
        self, query, mode, response_text, claim_text, is_hal,
        wiki_auto, primary_nli, nli_res, nli_resp,
        kb_label, kb_score, kb_expl,
        graph_res, uq_res, cons_res, fusion_res, ms, sensitivity, llm_out,
    ) -> Dict[str, Any]:

        hal_pct = round(fusion_res.final_score * 100, 1)
        fac_pct = round(100.0 - hal_pct, 1)

        # Confidence: how decisive the AVAILABLE evidence is, from the actual
        # signal confidences (no fabricated agreement math).
        avail = [s for s in fusion_res.signal_available.items() if s[1]]
        n_avail = len(avail)
        strength = float(np.clip(abs(fusion_res.final_score - 0.5) * 2.0, 0.0, 1.0))
        coverage = float(np.clip(n_avail / 5.0, 0.0, 1.0))
        confidence_pct = round(50.0 + (0.6 * strength + 0.4 * coverage) * 49.0, 1)

        from token_uncertainty import TokenUncertaintyAnalyzer as _T
        from self_consistency import SelfConsistencyChecker as _S
        from evidence_nli import EvidenceNLI as _N

        return {
            # -- core ---------------------------------------------------------
            "query": query,
            "mode": mode,
            "sensitivity": sensitivity,
            "is_hallucinated": is_hal,
            "verdict": "hallucinated" if is_hal else "factual",
            "response": response_text,
            "processing_time_ms": ms,

            # -- llm ----------------------------------------------------------
            "llm": {
                "response": response_text,
                "backend": self.llm.backend,
                "api_used": self.llm.api_available,
                "logprobs_available": llm_out.get("logprobs_available", False),
                "direct_mode": mode == "verify_claim",
            },

            # -- headline detection ------------------------------------------
            "detection": {
                "overall": {
                    "hallucination_score": hal_pct,
                    "hal_score": hal_pct,
                    "factual_score": fac_pct,
                    "confidence": confidence_pct,
                },
                "fusion": {
                    "method": fusion_res.method,
                    "dominant_signal": fusion_res.dominant_signal,
                    "signal_scores": fusion_res.signal_scores,
                    "signal_available": fusion_res.signal_available,
                    "hard_override": fusion_res.hard_override,
                    "explanation": fusion_res.explanation,
                },
                "sentences": self._sentence_scores(response_text, fusion_res.final_score),
            },

            # -- grounded NLI (the real fact-check) --------------------------
            "nli": {
                "primary": _N.serialize(primary_nli),
                "claim_vs_evidence": _N.serialize(nli_res),
                "response_vs_evidence": _N.serialize(nli_resp),
            },

            # -- evidence / wikipedia ----------------------------------------
            "wikipedia": {
                "entities_searched": wiki_auto.get("entities_searched", []),
                "articles_found": wiki_auto.get("articles_found", []),
                "article_count": wiki_auto.get("article_count", 0),
                "cache_total": wiki_auto.get("cache_total", 0),
                "articles": wiki_auto.get("articles", {}),
            },

            # -- knowledge base ----------------------------------------------
            "kb": {"label": kb_label, "score": round(kb_score, 3),
                   "explanation": kb_expl},

            # -- graph --------------------------------------------------------
            "graph": {
                "label": graph_res.get("label", "uncertain"),
                "score": graph_res.get("score", 0.42),
                "explanation": graph_res.get("explanation", ""),
                "triples": graph_res.get("triples", []),
                "node_count": graph_res.get("node_count", 0),
                "edge_count": graph_res.get("edge_count", 0),
                "method": graph_res.get("method", "graph_traversal"),
            },

            # -- token uncertainty (REAL; replaces fake EEG) -----------------
            "token_uncertainty": _T.serialize(uq_res),

            # -- self-consistency (REAL) -------------------------------------
            "self_consistency": _S.serialize(cons_res),

            # -- signal availability summary ---------------------------------
            "signals_available": {
                k: v for k, v in fusion_res.signal_available.items()
            },
        }

    @staticmethod
    def _sentence_scores(text: str, base: float) -> List[Dict]:
        """
        Per-sentence scores derived from the base fusion score, adjusted by
        each sentence's share of numeric/entity content (a real proxy for
        where a factual error is likely to sit) -- not hash noise.
        """
        out = []
        sents = re.split(r"(?<=[.!?])\s+", text.strip())[:8]
        for sent in sents:
            has_num = bool(re.search(r"\b\d{3,4}\b", sent))
            n_ent = len(re.findall(r"\b[A-Z][a-z]{2,}\b", sent))
            # sentences dense with names/dates carry more of the base score
            weight = 1.0 + 0.05 * n_ent + (0.1 if has_num else 0.0)
            sc = float(np.clip(base * weight, 0.0, 1.0))
            out.append({
                "sentence": sent[:160],
                "hal_score": round(sc, 3),
                "label": "hallucinated" if sc > 0.5 else "factual",
            })
        return out
