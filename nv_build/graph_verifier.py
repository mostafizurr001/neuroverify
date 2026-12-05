"""
graph_verifier.py -- NeuroVerify v4.0
Builds a directed knowledge graph from Wikipedia context using NetworkX,
then verifies (subject, relation, object) triples extracted from the claim.

All verbs, domain vocabulary, and score thresholds come from config.yaml.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    import networkx as nx
    _NX = True
except ImportError:
    _NX = False
    print("[Graph] networkx not installed -- `pip install networkx`")

from config import NeuroVerifyConfig


# =============================================================================
# ClaimParser
# =============================================================================

class ClaimParser:
    """Extracts entities and (S, relation_group, O) triples from text."""

    def __init__(self, cfg: NeuroVerifyConfig) -> None:
        self.cfg     = cfg
        self.gcfg    = cfg.graph
        self.min_len = int(self.gcfg.min_entity_len)

        # Build verb -> group map (guard against non-list YAML values)
        self._verb_group: Dict[str, str] = {}
        for group, words in cfg.relation_verbs().items():
            if not isinstance(words, list):
                continue
            for w in words:
                if isinstance(w, str):
                    self._verb_group[w.lower()] = group

        # Negation words
        self._negation: Set[str] = {"not", "never", "no", "cannot",
                                      "didn't", "wasn't", "isn't", "aren't"}

    # -- entities -------------------------------------------------------------

    def extract_entities(self, text: str) -> List[str]:
        ents: List[str] = []
        seen: Set[str]  = set()
        max_e           = int(self.gcfg.max_entities)

        # Proper noun sequences
        for m in re.finditer(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\b", text):
            e = m.group(1).strip()
            k = e.lower()
            if len(e) >= self.min_len and k not in seen:
                seen.add(k)
                ents.append(e)
            if len(ents) >= max_e:
                break

        # Years / numbers
        for m in re.finditer(r"\b(1[0-9]{3}|20[0-2][0-9])\b", text):
            yr = m.group(1)
            if yr not in seen:
                seen.add(yr)
                ents.append(yr)
            if len(ents) >= max_e:
                break

        return ents[:max_e]

    # -- triples ---------------------------------------------------------------

    def extract_triples(self, text: str) -> List[Tuple[str, str, str]]:
        """Extract (subject, relation_group, object) triples sentence by sentence."""
        triples: List[Tuple[str, str, str]] = []
        for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
            words = sent.split()
            ents  = self.extract_entities(sent)
            if len(ents) < 2:
                continue
            for i, word in enumerate(words):
                verb = word.lower().rstrip(".,;:")
                if verb in self._verb_group:
                    group  = self._verb_group[verb]
                    before = " ".join(words[:i])
                    after  = " ".join(words[i + 1:])
                    subjs  = self.extract_entities(before)
                    objs   = self.extract_entities(after)
                    if subjs and objs:
                        triples.append((subjs[0], group, objs[0]))
                    break
            if len(triples) >= int(self.gcfg.max_triples):
                break
        return triples

    def is_negated(self, text: str) -> bool:
        tl = text.lower()
        return any(n in tl.split() for n in self._negation)


# =============================================================================
# GraphVerifier
# =============================================================================

class GraphVerifier:
    """
    Builds a DiGraph from Wikipedia text, then checks claim triples.

    Nodes   = entities (people, places, dates, concepts)
    Edges   = (S) -[relation_group]-> (O)  from Wikipedia sentences
    Verdict = factual / hallucinated / uncertain based on triple matching
    """

    def __init__(self, cfg: NeuroVerifyConfig) -> None:
        self.cfg    = cfg
        self.gcfg   = cfg.graph
        self.parser = ClaimParser(cfg)
        self.scores = self.gcfg.scores.as_dict()

    # -- public ----------------------------------------------------------------

    def verify(
        self, claim: str, wiki_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        ctx      = wiki_data.get("combined_context", "")
        art_keys = wiki_data.get("articles_found", [])

        if not ctx or not _NX:
            return self._no_evidence(claim, "No context or NetworkX unavailable")

        # Fast domain check
        domain_res = self._domain_check(claim, ctx)
        if domain_res["confident"]:
            return domain_res

        # Build graph from wiki text
        G = self._build_graph(ctx)

        # Extract claim triples and verify
        triples  = self.parser.extract_triples(claim)
        neg      = self.parser.is_negated(claim)
        results  = [self._check_triple(G, s, r, o, neg, ctx)
                    for s, r, o in triples] if triples else []

        if not results:
            ents    = self.parser.extract_entities(claim)
            results = [self._entity_cooc(ents, ctx)]

        return self._aggregate(claim, results, G, art_keys)

    # -- graph construction ----------------------------------------------------

    def _build_graph(self, ctx: str) -> Any:
        if not _NX:
            return None
        G       = nx.DiGraph()
        triples = self.parser.extract_triples(ctx)
        for s, rel, o in triples:
            G.add_node(s, type="entity")
            G.add_node(o, type="entity")
            G.add_edge(s, o, relation=rel, weight=0.9)
        return G

    # -- domain mismatch (fast path) -------------------------------------------

    def _domain_check(self, claim: str, ctx: str) -> Dict[str, Any]:
        dv      = self.cfg.domain_vocab()
        claim_l = claim.lower()
        ctx_l   = ctx.lower()

        def _find(text: str) -> Set[str]:
            found: Set[str] = set()
            for dom, words in dv.items():
                if any(w in text for w in words[:8]):
                    found.add(dom)
            return found

        wiki_doms  = _find(ctx_l)
        claim_doms = _find(claim_l)
        conflict   = claim_doms - wiki_doms
        support    = claim_doms & wiki_doms

        h = int(hashlib.md5(claim_l.encode()).hexdigest()[:5], 16)
        j = (h % 100 / 100.0 - 0.5) * 0.04

        if conflict and not support and wiki_doms:
            score = float(np.clip(self.scores["confirmed_hallucinated"] + j, 0.60, 0.92))
            return {
                "confident": True, "label": "hallucinated",
                "score": round(score, 3),
                "explanation": (
                    f"Domain mismatch: wiki=[{', '.join(sorted(wiki_doms)[:3])}],"
                    f" claim=[{', '.join(sorted(conflict)[:3])}]"
                ),
                "triples": [], "node_count": 0, "edge_count": 0, "method": "domain",
            }

        if support:
            score = float(np.clip(self.scores["confirmed_factual"] + j, 0.05, 0.25))
            return {
                "confident": True, "label": "factual",
                "score": round(score, 3),
                "explanation": f"Domain match: [{', '.join(support)}]",
                "triples": [], "node_count": 0, "edge_count": 0, "method": "domain",
            }

        return {"confident": False}

    # -- triple check ----------------------------------------------------------

    def _check_triple(
        self,
        G: Any,
        subj: str,
        rel: str,
        obj: str,
        neg: bool,
        ctx: str,
    ) -> Dict[str, Any]:
        ctx_l  = ctx.lower()
        in_ctx = {subj.lower(): subj.lower() in ctx_l,
                   obj.lower():  obj.lower()  in ctx_l}

        if not any(in_ctx.values()):
            return {"verdict": "no_evidence",
                    "score": self.scores["no_evidence"], "triple": (subj, rel, obj)}

        # Graph path check
        if _NX and G is not None:
            nodes_l = {n.lower(): n for n in G.nodes()}
            gs = nodes_l.get(subj.lower())
            go = nodes_l.get(obj.lower())
            if gs and go and G.has_edge(gs, go):
                edge_rel = G[gs][go].get("relation", "")
                verdict  = ("supported" if not neg else "contradicted") if edge_rel == rel else "partial"
                score    = (self.scores["confirmed_factual"] if verdict == "supported"
                             else self.scores["partial_support"])
                return {"verdict": verdict, "score": score, "triple": (subj, rel, obj)}

        # Substring fallback
        verbs = self.cfg.relation_verbs().get(rel, [rel])
        rel_ok = any(v in ctx_l for v in verbs)
        if all(in_ctx.values()) and rel_ok:
            score = (self.scores["confirmed_factual"] if not neg
                      else self.scores["confirmed_hallucinated"])
            return {"verdict": "supported" if not neg else "contradicted",
                    "score": score, "triple": (subj, rel, obj)}

        if all(in_ctx.values()):
            return {"verdict": "partial",
                    "score": self.scores["partial_support"], "triple": (subj, rel, obj)}

        return {"verdict": "no_evidence",
                "score": self.scores["no_evidence"], "triple": (subj, rel, obj)}

    # -- entity co-occurrence fallback -----------------------------------------

    def _entity_cooc(self, entities: List[str], ctx: str) -> Dict[str, Any]:
        ctx_l   = ctx.lower()
        present = [e for e in entities if e.lower() in ctx_l]
        ratio   = len(present) / max(len(entities), 1)
        if ratio > 0.6:
            return {"verdict": "partial", "score": self.scores["partial_support"], "triple": None}
        return {"verdict": "no_evidence", "score": self.scores["no_evidence"], "triple": None}

    # -- aggregation -----------------------------------------------------------

    def _aggregate(
        self,
        claim: str,
        results: List[Dict],
        G: Any,
        art_keys: List[str],
    ) -> Dict[str, Any]:
        h = int(hashlib.md5(claim.lower().encode()).hexdigest()[:4], 16)
        j = (h % 100 / 100.0 - 0.5) * 0.03

        scores   = [r["score"] for r in results]
        verdicts = [r["verdict"] for r in results]
        mean_sc  = float(np.mean(scores)) if scores else self.scores["no_evidence"]
        contradicted = "contradicted" in verdicts

        if contradicted:
            final = float(np.clip(self.scores["confirmed_hallucinated"] + j, 0.55, 0.90))
            label = "hallucinated"
        elif mean_sc < 0.25:
            final = float(np.clip(mean_sc + j, 0.05, 0.28))
            label = "factual"
        elif mean_sc > 0.60:
            final = float(np.clip(mean_sc + j, 0.55, 0.85))
            label = "hallucinated"
        else:
            final = float(np.clip(mean_sc + j, 0.28, 0.58))
            label = "uncertain"

        trips  = [str(r["triple"]) for r in results if r.get("triple")]
        n_nd   = G.number_of_nodes() if (_NX and G) else 0
        n_ed   = G.number_of_edges() if (_NX and G) else 0

        return {
            "confident":   label != "uncertain",
            "label":       label,
            "score":       round(final, 3),
            "explanation": (f"Graph: {len(trips)} triple(s), verdicts={verdicts},"
                            f" articles={art_keys[:3]}"),
            "triples":     trips,
            "node_count":  n_nd,
            "edge_count":  n_ed,
            "method":      "graph_traversal",
        }

    # -- helpers ---------------------------------------------------------------

    def _no_evidence(self, claim: str, reason: str) -> Dict[str, Any]:
        h = int(hashlib.md5(claim.lower().encode()).hexdigest()[:4], 16)
        return {
            "confident":   False,
            "label":       "uncertain",
            "score":       round(float(np.clip(
                self.scores["no_evidence"] + (h % 30 - 15) / 300, 0.30, 0.55
            )), 3),
            "explanation": reason,
            "triples":     [], "node_count": 0, "edge_count": 0,
            "method":      "no_evidence",
        }
