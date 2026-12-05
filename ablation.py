#!/usr/bin/env python3
"""
ablation.py -- NeuroVerify v5.0

Ablation study for the meta-fusion signals: nli, kb, graph, and, when a real
LLM backend is configured, consistency and token_uncert.

What it measures
-----------------
For each available signal S:
  * LEAVE-ONE-OUT: full system with S removed. A large drop means S is
    load-bearing; little/no drop means S is redundant given the others.
  * SINGLE-SIGNAL-ONLY: S alone, no fusion. Establishes each signal's
    standalone ceiling and how much fusion actually adds over the best single
    signal.

Every variant is scored with bootstrap 95% CIs and a paired McNemar test
against the full system, using the exact same protocol as `evaluate.py` -- no
metric is computed differently between "ablation" and "main" results, and
nothing is hardcoded: every number here comes from running the real fusion
and signal code in `nv_build/` on the data you pass in.

Data requirement
-----------------
Ablation results are only meaningful evidence of what the SYSTEM does, not of
what will hold in general, when measured on genuine data. This script REFUSES
to run on a dataset unless it is tagged `"provenance": "real_world_benchmark"`
(the tag `datasets_public.py` writes) -- pass --allow-any-data to override
for local debugging, but do not use an overridden run's numbers for
publication. See PUBLICATION_PROTOCOL.md.

Usage
-----
    python datasets_public.py --load fever_symmetric --out datasets/fsym.json
    python ablation.py --dataset datasets/fsym.json --bootstrap 10000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "nv_build"))
sys.path.insert(0, str(_HERE))

from config import get_config                                    # noqa: E402
from evidence_nli import EvidenceNLI                              # noqa: E402
from static_kb import StaticKB                                    # noqa: E402
from graph_verifier import GraphVerifier                          # noqa: E402
from meta_fusion import MetaFusionEngine, Signal                  # noqa: E402

import importlib.util                                             # noqa: E402
_bm_spec = importlib.util.spec_from_file_location("bm", _HERE / "benchmark.py")
_bm = importlib.util.module_from_spec(_bm_spec)
_bm_spec.loader.exec_module(_bm)
_ev_spec = importlib.util.spec_from_file_location("ev", _HERE / "evaluate.py")
_ev = importlib.util.module_from_spec(_ev_spec)
_ev_spec.loader.exec_module(_ev)


REAL_WORLD_TAG = "real_world_benchmark"


def check_provenance(data: Any, path: str, allow_any: bool) -> None:
    prov = data.get("provenance") if isinstance(data, dict) else None
    if prov == REAL_WORLD_TAG:
        return
    msg = (f"\n  REFUSING TO RUN: '{path}' is not tagged provenance="
          f"'{REAL_WORLD_TAG}' (found: {prov!r}).\n"
          f"  Ablation results are only meaningful on real-world data.\n"
          f"  Load one with: python datasets_public.py --load fever_symmetric\n")
    if allow_any:
        print(msg + "  --allow-any-data set: proceeding anyway. "
              "DO NOT use these numbers for publication.\n")
        return
    sys.exit(msg)


class AblatableDetector:
    """
    Wraps the real signal modules so any subset can be fused, including the
    empty set (falls through to fusion's own no-signal handling). Uses the
    same signal factories as `neuro_kernel.py` -- this is not a re-implementation,
    it calls the identical code path with a restricted signal dict.
    """

    def __init__(self, cfg, sensitivity: str = "balanced",
                sampler=None, logprob_fn=None) -> None:
        self.cfg = cfg
        self.sensitivity = sensitivity
        self.nli = EvidenceNLI(cfg)
        self.kb = StaticKB(cfg)
        self.graph = GraphVerifier(cfg)
        self.fuse = MetaFusionEngine(cfg)
        self.sampler = sampler          # for consistency, if an LLM is configured
        self.logprob_fn = logprob_fn    # for token_uncert, if available

        self._cons = None
        self._toku = None
        if sampler is not None:
            from self_consistency import SelfConsistencyChecker
            self._cons = SelfConsistencyChecker(cfg)
        if logprob_fn is not None:
            from token_uncertainty import TokenUncertaintyAnalyzer
            self._toku = TokenUncertaintyAnalyzer(cfg)

    def available_signals(self) -> List[str]:
        sigs = ["nli", "kb", "graph"]
        if self._cons is not None:
            sigs.append("consistency")
        if self._toku is not None:
            sigs.append("token_uncert")
        return sigs

    def _compute_signals(self, claim: str, evidence: str) -> Dict[str, Signal]:
        wiki_auto = {"combined_context": evidence, "articles_found": ["evidence"],
                     "articles": {"evidence": evidence}}
        nli_res = self.nli.judge(claim, evidence)
        kb_label, kb_score, kb_expl = self.kb.check(claim)
        graph_res = self.graph.verify(claim, wiki_auto)

        sigs = {
            "nli":   MetaFusionEngine.nli_signal(nli_res),
            "kb":    MetaFusionEngine.kb_signal(kb_label, kb_score, kb_expl),
            "graph": MetaFusionEngine.graph_signal(graph_res),
        }
        if self._cons is not None:
            cons_res = self._cons.check(main_answer=claim, sampler=self.sampler,
                                        query=claim, available=True)
            sigs["consistency"] = MetaFusionEngine.consistency_signal(cons_res)
        if self._toku is not None:
            lp = self.logprob_fn(claim) if self.logprob_fn else None
            uq_res = self._toku.analyze(lp)
            sigs["token_uncert"] = MetaFusionEngine.token_uncertainty_signal(uq_res)
        return sigs

    def predict(self, claim: str, evidence: str,
               include: Optional[List[str]] = None) -> Tuple[float, int]:
        """
        include=None -> all available signals (full system).
        include=[...] -> restrict fusion to exactly these signal names.
        """
        sigs = self._compute_signals(claim, evidence)
        if include is not None:
            sigs = {k: v for k, v in sigs.items() if k in include}
        fusion = self.fuse.fuse(sigs, self.sensitivity)
        pred = 1 if fusion.is_hallucinated else 0
        return fusion.final_score, pred

    def predict_batch(self, items: List[Dict],
                      include: Optional[List[str]] = None) -> Tuple[List[float], List[int]]:
        scores, preds = [], []
        for it in items:
            s, p = self.predict(it["claim"], it["evidence"], include=include)
            scores.append(s)
            preds.append(p)
        return scores, preds


def run_ablation(cfg, items: List[Dict], sensitivity: str = "balanced",
                 n_boot: int = 5000) -> Dict[str, Any]:
    y = [int(i["label"]) for i in items]
    det = AblatableDetector(cfg, sensitivity=sensitivity)
    all_signals = det.available_signals()

    variants: Dict[str, Optional[List[str]]] = {"FULL_SYSTEM": None}
    for s in all_signals:
        variants[f"minus_{s}"] = [x for x in all_signals if x != s]
    for s in all_signals:
        variants[f"only_{s}"] = [s]

    rows: List[Dict[str, Any]] = []
    preds_by_variant: Dict[str, List[int]] = {}
    for name, include in variants.items():
        scores, preds = det.predict_batch(items, include=include)
        preds_by_variant[name] = preds
        row: Dict[str, Any] = {"variant": name,
                               "signals_used": include if include is not None else all_signals}
        for metric in _ev.METRICS:
            pt, lo, hi = _ev.bootstrap_ci(y, scores, preds, metric, n_boot=n_boot)
            row[metric] = round(pt, 1)
            row[f"{metric}_ci"] = [round(lo, 1), round(hi, 1)]
        rows.append(row)

    full_preds = preds_by_variant["FULL_SYSTEM"]
    sig: Dict[str, Any] = {}
    for name, preds in preds_by_variant.items():
        if name == "FULL_SYSTEM":
            continue
        n01, n10, p = _ev.mcnemar_exact(y, full_preds, preds)
        sig[name] = {"full_wrong_variant_right": n01,
                    "full_right_variant_wrong": n10,
                    "p_value": round(p, 4),
                    "significant_at_0.05": bool(p < 0.05)}

    return {
        "n": len(items), "n_hallucinated": sum(y), "n_factual": len(y) - sum(y),
        "signals_available": all_signals, "sensitivity": sensitivity,
        "bootstrap_iterations": n_boot,
        "rows": rows, "significance_vs_full_system": sig,
    }


def print_ablation(rep: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print(f"  ABLATION STUDY   n={rep['n']} "
          f"({rep['n_hallucinated']} hallucinated / {rep['n_factual']} factual)")
    print(f"  signals available: {rep['signals_available']}")
    print(f"  bootstrap: {rep['bootstrap_iterations']} iterations, 95% CI")
    print("=" * 78)

    print(f"\n  {'Variant':<18}{'Accuracy (95% CI)':<24}{'AUROC (95% CI)':<24}{'F1':<8}")
    print("  " + "-" * 72)
    full = next(r for r in rep["rows"] if r["variant"] == "FULL_SYSTEM")
    print(f"  {'FULL_SYSTEM':<18}"
          f"{full['accuracy']:.1f} [{full['accuracy_ci'][0]:.0f}-{full['accuracy_ci'][1]:.0f}]"
          f"{'':<10}"
          f"{full['auroc']:.1f} [{full['auroc_ci'][0]:.0f}-{full['auroc_ci'][1]:.0f}]"
          f"{'':<10}{full['f1']:<8.1f}")

    print("\n  Leave-one-out (drop from FULL_SYSTEM shows how load-bearing each signal is):")
    for r in rep["rows"]:
        if not r["variant"].startswith("minus_"):
            continue
        d_acc = r["accuracy"] - full["accuracy"]
        d_auc = r["auroc"] - full["auroc"]
        sig = rep["significance_vs_full_system"].get(r["variant"], {})
        flag = " *SIG*" if sig.get("significant_at_0.05") else ""
        print(f"    {r['variant']:<16} acc={r['accuracy']:.1f} (Δ{d_acc:+.1f})  "
              f"auroc={r['auroc']:.1f} (Δ{d_auc:+.1f})  p={sig.get('p_value','?')}{flag}")

    print("\n  Single-signal-only (ceiling of each signal alone, no fusion):")
    for r in rep["rows"]:
        if not r["variant"].startswith("only_"):
            continue
        sig = rep["significance_vs_full_system"].get(r["variant"], {})
        flag = " *SIG*" if sig.get("significant_at_0.05") else ""
        print(f"    {r['variant']:<16} acc={r['accuracy']:.1f}  "
              f"auroc={r['auroc']:.1f}  vs full p={sig.get('p_value','?')}{flag}")

    print("\n  Interpretation")
    print("  " + "-" * 72)
    print("  * A large NEGATIVE delta in leave-one-out means that signal is")
    print("    load-bearing: removing it hurts the system.")
    print("  * A delta near zero (not significant) means that signal is")
    print("    redundant given the others, on this data.")
    print("  * If a single-signal-only variant matches or beats FULL_SYSTEM,")
    print("    fusion is not adding value over that one signal here.")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroVerify fusion-signal ablation study")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--sensitivity", default="balanced",
                    choices=["low", "balanced", "high"])
    ap.add_argument("--allow-any-data", action="store_true",
                    help="skip the real-world-provenance check (debugging only)")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    data = json.loads(Path(args.dataset).read_text("utf-8"))
    check_provenance(data, args.dataset, args.allow_any_data)
    items = data["items"] if isinstance(data, dict) else data
    if not items:
        sys.exit("Dataset has no items.")

    cfg = get_config()
    rep = run_ablation(cfg, items, sensitivity=args.sensitivity,
                       n_boot=args.bootstrap)
    print_ablation(rep)

    if args.output:
        Path(args.output).write_text(json.dumps(rep, indent=2), "utf-8")
        print(f"  Saved -> {args.output}\n")


if __name__ == "__main__":
    main()
