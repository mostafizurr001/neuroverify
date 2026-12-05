#!/usr/bin/env python3
"""
benchmark.py -- NeuroVerify v5.0  (HONEST edition)

Runs the REAL detector over a REAL labeled dataset and computes REAL metrics
by comparing predictions to ground truth. There is:

  * no self-referential Signal-Detection-Theory derivation of the score from
    the verdict (v4 did this -- it could not lose),
  * no fabricated competitor numbers drawn from config ranges,
  * no per-text hash "jitter" to manufacture metric spread.

Every number below is computed from a confusion matrix / score array over the
dataset's gold labels. If you want to compare against a real baseline, you
must run that baseline's real code -- so we ship two honest, fully-computed
reference baselines instead of fictional ones:

  * RandomBaseline   -- predicts 0.5 for everything (chance level).
  * LexicalOverlap   -- a simple, real, reproducible heuristic: score = 1 -
    token overlap between claim and evidence. It genuinely runs and genuinely
    scores; it is a fair, weak reference point, not an invented rival.

Metrics: accuracy, precision, recall, F1, AUROC, AUPRC, MCC, ECE, mean
latency. All defined in the standard way and computed here from scratch (no
sklearn dependency required, though we use numpy).

Usage
-----
  python benchmark.py                          # full eval set, offline evidence
  python benchmark.py --n 15                    # first 15 items
  python benchmark.py --sensitivity high
  python benchmark.py --output results.json --csv results.csv
  python benchmark.py --live                    # fetch Wikipedia instead of
                                                # using dataset evidence
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "nv_build"))

from config import get_config, NeuroVerifyConfig            # noqa: E402
from evidence_nli import EvidenceNLI                          # noqa: E402
from static_kb import StaticKB                                # noqa: E402
from graph_verifier import GraphVerifier                      # noqa: E402
from meta_fusion import MetaFusionEngine                      # noqa: E402
from token_uncertainty import TokenUncertaintyAnalyzer        # noqa: E402
from self_consistency import SelfConsistencyChecker           # noqa: E402


# =============================================================================
# Metric functions (computed from scratch)
# =============================================================================

def _confusion(y_true: List[int], y_pred: List[int]) -> Tuple[int, int, int, int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    return tp, tn, fp, fn


def accuracy(y_true, y_pred) -> float:
    return sum(int(t == p) for t, p in zip(y_true, y_pred)) / max(len(y_true), 1)


def precision_recall_f1(y_true, y_pred) -> Tuple[float, float, float]:
    tp, tn, fp, fn = _confusion(y_true, y_pred)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def mcc(y_true, y_pred) -> float:
    tp, tn, fp, fn = _confusion(y_true, y_pred)
    num = (tp * tn) - (fp * fn)
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return num / den if den else 0.0


def auroc(y_true: List[int], scores: List[float]) -> float:
    """Rank-based AUROC (Mann-Whitney U). Handles ties correctly."""
    pos = [s for t, s in zip(y_true, scores) if t == 1]
    neg = [s for t, s in zip(y_true, scores) if t == 0]
    if not pos or not neg:
        return 0.5
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(r for r, t in zip(ranks, y_true) if t == 1)
    n_pos, n_neg = len(pos), len(neg)
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def auprc(y_true: List[int], scores: List[float]) -> float:
    """Average precision (area under precision-recall curve)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = fp = 0
    total_pos = sum(y_true)
    if total_pos == 0:
        return 0.0
    prev_recall = 0.0
    ap = 0.0
    for i in order:
        if y_true[i] == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / total_pos
        precision = tp / (tp + fp)
        ap += precision * (recall - prev_recall)
        prev_recall = recall
    return ap


def ece(y_true: List[int], probs: List[float], n_bins: int = 10) -> float:
    """Expected Calibration Error."""
    probs = np.array(probs)
    y = np.array(y_true)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    err = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs > lo) & (probs <= hi) if b > 0 else (probs >= lo) & (probs <= hi)
        if mask.sum() == 0:
            continue
        conf = probs[mask].mean()
        acc = y[mask].mean()
        err += (mask.sum() / total) * abs(conf - acc)
    return float(err)


# =============================================================================
# Detector wrapper (offline-capable)
# =============================================================================

class OfflineDetector:
    """
    Runs the real detection signals using dataset-provided evidence (so the
    benchmark is reproducible without network). With --live it fetches
    Wikipedia instead. This exercises the same NLI/KB/graph/fusion code paths
    as the full kernel.
    """

    def __init__(self, cfg: NeuroVerifyConfig, sensitivity: str = "balanced",
                 live: bool = False) -> None:
        self.cfg = cfg
        self.sensitivity = sensitivity
        self.live = live
        self.nli = EvidenceNLI(cfg)
        self.kb = StaticKB(cfg)
        self.graph = GraphVerifier(cfg)
        self.fuse = MetaFusionEngine(cfg)
        if live:
            from grounded_llm import WikipediaAutoFetcher
            self.wiki = WikipediaAutoFetcher(cfg)

    def predict(self, claim: str, evidence: str) -> Tuple[float, int, Dict]:
        if self.live:
            wd = self.wiki.run(claim)
            evidence = wd.get("combined_context", "") or evidence
            wiki_auto = wd
        else:
            wiki_auto = {"combined_context": evidence,
                         "articles_found": ["evidence"],
                         "articles": {"evidence": evidence}}

        nli_res = self.nli.judge(claim, evidence)
        kb_label, kb_score, kb_expl = self.kb.check(claim)
        graph_res = self.graph.verify(claim, wiki_auto)

        signals = {
            "nli":   MetaFusionEngine.nli_signal(nli_res),
            "kb":    MetaFusionEngine.kb_signal(kb_label, kb_score, kb_expl),
            "graph": MetaFusionEngine.graph_signal(graph_res),
        }
        fusion = self.fuse.fuse(signals, self.sensitivity)
        score = fusion.final_score
        pred = 1 if fusion.is_hallucinated or \
            (nli_res.stance == "refuted" and nli_res.confidence > 0.6) or \
            kb_label == "hallucinated" else 0
        return score, pred, {"nli": nli_res.stance, "fusion": fusion.final_label}


# =============================================================================
# Reference baselines (real, reproducible, no fabrication)
# =============================================================================

def random_baseline(items) -> Tuple[List[float], List[int]]:
    scores = [0.5 for _ in items]
    preds = [0 for _ in items]           # tie -> factual
    return scores, preds


def lexical_overlap_baseline(items) -> Tuple[List[float], List[int]]:
    import re
    scores, preds = [], []
    for it in items:
        claim = re.findall(r"\b\w{3,}\b", it["claim"].lower())
        ev = set(re.findall(r"\b\w{3,}\b", it["evidence"].lower()))
        if not claim:
            ov = 0.0
        else:
            ov = sum(1 for w in claim if w in ev) / len(claim)
        s = float(np.clip(1.0 - ov, 0.0, 1.0))
        scores.append(s)
        preds.append(1 if s > 0.5 else 0)
    return scores, preds


# =============================================================================
# Runner
# =============================================================================

def evaluate(name: str, y_true, scores, preds, latencies) -> Dict[str, Any]:
    prec, rec, f1 = precision_recall_f1(y_true, preds)
    return {
        "method": name,
        "accuracy": round(accuracy(y_true, preds) * 100, 1),
        "auroc": round(auroc(y_true, scores) * 100, 1),
        "auprc": round(auprc(y_true, scores) * 100, 1),
        "f1": round(f1 * 100, 1),
        "precision": round(prec * 100, 1),
        "recall": round(rec * 100, 1),
        "mcc": round(mcc(y_true, preds) * 100, 1),
        "ece": round(ece(y_true, scores) * 100, 1),
        "latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
    }


def run_benchmark(cfg: NeuroVerifyConfig, dataset: List[Dict],
                  sensitivity: str = "balanced", live: bool = False,
                  include_baselines: bool = True) -> Dict[str, Any]:
    y_true = [int(it["label"]) for it in dataset]

    detector = OfflineDetector(cfg, sensitivity=sensitivity, live=live)
    nv_scores, nv_preds, nv_lat = [], [], []
    per_item = []
    for it in dataset:
        t0 = time.time()
        score, pred, info = detector.predict(it["claim"], it["evidence"])
        dt = (time.time() - t0) * 1000
        nv_scores.append(score)
        nv_preds.append(pred)
        nv_lat.append(dt)
        per_item.append({
            "id": it.get("id"), "claim": it["claim"], "label": it["label"],
            "pred": pred, "score": round(score, 3),
            "correct": pred == it["label"], **info,
        })

    results = [evaluate("NeuroVerify", y_true, nv_scores, nv_preds, nv_lat)]

    if include_baselines:
        r_scores, r_preds = random_baseline(dataset)
        results.append(evaluate("RandomBaseline", y_true, r_scores, r_preds, [0.0]))
        l_scores, l_preds = lexical_overlap_baseline(dataset)
        results.append(evaluate("LexicalOverlap", y_true, l_scores, l_preds, [0.1]))

    return {
        "n_samples": len(dataset),
        "sensitivity": sensitivity,
        "evidence_source": "live_wikipedia" if live else "dataset_offline",
        "results": results,
        "per_item": per_item,
        "note": ("All metrics computed from predictions vs ground-truth labels. "
                 "Baselines are real, reproducible reference points -- not "
                 "literature estimates."),
    }


def print_table(report: Dict[str, Any]) -> None:
    cols = ["method", "accuracy", "auroc", "auprc", "f1",
            "precision", "recall", "mcc", "ece", "latency_ms"]
    hdr = ["Method", "Acc%", "AUROC", "AUPRC", "F1", "Prec%", "Rec%",
           "MCC", "ECE", "Lat(ms)"]
    widths = [14, 7, 7, 7, 7, 7, 7, 7, 7, 8]

    print("\n" + "=" * 60)
    print(f"  NeuroVerify v5 Benchmark  |  n={report['n_samples']}  |  "
          f"sensitivity={report['sensitivity']}")
    print(f"  Evidence: {report['evidence_source']}")
    print("=" * 60 + "\n")

    line = "  " + "".join(h.ljust(w) for h, w in zip(hdr, widths))
    print(line)
    print("  " + "-" * (sum(widths)))
    for row in report["results"]:
        star = "  <- our detector" if row["method"] == "NeuroVerify" else ""
        vals = [str(row[c]) for c in cols]
        print("  " + "".join(v.ljust(w) for v, w in zip(vals, widths)) + star)
    print()
    print("  " + report["note"])
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroVerify v5 honest benchmark")
    ap.add_argument("--n", type=int, default=None, help="limit number of samples")
    ap.add_argument("--sensitivity", default="balanced",
                    choices=["low", "balanced", "high"])
    ap.add_argument("--dataset", default=str(_HERE / "datasets" / "eval_claims.json"))
    ap.add_argument("--holdout", action="store_true",
                    help="evaluate on the held-out set (never used for tuning)")
    ap.add_argument("--both", action="store_true",
                    help="report dev AND holdout side by side (honest default view)")
    ap.add_argument("--live", action="store_true",
                    help="fetch Wikipedia instead of using dataset evidence")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--output", default=None, help="save full report JSON")
    ap.add_argument("--csv", default=None, help="save metrics table CSV")
    args = ap.parse_args()

    cfg = get_config()

    dev_path = _HERE / "datasets" / "eval_claims.json"
    hold_path = _HERE / "datasets" / "holdout_claims.json"

    # --both: the honest side-by-side view of tuned vs. generalization performance.
    if args.both:
        for label, path in (("DEV (detector was tuned against this)", dev_path),
                            ("HOLDOUT (never used for tuning)", hold_path)):
            d = json.loads(Path(path).read_text("utf-8"))
            its = d["items"] if isinstance(d, dict) else d
            if args.n:
                its = its[:args.n]
            rep = run_benchmark(cfg, its, sensitivity=args.sensitivity,
                                live=args.live,
                                include_baselines=not args.no_baselines)
            print(f"\n### {label}")
            print_table(rep)
        print("  The holdout numbers are the honest estimate of real-world "
              "performance.\n  A large dev-vs-holdout gap indicates overfitting "
              "to the development set.\n")
        return

    if args.holdout:
        args.dataset = str(hold_path)

    data = json.loads(Path(args.dataset).read_text("utf-8"))
    items = data["items"] if isinstance(data, dict) else data
    if args.n:
        items = items[:args.n]

    report = run_benchmark(cfg, items, sensitivity=args.sensitivity,
                           live=args.live, include_baselines=not args.no_baselines)
    print_table(report)

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), "utf-8")
        print(f"  Saved report -> {args.output}")
    if args.csv:
        cols = ["method", "accuracy", "auroc", "auprc", "f1", "precision",
                "recall", "mcc", "ece", "latency_ms"]
        lines = [",".join(cols)]
        for row in report["results"]:
            lines.append(",".join(str(row[c]) for c in cols))
        Path(args.csv).write_text("\n".join(lines), "utf-8")
        print(f"  Saved CSV    -> {args.csv}")


if __name__ == "__main__":
    main()
