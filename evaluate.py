#!/usr/bin/env python3
"""
evaluate.py -- NeuroVerify v5.0

Publication-grade evaluation harness.

What this adds over benchmark.py
--------------------------------
  * Bootstrap 95% confidence intervals on every metric. With small evaluation
    sets a point estimate is close to meaningless; the CI is the honest
    summary.
  * Paired significance testing (McNemar's exact test) between NeuroVerify and
    each baseline, so "beats baseline X" is a claim with a p-value rather than
    a vibe.
  * Explicit UNAVAILABLE reporting for baselines that could not run, instead of
    dropping them from the table (which would silently flatter whatever
    remains).
  * Dev-vs-holdout reporting, because a single number from the set the method
    was tuned on is not an estimate of generalization.

Usage
-----
  python evaluate.py                        # dev + holdout, all baselines
  python evaluate.py --dataset path.json
  python evaluate.py --bootstrap 10000
  python evaluate.py --output report.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "nv_build"))
sys.path.insert(0, str(_HERE))

from config import get_config                                  # noqa: E402
import baselines as BL                                          # noqa: E402

import importlib.util                                           # noqa: E402
_spec = importlib.util.spec_from_file_location("bm", _HERE / "benchmark.py")
_bm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bm)


# =============================================================================
# statistics
# =============================================================================

def bootstrap_ci(y_true: List[int], scores: List[float], preds: List[int],
                 metric: str, n_boot: int = 5000, seed: int = 0,
                 alpha: float = 0.05) -> Tuple[float, float, float]:
    """
    Returns (point_estimate, lo, hi) for the requested metric via the
    percentile bootstrap over items.
    """
    rng = random.Random(seed)
    n = len(y_true)

    def compute(yy, ss, pp) -> Optional[float]:
        if len(set(yy)) < 2:
            return None
        if metric == "accuracy":
            return _bm.accuracy(yy, pp) * 100
        if metric == "auroc":
            return _bm.auroc(yy, ss) * 100
        if metric == "auprc":
            return _bm.auprc(yy, ss) * 100
        if metric == "f1":
            return _bm.precision_recall_f1(yy, pp)[2] * 100
        if metric == "precision":
            return _bm.precision_recall_f1(yy, pp)[0] * 100
        if metric == "recall":
            return _bm.precision_recall_f1(yy, pp)[1] * 100
        if metric == "mcc":
            return _bm.mcc(yy, pp) * 100
        raise ValueError(metric)

    point = compute(y_true, scores, preds)
    if point is None:
        return float("nan"), float("nan"), float("nan")

    vals: List[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        v = compute([y_true[i] for i in idx],
                    [scores[i] for i in idx],
                    [preds[i] for i in idx])
        if v is not None:
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    vals.sort()
    lo = vals[int((alpha / 2) * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return point, lo, hi


def mcnemar_exact(y_true: List[int], preds_a: List[int],
                  preds_b: List[int]) -> Tuple[int, int, float]:
    """
    McNemar's exact test on paired predictions.
    Returns (n01, n10, p_value) where
      n01 = A wrong, B right ; n10 = A right, B wrong.
    Two-sided exact binomial test on the discordant pairs.
    """
    n01 = sum(1 for t, a, b in zip(y_true, preds_a, preds_b)
              if a != t and b == t)
    n10 = sum(1 for t, a, b in zip(y_true, preds_a, preds_b)
              if a == t and b != t)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    # two-sided exact binomial with p=0.5
    cum = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return n01, n10, float(min(1.0, 2 * cum))


# =============================================================================
# evaluation
# =============================================================================

METRICS = ["accuracy", "auroc", "auprc", "f1", "precision", "recall", "mcc"]


def evaluate_set(cfg, items: List[Dict], set_name: str,
                 n_boot: int = 5000, sensitivity: str = "balanced",
                 skip: Optional[List[str]] = None) -> Dict[str, Any]:
    y = [int(i["label"]) for i in items]

    # --- NeuroVerify ---------------------------------------------------------
    det = _bm.OfflineDetector(cfg, sensitivity=sensitivity, live=False)
    nv_scores, nv_preds = [], []
    for it in items:
        s, p, _info = det.predict(it["claim"], it["evidence"])
        nv_scores.append(s)
        nv_preds.append(p)

    methods: Dict[str, Dict[str, Any]] = {
        "NeuroVerify": {"scores": nv_scores, "preds": nv_preds, "status": "ok"}
    }
    methods.update(BL.run_all(items, skip=skip))

    # --- metrics + CIs -------------------------------------------------------
    rows: List[Dict[str, Any]] = []
    for name, m in methods.items():
        if m["status"] != "ok" and not str(m["status"]).startswith("ok"):
            rows.append({"method": name, "status": m["status"], "available": False})
            continue
        row: Dict[str, Any] = {"method": name, "status": m["status"],
                               "available": True}
        for metric in METRICS:
            pt, lo, hi = bootstrap_ci(y, m["scores"], m["preds"], metric,
                                      n_boot=n_boot)
            row[metric] = round(pt, 1)
            row[f"{metric}_ci"] = [round(lo, 1), round(hi, 1)]
        rows.append(row)

    # --- significance vs NeuroVerify ----------------------------------------
    sig: Dict[str, Any] = {}
    for name, m in methods.items():
        if name == "NeuroVerify" or not m["preds"]:
            continue
        n01, n10, p = mcnemar_exact(y, nv_preds, m["preds"])
        sig[name] = {
            "nv_wrong_other_right": n01,
            "nv_right_other_wrong": n10,
            "p_value": round(p, 4),
            "significant_at_0.05": bool(p < 0.05),
        }

    n_pos = sum(y)
    return {
        "set": set_name,
        "n": len(items),
        "n_hallucinated": n_pos,
        "n_factual": len(y) - n_pos,
        "sensitivity": sensitivity,
        "bootstrap_iterations": n_boot,
        "rows": rows,
        "significance_vs_neuroverify": sig,
    }


# =============================================================================
# reporting
# =============================================================================

def print_report(rep: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print(f"  {rep['set']}   n={rep['n']} "
          f"({rep['n_hallucinated']} hallucinated / {rep['n_factual']} factual)")
    print(f"  bootstrap: {rep['bootstrap_iterations']} iterations, 95% CI")
    print("=" * 78)

    avail = [r for r in rep["rows"] if r.get("available")]
    unavail = [r for r in rep["rows"] if not r.get("available")]

    print(f"\n  {'Method':<17}{'Accuracy (95% CI)':<26}{'AUROC (95% CI)':<26}{'F1':<8}")
    print("  " + "-" * 74)
    for r in sorted(avail, key=lambda x: -x.get("auroc", 0)):
        acc = f"{r['accuracy']:.1f} [{r['accuracy_ci'][0]:.0f}-{r['accuracy_ci'][1]:.0f}]"
        auc = f"{r['auroc']:.1f} [{r['auroc_ci'][0]:.0f}-{r['auroc_ci'][1]:.0f}]"
        star = " *" if r["method"] == "NeuroVerify" else ""
        print(f"  {r['method']:<17}{acc:<26}{auc:<26}{r['f1']:<8.1f}{star}")

    if unavail:
        print("\n  UNAVAILABLE (reported, not silently dropped):")
        for r in unavail:
            print(f"    {r['method']:<17} {r['status']}")

    sig = rep.get("significance_vs_neuroverify", {})
    if sig:
        print("\n  McNemar exact test vs NeuroVerify (paired, on binary predictions):")
        for name, s in sig.items():
            verdict = ("SIGNIFICANT" if s["significant_at_0.05"]
                       else "not significant")
            print(f"    vs {name:<16} p={s['p_value']:<8} {verdict}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroVerify publication-grade evaluation")
    ap.add_argument("--dataset", default=None,
                    help="single dataset json; default runs dev + holdout")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--sensitivity", default="balanced",
                    choices=["low", "balanced", "high"])
    ap.add_argument("--skip", nargs="*", default=None,
                    help="baseline names to skip")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    cfg = get_config()
    reports = []

    if args.dataset:
        targets = [(Path(args.dataset).stem, Path(args.dataset))]
    else:
        targets = [
            ("DEV (tuned on -- optimistically biased)",
             _HERE / "datasets" / "eval_claims.json"),
            ("HOLDOUT (never used for tuning)",
             _HERE / "datasets" / "holdout_claims.json"),
        ]

    PROVENANCE_LABELS = {
        "real_world_benchmark": "REAL-WORLD BENCHMARK (publication-eligible)",
        "synthetic_diagnostic_only": "SYNTHETIC -- diagnostic only, NOT for publication numbers",
        "hand_curated_dev_fixture": "HAND-CURATED DEV FIXTURE -- NOT for publication numbers",
    }

    for name, path in targets:
        data = json.loads(Path(path).read_text("utf-8"))
        prov = data.get("provenance") if isinstance(data, dict) else None
        label = PROVENANCE_LABELS.get(prov, f"UNKNOWN PROVENANCE ({prov!r}) -- treat as non-publication")
        print(f"\n  >>> DATA PROVENANCE: {label}")
        items = data["items"] if isinstance(data, dict) else data
        rep = evaluate_set(cfg, items, name, n_boot=args.bootstrap,
                           sensitivity=args.sensitivity, skip=args.skip)
        rep["provenance"] = prov
        print_report(rep)
        reports.append(rep)

    print("  Interpretation notes")
    print("  " + "-" * 74)
    print("  * Overlapping confidence intervals mean the difference between two")
    print("    methods is not established by this evaluation.")
    print("  * An AUROC CI that includes 50 means the method is not")
    print("    distinguishable from chance on this data.")
    print("  * Holdout numbers, not dev numbers, estimate real-world performance.")
    print()

    if args.output:
        Path(args.output).write_text(json.dumps(reports, indent=2), "utf-8")
        print(f"  Saved -> {args.output}\n")


if __name__ == "__main__":
    main()
