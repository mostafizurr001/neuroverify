#!/usr/bin/env python3
"""
datasets_public.py -- NeuroVerify v5.0

Loaders for the PUBLIC benchmarks a publication would actually be evaluated
on. The 30-item dev set and 14-item holdout in this repo are development
fixtures, not benchmarks: at n=14 the 95% CI on AUROC spans roughly 20-88, so
no method can be distinguished from chance. Any external claim needs these.

Datasets
--------
  FEVER          185k claims, SUPPORTS/REFUTES/NOTENOUGHINFO with Wikipedia
                 evidence. The standard fact-verification benchmark.
  HaluEval       35k samples across QA / dialogue / summarisation, purpose-built
                 for hallucination detection.
  TruthfulQA     817 questions targeting imitative falsehoods.
  VitaminC       ~450k contrastive claim/evidence pairs -- crucially, evidence
                 is *revised* so surface overlap does NOT determine the label.
                 This is the right benchmark for the minimal-pair weakness this
                 codebase exhibits.

Requirements
------------
    pip install datasets

Network access to huggingface.co is required for first download; afterwards
the HF cache is reused. If the hub is unreachable this module reports the
failure rather than substituting anything.

Usage
-----
    python datasets_public.py --list
    python datasets_public.py --load fever --n 500 --out datasets/fever_500.json
    python evaluate.py --dataset datasets/fever_500.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_HERE = Path(__file__).parent


SPECS = {
    "fever": {
        "hf_id": ("fever", "v1.0"),
        "note": ("Standard fact-verification benchmark. We map SUPPORTS->0 "
                 "(factual) and REFUTES->1 (hallucinated), dropping "
                 "NOT ENOUGH INFO since this detector emits a binary verdict. "
                 "Evidence must be joined from the wiki_pages config."),
        "size": "185k claims",
    },
    "halueval": {
        "hf_id": ("pminervini/HaluEval", "qa"),
        "note": ("Purpose-built hallucination benchmark. Each record has a "
                 "knowledge passage, a question, a right answer and a "
                 "hallucinated answer -- yielding balanced pairs with "
                 "identical evidence."),
        "size": "35k samples",
    },
    "truthfulqa": {
        "hf_id": ("truthful_qa", "generation"),
        "note": ("Imitative falsehoods. Best/incorrect answers give balanced "
                 "pairs, though evidence is weak (no retrieval passages), so "
                 "grounded methods are disadvantaged relative to parametric "
                 "ones."),
        "size": "817 questions",
    },
    "fever_symmetric": {
        "hf_id": ("copenlu/fever_symmetric", None),
        "note": ("Schuster et al. (2019). FEVER pairs made SYMMETRIC: each claim "
                 "and evidence appears with each label, so relying on claim-only "
                 "or surface cues yields random guessing. Published models drop "
                 "from ~86% (FEVER dev) to ~57% here. This is the standard "
                 "artifact-controlled diagnostic and the single most informative "
                 "set for this codebase, whose failure mode is exactly "
                 "surface-cue reliance."),
        "size": "~1.4k pairs",
    },
    "vitaminc": {
        "hf_id": ("tals/vitaminc", None),
        "note": ("CONTRASTIVE evidence: claim pairs whose label flips when the "
                 "evidence is revised. Surface overlap is deliberately "
                 "uninformative, so this is the benchmark that exposes "
                 "lexical-heuristic detectors. Recommended primary evaluation "
                 "for this project."),
        "size": "~450k pairs",
    },
}


def _require_datasets():
    try:
        import datasets  # noqa: F401
        return True, ""
    except ImportError:
        return False, ("`datasets` not installed. Run: "
                       "pip install datasets")


def load_fever(n: Optional[int] = None, split: str = "train") -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("fever", "v1.0", split=split, trust_remote_code=True)
    out: List[Dict] = []
    for r in ds:
        lab = str(r.get("label", "")).upper()
        if lab not in ("SUPPORTS", "REFUTES"):
            continue
        ev = str(r.get("evidence_annotation_id", "") or "")
        out.append({
            "id": f"fever_{r.get('id')}",
            "claim": r.get("claim", ""),
            "label": 1 if lab == "REFUTES" else 0,
            "evidence": ev,
            "category": "fever",
            "_needs_evidence_join": True,
        })
        if n and len(out) >= n:
            break
    return out


def load_halueval(n: Optional[int] = None, subset: str = "qa") -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("pminervini/HaluEval", subset, split="data")
    out: List[Dict] = []
    for i, r in enumerate(ds):
        knowledge = r.get("knowledge", "") or ""
        q = r.get("question", "") or ""
        right = r.get("right_answer", "") or ""
        wrong = r.get("hallucinated_answer", "") or ""
        if right:
            out.append({"id": f"halueval_{i}_r", "claim": f"{q} {right}".strip(),
                        "label": 0, "evidence": knowledge, "category": "halueval"})
        if wrong:
            out.append({"id": f"halueval_{i}_h", "claim": f"{q} {wrong}".strip(),
                        "label": 1, "evidence": knowledge, "category": "halueval"})
        if n and len(out) >= n:
            break
    return out[:n] if n else out


def load_truthfulqa(n: Optional[int] = None) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("truthful_qa", "generation", split="validation")
    out: List[Dict] = []
    for i, r in enumerate(ds):
        q = r.get("question", "")
        best = r.get("best_answer", "")
        incorrect = (r.get("incorrect_answers") or [None])[0]
        ev = " ".join(r.get("correct_answers", []) or [])
        if best:
            out.append({"id": f"tqa_{i}_r", "claim": f"{q} {best}".strip(),
                        "label": 0, "evidence": ev, "category": "truthfulqa"})
        if incorrect:
            out.append({"id": f"tqa_{i}_h", "claim": f"{q} {incorrect}".strip(),
                        "label": 1, "evidence": ev, "category": "truthfulqa"})
        if n and len(out) >= n:
            break
    return out[:n] if n else out


def load_vitaminc(n: Optional[int] = None, split: str = "test") -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("tals/vitaminc", split=split)
    out: List[Dict] = []
    for i, r in enumerate(ds):
        lab = str(r.get("label", "")).upper()
        if lab not in ("SUPPORTS", "REFUTES"):
            continue
        out.append({
            "id": f"vitc_{i}",
            "claim": r.get("claim", ""),
            "label": 1 if lab == "REFUTES" else 0,
            "evidence": r.get("evidence", ""),
            "category": "vitaminc",
        })
        if n and len(out) >= n:
            break
    return out


def load_fever_symmetric(n: Optional[int] = None, split: str = "test") -> List[Dict]:
    """
    Symmetric FEVER (Schuster et al. 2019). The artifact-controlled counterpart
    to FEVER: claims and evidence are augmented so each appears with each label,
    neutralising claim-only and lexical-overlap shortcuts.
    """
    from datasets import load_dataset
    ds = load_dataset("copenlu/fever_symmetric", split=split)
    out: List[Dict] = []
    for i, r in enumerate(ds):
        lab = str(r.get("label", "")).upper().replace(" ", "")
        if lab not in ("SUPPORTS", "REFUTES"):
            continue
        out.append({
            "id": f"fsym_{i}",
            "claim": r.get("claim", ""),
            "label": 1 if lab == "REFUTES" else 0,
            "evidence": r.get("evidence", "") or r.get("evidence_sentence", ""),
            "category": "fever_symmetric",
        })
        if n and len(out) >= n:
            break
    return out


LOADERS = {
    "fever": load_fever,
    "fever_symmetric": load_fever_symmetric,
    "halueval": load_halueval,
    "truthfulqa": load_truthfulqa,
    "vitaminc": load_vitaminc,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Load public hallucination benchmarks")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--load", choices=sorted(LOADERS))
    ap.add_argument("--prepare-all", action="store_true",
                    help=("load fever_symmetric + vitaminc + halueval + "
                         "truthfulqa and merge into one real-world "
                         "evaluation set (counts are computed live, not "
                         "hardcoded)"))
    ap.add_argument("--n", type=int, default=None,
                    help="cap per-source item count (with --prepare-all) "
                         "or total items (with --load)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ok, msg = _require_datasets()

    if args.prepare_all:
        if not ok:
            sys.exit(f"ERROR: {msg}")
        merged: List[Dict] = []
        per_source: Dict[str, int] = {}
        for name in ("fever_symmetric", "vitaminc", "halueval", "truthfulqa"):
            try:
                items = LOADERS[name](n=args.n)
            except Exception as exc:
                print(f"  WARNING: {name} failed to load "
                      f"({type(exc).__name__}: {exc}) -- skipping it. "
                      f"The merged set below is missing this source; report "
                      f"that honestly rather than treating the merge as complete.")
                continue
            for it in items:
                it["source_dataset"] = name
            merged.extend(items)
            per_source[name] = len(items)
        if not merged:
            sys.exit("ERROR: no sources loaded successfully.")

        n_pos = sum(i["label"] for i in merged)
        payload = {
            "description": ("Merged real-world evaluation set: "
                            + ", ".join(f"{k} (n={v})" for k, v in per_source.items())),
            "provenance": "real_world_benchmark",
            "sources_included": per_source,
            "label_key": {"1": "hallucinated/refuted", "0": "factual/supported"},
            "items": merged,
        }
        out = args.out or str(_HERE / "datasets" / "real_world_merged.json")
        Path(out).write_text(json.dumps(payload, indent=2), "utf-8")
        print(f"\nMerged {len(merged)} items ({n_pos} hallucinated / "
              f"{len(merged) - n_pos} factual) from {len(per_source)} sources "
              f"-> {out}")
        for k, v in per_source.items():
            print(f"  {k:<16} {v}")
        return

    if args.list or not args.load:
        print("\nPublic benchmarks (require `pip install datasets` + network):\n")
        for k, v in SPECS.items():
            print(f"  {k:<12} {v['size']}")
            print(f"  {'':<12} {v['note']}\n")
        print("  Recommended: fever_symmetric (artifact-controlled diagnostic),")
        print("               then vitaminc (contrastive evidence, large scale)")
        print("  (its contrastive evidence defeats surface-overlap shortcuts)")
        print("\n  For a single merged set: python datasets_public.py --prepare-all\n")
        return

    if not ok:
        sys.exit(f"ERROR: {msg}")

    try:
        items = LOADERS[args.load](n=args.n)
    except Exception as exc:
        sys.exit(f"ERROR loading {args.load}: {type(exc).__name__}: {exc}\n"
                 f"(Network access to huggingface.co is required.)")

    payload = {
        "description": f"{args.load} subset loaded via datasets_public.py",
        "provenance": "real_world_benchmark",
        "source": SPECS[args.load]["hf_id"],
        "note": SPECS[args.load]["note"],
        "label_key": {"1": "hallucinated/refuted", "0": "factual/supported"},
        "items": items,
    }
    out = args.out or str(_HERE / "datasets" / f"{args.load}.json")
    Path(out).write_text(json.dumps(payload, indent=2), "utf-8")
    n_pos = sum(i["label"] for i in items)
    print(f"Saved {len(items)} items ({n_pos} hallucinated / "
          f"{len(items) - n_pos} factual) -> {out}")


if __name__ == "__main__":
    main()
