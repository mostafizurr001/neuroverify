"""
main.py -- NeuroVerify v5.0
Flask REST API + argparse CLI.

Commands
--------
  python main.py serve              # start Flask server
  python main.py analyze "text"     # one-shot CLI analysis
  python main.py test               # run built-in self-tests
  python main.py benchmark          # run the honest labeled-dataset benchmark

API Endpoints (contract preserved from v4 so the existing frontend works)
-------------
  POST /api/analyze        analyze text for hallucinations
  GET  /api/health         server status (api == "neuroverify-unified")
  GET  /api/backends       list LLM providers + connection status
  POST /api/set-backend    switch LLM provider at runtime
  GET  /api/kb-stats       knowledge-base statistics
  GET  /api/kb-facts       KB sample + feature summary
  POST /api/learn          add a fact / false-pattern at runtime
  GET  /api/benchmark      benchmark endpoint info
  POST /api/benchmark/run  run the honest benchmark
  GET  /                   root info
"""
from __future__ import annotations

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import traceback
from pathlib import Path
from typing import Optional

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

# Load .env if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv(_HERE.parent / ".env")
except ImportError:
    pass

from config import get_config, NeuroVerifyConfig
from grounded_llm import MultiProviderLLM, WikipediaAutoFetcher
from neuro_kernel import NeuroVerifyKernel
from static_kb import StaticKB

try:
    from flask import Flask, jsonify, request
    from flask_cors import CORS
    _FLASK = True
except ImportError:
    _FLASK = False


# =============================================================================
# Flask application factory
# =============================================================================

def create_app(cfg: NeuroVerifyConfig) -> "Flask":
    assert _FLASK, "Flask not installed -- pip install flask flask-cors"

    app = Flask(__name__)
    CORS(app, origins=list(cfg.app.cors_origins))

    _kernel: list = []

    def kernel() -> NeuroVerifyKernel:
        if not _kernel:
            _kernel.append(NeuroVerifyKernel(cfg))
        return _kernel[0]

    # -- POST /api/analyze -----------------------------------------------------
    @app.route("/api/analyze", methods=["POST"])
    def analyze():
        try:
            data = request.get_json(force=True) or {}
            query = (data.get("query") or data.get("text") or "").strip()
            if not query:
                return jsonify({"error": "Missing 'text' or 'query' field"}), 400

            sensitivity = str(data.get("sensitivity", "balanced"))
            inject_false = bool(data.get("demo_inject_false", False))
            mode = str(data.get("mode", "generate"))
            pref_be = data.get("preferred_backend")

            k = kernel()
            if pref_be and pref_be != k.llm.backend:
                k.llm.reload(pref_be)

            result = k.process(query, sensitivity, inject_false, mode)
            return jsonify(result)
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"error": str(exc)}), 500

    # -- GET /api/health -------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def health():
        k = kernel()
        try:
            model = str(cfg.provider(k.llm.backend).model)
        except Exception:
            model = "built-in"
        return jsonify({
            "status":            "ok",
            "version":           str(cfg.version),
            "api":               "neuroverify-unified",  # frontend checks this
            "backend":           k.llm.backend,
            "model":             model,
            "api_connected":     k.llm.api_available,
            "logprobs_available": k.llm.supports_logprobs,
            "preferred_backend": MultiProviderLLM._preferred,
            "wiki_cache_size":   WikipediaAutoFetcher.cache_size(),
            "modules": [
                "wikipedia_auto", "evidence_nli", "graph_verifier",
                "meta_fusion", "token_uncertainty", "self_consistency",
                "static_kb",
            ],
            "fusion_method":     str(cfg.fusion.method),
        })

    # -- GET /api/backends -----------------------------------------------------
    @app.route("/api/backends", methods=["GET"])
    def backends():
        k = kernel()
        return jsonify({
            "available": MultiProviderLLM.list_backends(cfg),
            "current":   k.llm.backend,
            "preferred": MultiProviderLLM._preferred,
        })

    # -- POST /api/set-backend -------------------------------------------------
    @app.route("/api/set-backend", methods=["POST"])
    def set_backend():
        try:
            data = request.get_json(force=True) or {}
            be_id = str(data.get("backend", "")).strip().lower()
            result = MultiProviderLLM.switch_backend(be_id, cfg)
            if not result["ok"]:
                return jsonify({"error": result.get("error", "invalid")}), 400
            k = kernel()
            new_be = k.llm.reload(MultiProviderLLM._preferred)
            try:
                model = str(cfg.provider(new_be).model)
                label = str(cfg.provider(new_be).label)
            except Exception:
                model = "built-in"
                label = new_be
            return jsonify({"status": "ok", "backend": new_be,
                            "model": model, "label": label})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    # -- GET /api/kb-stats -----------------------------------------------------
    @app.route("/api/kb-stats", methods=["GET"])
    def kb_stats():
        kb = cfg.knowledge_base
        mkr = cfg.markers
        return jsonify({
            "total_facts":       len(kb) if isinstance(kb, list) else 0,
            "false_patterns":    len(mkr.get("false_patterns", [])) if isinstance(mkr, dict) else 0,
            "wiki_cache":        WikipediaAutoFetcher.cache_size(),
            "wikipedia_primary": True,
            "graph_verifier":    True,
            "fusion_method":     str(cfg.fusion.method),
        })

    # -- GET /api/kb-facts -----------------------------------------------------
    @app.route("/api/kb-facts", methods=["GET"])
    def kb_facts():
        kb = cfg.knowledge_base
        mkr = cfg.markers
        sample = [e.get("text", "") for e in (kb[:8] if isinstance(kb, list) else [])]
        return jsonify({
            "total_facts":    len(kb) if isinstance(kb, list) else 0,
            "false_patterns": len(mkr.get("false_patterns", [])) if isinstance(mkr, dict) else 0,
            "wiki_cache":     WikipediaAutoFetcher.cache_size(),
            "sample":         sample,
            "note":           "Wikipedia auto-fetched per query -- unlimited topics",
            "graph":          "NetworkX graph built per query from Wikipedia context",
            "fusion":         str(cfg.fusion.method),
        })

    # -- POST /api/learn ------------------------------------------------------
    @app.route("/api/learn", methods=["POST"])
    def learn():
        try:
            import json as _json
            data = request.get_json(force=True) or {}
            text = str(data.get("text", "")).strip()
            if not text:
                return jsonify({"error": "Missing 'text' field"}), 400
            keywords = [str(k).strip().lower()
                        for k in data.get("keywords", []) if str(k).strip()]
            category = str(data.get("category", "user_added"))
            false_strs = [str(f).strip() for f in data.get("false", []) if str(f).strip()]

            kb_path = (Path(_HERE).parent / "data" / "knowledge_base.json").resolve()
            try:
                kb_list = _json.loads(kb_path.read_text("utf-8")) if kb_path.exists() else []
            except Exception:
                kb_list = []

            existing_texts = [str(e.get("text", "")).lower() for e in kb_list]
            if text.lower() in existing_texts:
                return jsonify({"status": "duplicate", "total_facts": len(kb_list)})

            entry = {"text": text, "keywords": keywords, "category": category, "is_false": False}
            kb_list.append(entry)
            kb_path.write_text(_json.dumps(kb_list, indent=2, ensure_ascii=False), "utf-8")

            if false_strs and keywords:
                mk_path = (Path(_HERE).parent / "data" / "hallucination_markers.json").resolve()
                try:
                    mk_data = _json.loads(mk_path.read_text("utf-8")) if mk_path.exists() else {}
                except Exception:
                    mk_data = {}
                mk_data.setdefault("false_patterns", [])
                for fs in false_strs:
                    mk_data["false_patterns"].append({
                        "keywords": keywords, "text": fs, "category": category,
                    })
                mk_path.write_text(_json.dumps(mk_data, indent=2, ensure_ascii=False), "utf-8")

            from config import reload_config
            reload_config()

            return jsonify({"status": "added", "total_facts": len(kb_list), "entry": entry})
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"error": str(exc)}), 500

    # -- GET /api/benchmark ----------------------------------------------------
    @app.route("/api/benchmark", methods=["GET"])
    def benchmark_info():
        return jsonify({
            "endpoint":   "/api/benchmark/run",
            "method":     "POST",
            "parameters": {"n_samples": "int (optional, default all)",
                           "sensitivity": "str (low|balanced|high)",
                           "live": "bool (default false -- use dataset evidence)"},
            "description": ("Runs the REAL detector over the labeled eval set and "
                            "computes real accuracy/AUROC/F1/etc. vs ground truth. "
                            "Includes real reproducible baselines (Random, "
                            "LexicalOverlap) -- no fabricated competitor numbers."),
        })

    # -- POST /api/benchmark/run -----------------------------------------------
    @app.route("/api/benchmark/run", methods=["POST"])
    def benchmark_run():
        try:
            data = request.get_json(force=True) or {}
            sensitivity = str(data.get("sensitivity", "balanced"))
            live = bool(data.get("live", False))
            n_samples = data.get("n_samples")

            import importlib.util
            bm_path = Path(_HERE).parent / "benchmark.py"
            spec = importlib.util.spec_from_file_location("benchmark", bm_path)
            bm_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(bm_mod)

            ds_path = Path(_HERE).parent / "datasets" / "eval_claims.json"
            ds = json.loads(ds_path.read_text("utf-8"))
            items = ds["items"] if isinstance(ds, dict) else ds
            if n_samples:
                items = items[:int(n_samples)]

            report = bm_mod.run_benchmark(cfg, items, sensitivity=sensitivity,
                                          live=live, include_baselines=True)
            return jsonify(report)
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"error": str(exc)}), 500

    @app.route("/", methods=["GET"])
    def index():
        return jsonify({"name": "NeuroVerify", "version": str(cfg.version),
                        "status": "running", "docs": "/api/health"})

    return app


# =============================================================================
# CLI commands
# =============================================================================

def cmd_serve(args, cfg: NeuroVerifyConfig) -> None:
    if not _FLASK:
        sys.exit("Flask not installed -- pip install flask flask-cors")
    app = create_app(cfg)
    host = str(cfg.app.host)
    port = int(cfg.app.port)
    print(f"\n{'=' * 60}")
    print(f"  NeuroVerify v{cfg.version}  --  API Server")
    print(f"  http://{host}:{port}/api/health")
    print(f"  Fusion method : {cfg.fusion.method}")
    print(f"{'=' * 60}\n")
    app.run(host=host, port=port, debug=bool(cfg.app.debug))


def cmd_analyze(args, cfg: NeuroVerifyConfig) -> None:
    query = " ".join(args.text)
    print(f"\nAnalyzing: '{query}'\n" + "-" * 60)

    k = NeuroVerifyKernel(cfg)
    result = k.process(
        query, sensitivity=args.sensitivity,
        inject_false=getattr(args, "inject_false", False), mode=args.mode,
    )

    verdict = "HALLUCINATED" if result["is_hallucinated"] else "FACTUAL"
    score = result["detection"]["overall"]["hal_score"]
    wiki = result["wikipedia"]
    graph = result["graph"]
    fusion = result["detection"]["fusion"]
    nli = result["nli"]["primary"]

    print(f"\n  Verdict   : {verdict}")
    print(f"  Score     : {score:.1f}%  |  sensitivity={args.sensitivity}")
    print(f"\n  NLI       : {nli['stance']}  (conf={nli['confidence']})")
    print(f"    {nli['rationale']}")
    print(f"\n  Wikipedia [{wiki.get('article_count', 0)} articles]  "
          f"{wiki.get('articles_found', [])}")
    print(f"\n  Graph  [{graph.get('node_count', 0)} nodes / "
          f"{graph.get('edge_count', 0)} edges]")
    print(f"    {graph.get('explanation', '')}")
    print(f"\n  Token uncertainty : {result['token_uncertainty']['source']}"
          + (f" (score={result['token_uncertainty']['score']})"
             if result['token_uncertainty']['available'] else ""))
    print(f"  Self-consistency  : {result['self_consistency']['source']}")
    print(f"\n  Meta-Fusion ({fusion.get('method', '?')})")
    print(f"    dominant={fusion.get('dominant_signal', '?')}")
    print(f"    available={result['signals_available']}")
    print(f"    {fusion.get('explanation', '')}")
    print(f"\n  Response  : {result['response'][:300]}")
    print(f"\n  Time      : {result['processing_time_ms']:.0f} ms")
    print("-" * 60)

    if getattr(args, "json_out", False):
        print("\nFull JSON:\n" + json.dumps(result, indent=2, default=str))


def cmd_test(args, cfg: NeuroVerifyConfig) -> None:
    """Built-in self-test over the labeled eval dataset (offline evidence)."""
    ds_path = _HERE.parent / "datasets" / "eval_claims.json"
    ds = json.loads(ds_path.read_text("utf-8"))
    items = ds["items"] if isinstance(ds, dict) else ds
    cases = items[:args.n] if getattr(args, "n", None) else items

    # Use the offline detector so the self-test is deterministic and needs no
    # network -- it exercises NLI + KB + graph + fusion on dataset evidence.
    import importlib.util
    bm_path = _HERE.parent / "benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark", bm_path)
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)

    detector = bm.OfflineDetector(cfg, sensitivity="balanced", live=False)
    correct = 0
    print(f"\nRunning {len(cases)} labeled test case(s) [offline evidence]...\n")
    for i, it in enumerate(cases):
        score, pred, info = detector.predict(it["claim"], it["evidence"])
        gold = int(it["label"])
        ok = pred == gold
        correct += int(ok)
        icon = "ok" if ok else "XX"
        verdict = "hallucinated" if pred else "factual"
        gold_s = "hallucinated" if gold else "factual"
        print(f"  {icon} [{it.get('id', i + 1)}] {it['claim'][:54]:<54}")
        print(f"       gold={gold_s:<13} got={verdict:<13} "
              f"score={score * 100:.0f}%  nli={info['nli']}\n")

    total = len(cases)
    print(f"Accuracy: {correct}/{total}  ({100 * correct // max(total, 1)}%)")
    print("Run 'python benchmark.py' for full metrics (AUROC/F1/precision/...).")


def cmd_benchmark(args, cfg: NeuroVerifyConfig) -> None:
    import importlib.util
    bm_path = _HERE.parent / "benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark", bm_path)
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)

    ds_path = _HERE.parent / "datasets" / "eval_claims.json"
    ds = json.loads(ds_path.read_text("utf-8"))
    items = ds["items"] if isinstance(ds, dict) else ds
    if getattr(args, "n", None):
        items = items[:args.n]
    report = bm.run_benchmark(cfg, items, sensitivity=args.sensitivity,
                              live=getattr(args, "live", False))
    bm.print_table(report)


# =============================================================================
# Entry point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="neuroverify",
        description="NeuroVerify v5.0 -- LLM Hallucination Detection (real signals)",
    )
    parser.add_argument("--config", default=None,
                        help="Path to config.yaml (default: nv_build/config.yaml)")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("serve", help="Start Flask API server")

    ap = sub.add_parser("analyze", help="Analyze a claim from CLI")
    ap.add_argument("text", nargs="+")
    ap.add_argument("--sensitivity", default="balanced",
                    choices=["low", "balanced", "high"])
    ap.add_argument("--mode", default="verify_claim",
                    choices=["generate", "verify_claim"])
    ap.add_argument("--inject-false", dest="inject_false", action="store_true")
    ap.add_argument("--json", dest="json_out", action="store_true")

    tp = sub.add_parser("test", help="Run labeled self-tests (offline)")
    tp.add_argument("--n", type=int, default=None)

    bp = sub.add_parser("benchmark", help="Run the honest benchmark")
    bp.add_argument("--sensitivity", default="balanced",
                    choices=["low", "balanced", "high"])
    bp.add_argument("--live", action="store_true")
    bp.add_argument("--n", type=int, default=None)

    args = parser.parse_args()
    cfg = get_config(args.config)

    dispatch = {"serve": cmd_serve, "analyze": cmd_analyze,
                "test": cmd_test, "benchmark": cmd_benchmark}
    dispatch[args.command](args, cfg)


if __name__ == "__main__":
    main()
