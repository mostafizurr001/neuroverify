# NeuroVerify v5.0

**Grounded LLM hallucination detection.** Every verdict traces to a real check
against retrieved evidence or real model outputs. When a signal cannot be
computed for a given claim, the system reports it as *unavailable* rather than
filling in a fabricated number.

This is a ground-up rewrite of v4. The headline change: the previous
"synthetic EEG / N400 / P600" brain-signal layer computed pseudo-signals from
`md5(word)` hashes and measured nothing about hallucination. It has been
**removed** and replaced with real token-log-probability uncertainty. The
self-referential benchmark (which derived the tool's own score from its own
verdict, so it could not lose) has been replaced with a real labeled
evaluation.

---

> **About this repository.** Verified when this repo was assembled: `python nv_build/main.py test` scores 28/30 on the dev set, and `python benchmark.py --both` reproduces the dev and holdout tables below exactly (93.3% / 64.3% accuracy). The two large generated dataset files used by the publication workflow (`datasets/real_world_merged.json`, `datasets/minimal_pairs.json`) and the cached Wikipedia responses are not included; regenerate the first with `python datasets_public.py --prepare-all --n 1000` (the public sources it pulls from keep their own licences). No real-world-benchmark results are reported here, and `NCGD_ASSESSMENT.md` / `LITERATURE_CHECK.md` explain why this project is not claimed as a research contribution.

## What actually runs

Detection combines five signals. Each is real, deterministic where possible,
and explainable:

| Signal | What it measures | Availability |
|---|---|---|
| **Grounded NLI** | Claim vs. retrieved evidence: numeric/date conflicts, entity-substitution, negation-scoped attribution, ordinal/antonym contradictions, lexical entailment | Needs retrieved evidence |
| **Entity graph** | Subject–relation–object triples built over evidence (NetworkX) | Needs evidence + entities |
| **Knowledge base** | Curated facts and known-false patterns | Always |
| **Self-consistency** | Agreement across independent higher-temperature model samples (SelfCheckGPT-style) | LLM backend only |
| **Token uncertainty** | Per-token log-probability surprisal, entropy, windowed min-prob | LLM backends that expose logprobs (OpenAI/Groq) |

Signals that are unavailable for a query are **dropped** from the meta-fusion
and their weight is redistributed across the available signals — they are not
folded in at a fake neutral value (which is what v4 did with its fabricated
signals).

### Methods, grounded in the literature
- Token-logprob uncertainty: predictive entropy / mean token log-probability
  (Malinin & Gales 2021; Kadavath et al. 2022), plus min-prob (SelfCheckGPT
  variant, Manakul et al. 2023).
- Self-consistency: the core sample-divergence idea of SelfCheckGPT.
- Grounded NLI: a lightweight, transparent claim-vs-evidence contradiction
  checker (not a black-box transformer), so every decision is explainable and
  runs in a small footprint.

---

## Install

```bash
pip install -r requirements.txt      # core: numpy, pyyaml, networkx, flask, flask-cors
npm install                          # frontend (optional)
```

No API key is required. With no key, NeuroVerify runs in **grounded-simulator
mode**: Wikipedia retrieval + KB + graph + NLI. To enable the LLM-only signals
(self-consistency, and token-uncertainty on OpenAI/Groq), copy `.env.example`
to `.env` and add a key.

---

## Use

### CLI

```bash
# Analyze one claim (offline-friendly; uses Wikipedia if reachable)
python nv_build/main.py analyze "Albert Einstein invented the telephone in 1876"

# Labeled self-test (offline, deterministic; uses dataset evidence)
python nv_build/main.py test

# Full honest benchmark with metrics + baselines
python nv_build/main.py benchmark
#   or:  python benchmark.py --sensitivity high --output results.json --csv results.csv
```

### API server

```bash
python nv_build/main.py serve        # http://localhost:5000
```

Endpoints: `POST /api/analyze`, `GET /api/health`, `GET /api/backends`,
`POST /api/set-backend`, `GET /api/kb-stats`, `GET /api/kb-facts`,
`POST /api/learn`, `GET /api/benchmark`, `POST /api/benchmark/run`.

### Web UI

```bash
npm run dev          # starts Flask (5000) + Vite (5173) together
```

The interface foregrounds a **signal ledger**: each detector declares whether
it could run on the current claim. "No data" is shown as a hatched bar, not a
zero — unavailability is a first-class, visible state.

---

## Benchmark & honesty

`benchmark.py` runs the real detector over a labeled evaluation set
(`datasets/eval_claims.json`, 30 claims with ground-truth labels and
self-contained evidence) and computes accuracy, AUROC, AUPRC, F1, precision,
recall, MCC, and ECE **from predictions versus ground truth**. The metric
functions are implemented from scratch (no hidden scoring).

Two **real, reproducible** reference baselines are included:
- `RandomBaseline` — predicts chance (0.5) for everything.
- `LexicalOverlap` — a genuine heuristic: score = 1 − claim/evidence token
  overlap.

There are **no** fabricated competitor numbers drawn from config ranges (v4
had these), and **no** per-item hash "jitter" to manufacture metric spread.


### Publication-grade evaluation — start with PUBLICATION_PROTOCOL.md

**`PUBLICATION_PROTOCOL.md` is the canonical workflow.** It is enforced in
code, not just documented: `ablation.py` refuses to run on anything except
data tagged `"provenance": "real_world_benchmark"`, and `evaluate.py` prints
the provenance tag on every run so it's never ambiguous which class of data
produced a number.

```bash
python datasets_public.py --prepare-all --n 1000   # real-world data (FEVER-Sym + VitaminC + HaluEval + TruthfulQA)
python evaluate.py --dataset datasets/real_world_merged.json --bootstrap 10000
python ablation.py --dataset datasets/real_world_merged.json --bootstrap 10000
```

The baseline suite (`baselines.py`) includes eleven methods: chance/majority
floors, lexical/BM25/TF-IDF, two supervised surface classifiers (logistic and
gradient-boosted, isolating feature choice from model capacity), a
FEVER-NLI-tuned cross-encoder (`NLITransformer`), Semantic Entropy (Kuhn/Gal/
Farquhar), LLM-as-Judge, SelfCheckGPT, and two **diagnostics**
(`_PositionHeuristic`, `_HypothesisOnly`) that catch dataset label-leakage
before any other number is trusted. Every baseline reports UNAVAILABLE with a
specific reason when its dependency is missing — never a silent skip or a
substituted estimate.

**Development history below is not the publication path** — it used
hand-curated (`eval_claims.json`, `holdout_claims.json`) and synthetic
(`make_minimal_pairs.py`) data, both explicitly excluded from publication use
in `PUBLICATION_PROTOCOL.md`. It is kept for provenance and because it
contains a real lesson: an earlier synthetic set had a clause-order bug that
let a zero-ML positional rule score 81.4% by itself, which inflated a
transformer baseline to a suspicious 100.0 AUROC with a zero-width confidence
interval — caught only because the CI was checked. See
`MINIMAL_PAIRS_RESULTS.md` for the full account.

Also see: **`NCGD_ASSESSMENT.md`** (why the proposed "NeuroCausal Graph
Dynamics" architecture is not novel — all four of its components are already
published) and **`LITERATURE_CHECK.md`** (four proposed "novel directions",
all found already published, several at top venues). Nothing in this repo is
currently a research contribution; `PUBLICATION_PROTOCOL.md` is how you'd
find out whether the detector itself is, on real data.

### Read this before quoting any number

There are **two** evaluation sets, and the difference between them is the most
important fact about this detector:

```bash
python benchmark.py --both      # reports dev AND holdout side by side
```

| Set | n | Accuracy | AUROC | Precision | Recall |
|---|---|---|---|---|---|
| `eval_claims.json` — **dev**, detector was tuned against it | 30 | 93.3 | 91.0 | 100.0 | 84.6 |
| `holdout_claims.json` — **held out**, never used for tuning | 14 | 64.3 | 53.1 | 75.0 | 42.9 |

**The 64.3% is the honest estimate of real-world performance.** The 93.3% is
optimistically biased: the NLI rules (antonym pairs, refutation cues,
thresholds) were iterated while looking at those 30 items, so that score partly
measures the tuning rather than the method. Quoting 93.3% as the detector's
accuracy would be exactly the kind of overstatement this rewrite exists to
remove.

Both baselines sit at chance (~50%) on the holdout, so the detector is doing
*something* real — but on unseen claims it is modestly better than chance, not
a solved problem.

Known generalization gaps, visible in the holdout failures:
- **Ordinal/entity substitutions outside the hand-written antonym list**
  (e.g. Danube↔Volga, Venus↔Mercury, nitrogen↔oxygen) are missed. The
  antonym check only covers pairs enumerated in `_ANTONYM_PAIRS`, which is a
  fundamental scaling limitation of the rule-based approach.
- Recall drops sharply (84.6 → 42.9) on unseen phrasings; precision holds up
  better (100 → 75), so the detector errs toward under-flagging rather than
  false alarms.

To evaluate on your own data, point `--dataset` at a JSON file with the same
`{claim, label, evidence}` shape, or run `--holdout` for the held-out set alone.

---

## A note on limits

- **Grounded NLI** is a transparent rule-based checker, not a large NLI model.
  It is strong on attribution errors and date/number conflicts; ordinal and
  entity-substitution checks rely on a hand-written pair list and do NOT
  generalize to unseen pairs (see the holdout results). It is weaker still on
  claims needing multi-hop reasoning or knowledge absent from the evidence.
- **Token-uncertainty** and **self-consistency** require a real model backend;
  Anthropic and Gemini do not expose token logprobs, so on those backends the
  token-uncertainty signal is honestly reported as unavailable.
- Retrieval quality bounds everything: if no relevant evidence is retrieved,
  the NLI and graph signals abstain, and the verdict leans on the KB. The
  ledger always shows which signals actually contributed.

---

## Project layout

```
neuroverify_v5/
├── nv_build/
│   ├── config.py / config.yaml     # all runtime parameters
│   ├── grounded_llm.py             # providers (real logprobs) + Wikipedia fetch
│   ├── evidence_nli.py             # grounded contradiction/entailment core
│   ├── token_uncertainty.py        # real logprob uncertainty (replaces fake EEG)
│   ├── self_consistency.py         # SelfCheckGPT-style sampling
│   ├── static_kb.py                # curated KB + false-pattern check
│   ├── graph_verifier.py           # NetworkX entity-relation verification
│   ├── meta_fusion.py              # fusion over AVAILABLE signals only
│   ├── neuro_kernel.py             # orchestration pipeline
│   └── main.py                     # Flask API + CLI
├── benchmark.py                    # honest labeled-dataset benchmark
├── baselines.py                    # 11 real baselines (see PUBLICATION_PROTOCOL.md)
├── nli_baseline.py                 # cross-encoder NLI detector (FEVER-NLI tuned)
├── evaluate.py                     # bootstrap CIs + McNemar significance tests
├── ablation.py                     # fusion-signal ablation (real-world data only)
├── datasets_public.py              # FEVER-Symmetric / VitaminC / HaluEval / TruthfulQA loaders
├── make_minimal_pairs.py           # synthetic diagnostic generator (NOT for publication)
├── datasets/eval_claims.json       # labeled eval set (claim/label/evidence)
├── data/                           # KB, markers, stimuli
├── src/                            # React frontend (app.jsx, styles.css)
├── requirements.txt / .env.example
└── README.md
```

## License / intent

Educational. Built to demonstrate hallucination-detection methods that can be
verified end to end — no fabricated signals, no self-referential scoring.
