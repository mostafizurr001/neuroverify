# Publication protocol

This is the single canonical workflow for producing numbers you can defend at
review. It supersedes the ad-hoc runs in `MINIMAL_PAIRS_RESULTS.md` and
`RESEARCH_NOTES.md`, which are development history, not the publication path.

## The rule this protocol enforces

**Publication numbers come only from data tagged `"provenance":
"real_world_benchmark"`.** Every dataset file in this repo carries a
`provenance` field:

| Tag | Meaning | Publication-eligible? |
|---|---|---|
| `real_world_benchmark` | Loaded from FEVER/VitaminC/HaluEval/TruthfulQA via `datasets_public.py` | **Yes** |
| `hand_curated_dev_fixture` | `eval_claims.json`, `holdout_claims.json` — written by hand for iteration | No |
| `synthetic_diagnostic_only` | `make_minimal_pairs.py` output — templated, for probing one failure mode | No |

`ablation.py` **refuses to run** on anything else by default. `evaluate.py`
prints the provenance tag on every run so it's never ambiguous which class of
data produced a given number. This is enforced in code, not just stated in
prose — the tooling itself won't let a hand-curated or synthetic run pass as
a real-world result without an explicit `--allow-any-data` override that also
prints a warning into the output.

Why this matters concretely: a synthetic dataset I generated earlier had a
clause-order bug that let a zero-ML positional rule score 81.4% by itself,
which inflated a transformer baseline to a suspicious 100.0 AUROC with a
zero-width confidence interval. That failure mode is why hand-curated and
synthetic data are permanently excluded from the publication path, not just
flagged after the fact.

## Baseline suite (`baselines.py`) — what's in it and why

| Baseline | What it is | Why included |
|---|---|---|
| Random, MajorityClass | Chance floors | Sanity anchors |
| LexicalOverlap, TFIDFCosine | Surface similarity | Cheapest real methods |
| BM25 | Best-sentence term coverage | Standard IR baseline; also doubles as an artifact detector (its score collapsing after a dataset fix is itself diagnostic) |
| LogisticSurface | Supervised, interpretable features, out-of-fold CV | Fair supervised reference |
| **GradientBoostedSurface** | HistGradientBoostingClassifier, same features | Isolates model capacity from feature choice — same features, non-linear model |
| **NLITransformer** | Cross-encoder NLI, default `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MNLI+FEVER-NLI+ANLI, not plain MNLI) | The standard strong method for this exact task; `evidence_nli.py`'s rules are a lightweight stand-in for this |
| **SemanticEntropy** | Kuhn/Gal/Farquhar (ICLR 2023, *Nature* 2024): sample generations, cluster by bidirectional NLI entailment, entropy over clusters | Current standard uncertainty-based detector; requires a real LLM backend, refuses to fall back to a lexical proxy that would misrepresent what's measured |
| **LLMJudge** | Direct prompted verdict from a real LLM API | Most widely deployed practical baseline (G-Eval/ChainPoll/FEVER-workshop style); requires a real backend, no rule-based stand-in |
| SelfCheckNGram | Manakul et al. 2023 n-gram variant | Established sampling-based baseline |
| `_PositionHeuristic`, `_HypothesisOnly` | Zero-ML positional rule; claim-only supervised classifier (Poliak 2018 / Gururangan 2018) | **Diagnostics, not competitors.** Run automatically on every dataset to catch label leakage before trusting any other number. If either scores well above chance, stop and fix the dataset before reporting anything else. |

Every baseline reports **UNAVAILABLE with a specific reason** when its
dependency (transformers/torch, an LLM backend, a sampler) is missing — never
a silent skip, never a substituted estimate. `evaluate.py` prints unavailable
baselines in the report rather than dropping them.

**Small-n guard on supervised baselines.** `LogisticSurface`,
`GradientBoostedSurface`, and `_HypothesisOnly` all require at least
`MIN_ITEMS_FOR_SUPERVISED_CV` (40) examples. This was added after a concrete
failure: on a 14-item fixture, `_HypothesisOnly`'s TF-IDF vectorizer produced
56 features against only 11 training rows per fold — a severe p≫n regime —
and returned a misleadingly exact 0.0 accuracy/AUROC/F1 from pure overfitting
instability, not from any real claim-only signal. Below the threshold these
baselines now report why they can't run rather than emitting a confident-
looking number that is actually noise. This is the same reasoning behind
excluding n=14 from publication entirely: small samples don't just widen
confidence intervals, they can make otherwise-correct code produce numbers
that look decisive and aren't.

## Ablation study (`ablation.py`)

For each fusion signal available on the current backend (`nli`, `kb`,
`graph`, and `consistency`/`token_uncert` when a real LLM is configured):

- **Leave-one-out**: full system minus that signal. Large negative delta =
  load-bearing signal.
- **Single-signal-only**: that signal alone, no fusion. Establishes whether
  fusion is adding anything over the best individual signal.

Both are reported with bootstrap 95% CIs and a paired McNemar test against
the full system — the identical statistical machinery `evaluate.py` uses for
baseline comparisons, so ablation numbers and baseline numbers are directly
comparable in the same table.

## Full run sequence

```bash
# 1. Install what's needed
pip install transformers torch datasets scikit-learn rank_bm25

# 2. Get real-world data (network required; blocked in some sandboxes —
#    verify you actually got data, don't assume)
python datasets_public.py --load fever_symmetric --out datasets/fsym.json
python datasets_public.py --load vitaminc --n 2000 --out datasets/vitc.json
python datasets_public.py --prepare-all --n 1000   # merges all four sources

# 3. Baselines + your method, with CIs and significance tests
python evaluate.py --dataset datasets/fsym.json --bootstrap 10000
python evaluate.py --dataset datasets/vitc.json --bootstrap 10000

# 4. Ablation study (refuses non-real-world data automatically)
python ablation.py --dataset datasets/fsym.json --bootstrap 10000
python ablation.py --dataset datasets/vitc.json --bootstrap 10000

# 5. If you have an LLM backend configured (.env with an API key), the
#    LLM-only baselines and signals activate automatically -- re-run step 3
#    and 4 after adding a key to get SemanticEntropy, LLMJudge, and the
#    consistency/token_uncert ablation arms.
```

## What "analytical, not hardcoded" means in this codebase

Every number that appears in a report is computed at run time from
predictions vs. ground-truth labels, via the metric functions in
`benchmark.py` (`accuracy`, `precision_recall_f1`, `auroc`, `auprc`, `mcc`,
`ece`) and the bootstrap/McNemar functions in `evaluate.py`. No file in this
repo contains a metric value written as a literal expected result and then
presented as measured — check this yourself:

```bash
grep -rn "expected.*accuracy\|expected.*auroc" *.py nv_build/*.py
```

should return nothing. Development-history documents (`RESEARCH_NOTES.md`,
`MINIMAL_PAIRS_RESULTS.md`, `NCGD_ASSESSMENT.md`, `LITERATURE_CHECK.md`)
contain numbers from **past runs of this same code**, reported for
provenance and reproducibility, not asserted in advance. None of them are the
publication numbers — this document's Step 3–4 output is.

## What I could not do from this sandbox

`huggingface.co` is unreachable here, so `NLITransformer`, `SemanticEntropy`,
and the `datasets_public.py` loaders cannot fetch weights or data in this
environment. Everything above is implemented and unit-tested against the
tagged fixtures with `--allow-any-data`, but **the actual publication numbers
have to come from your machine**, where network access works. Run the
sequence above and report exactly what you get — including if a baseline
beats NeuroVerify, which on current evidence (rule-based NLI: 69–70 AUROC on
a controlled synthetic diagnostic, chance-level on n=14 real holdout data) is
a live possibility, not a hypothetical one.
