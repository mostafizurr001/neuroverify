# Literature check on the four proposed gaps — all four are closed

I proposed four "gaps" in `RESEARCH_NOTES.md` based on reading this codebase's
failures, not on a survey of current work. You asked to elaborate them. Before
building anything I searched the literature. **All four already exist as
published work, several at top venues, and several postdating my training
cutoff.**

Recording this plainly, because building on a false novelty claim would waste
months and fail at review.

---

## 3.1 Abstention-aware / selective prediction — CLOSED

Proposed as: "almost nobody reports risk–coverage curves for hallucination
detection."

**Wrong.** This is an active subfield with settled metrics and methods:

- **AURC / E-AURC** (area and *excess* area under the risk–coverage curve) are
  standard, tracing to Geifman et al. (2018/2019).
- **TCE** (Target Calibration Error) for abstention policies is in current use.
- *"Entropy Alone is Insufficient for Safe Selective Prediction in LLMs"* —
  reports AUROC/AUPRC *and* E-AURC/TCE, exactly the framing I proposed.
- *"Learning Conformal Abstention Policies for Adaptive Risk Management"*
  (arXiv 2502.06884) — RL + conformal prediction to learn abstention
  thresholds; reports AUROC, AUARC, coverage guarantees.
- *"Trusted Uncertainty in LLMs: Confidence Calibration and Risk-Controlled
  Refusal"* (arXiv 2509.01455) — unified framework, AURC ablations, conformal
  risk control.
- *"The Art of Abstention"* — a whole survey of abstention methods, benchmarks
  and metrics.

The specific angle I suggested (abstention keyed to *signal availability*) is a
minor variation on conformal/uncertainty-driven abstention, not a new axis.

## 3.2 Contamination-controlled evaluation — CLOSED

Proposed as: "most papers report a single number on a set the method was
developed against."

**Already published, at a top venue.**

- ***"The Illusion of Progress: Re-evaluating Hallucination Detection in LLMs"***
  — **EMNLP 2025 main conference**. Shows detection methods drop dramatically
  under human-aligned metrics versus ROUGE, with negative Δ% quantifying the
  overestimation. This is my proposed contribution, executed at scale.
- *"CapBencher: Give Your LLM Benchmark a Built-in Alarm for Test-Set
  Overfitting"* (arXiv 2505.18102).
- *"Quantifying the Effect of Test Set Contamination on Generative
  Evaluations"*, *"A Survey on Data Contamination for LLMs"* (2502.14425).

The dev→holdout collapse documented in this repo is a *textbook instance* of a
known phenomenon — useful as a teaching example, not a finding.

## 3.3 Evidence-construction artifacts ("refutation verbosity bias") — CLOSED

Proposed as: a possibly-unknown artifact, discovered via the inverted BM25.

**Known since 2019, with named datasets built to fix it.**

- **Schuster et al. (2019)** documented FEVER claim-only bias and released
  **Symmetric FEVER**, augmenting pairs so each claim/evidence appears with
  each label — precisely so surface cues yield random guessing.
- **VitaminC** (already in `datasets_public.py`) is the contrastive-evidence
  answer to this problem.
- **FEVEROUS** (arXiv 2106.05707) measured artifacts with normalized PMI
  *during annotation*, and reports a claim-only BERT baseline (0.58 vs 0.56
  majority) explicitly to bound the bias. They even name *Entity Substitution*
  and *Negation* mutations as the correlation source — the exact mutation type
  in my holdout set.
- A debiasing literature exists on top (Product-of-Experts, "Learning from
  others' mistakes", arXiv 2012.01300).

My BM25 inversion rediscovered, at n=14, a bias the field named seven years ago
and has been building datasets and debiasing losses against ever since.

## 3.4 Calibrated fusion under missing signals — CLOSED

Proposed as: "not well covered."

**Mature in multimodal ML, and now applied to this exact task.**

- **ProbEn** (arXiv 2104.02904) — probabilistic ensembling that handles missing
  modalities principledly; explicitly shows why naive averaging misbehaves when
  a signal is absent. That is the same failure my weight-redistribution
  addresses, solved better.
- *"Before Fusion, Ask What to Keep: Contextual Calibration of Multimodal
  Signals"* (arXiv 2606.02679) — calibration *before* fusion, evaluated under
  modality removal.
- Missing-aware mixture-of-experts, VCR (2605.18837), and a large
  missing-modality survey literature.
- ***"Temporal Multi-Signal Fusion for Token-Level Hallucination Detection"***
  — posted ~2 weeks ago; multi-signal fusion for token-level hallucination
  detection, treating hallucination as a temporally extended span.

---

## What this means

I generated four plausible-sounding directions by introspecting on one small
codebase. Every one dissolved on contact with the literature. That is the
expected outcome — the base rate for "idea generated without a literature
search turns out to be novel" is very low in a field this active, and I should
have said so before offering them rather than after.

**Do not treat any LLM-generated "novelty" list, including mine, as evidence of
novelty.** The only thing that establishes a gap is a systematic search:
Semantic Scholar / arXiv / ACL Anthology, forward-citation chasing from the
closest papers, and reading recent survey sections on limitations and future
work.

## What is actually left

Nothing in this repo is currently a research contribution. What it *is*:

1. **A correct, honest evaluation harness** — bootstrap CIs, McNemar tests,
   dev/holdout separation, explicit unavailable-baseline reporting. Genuinely
   good engineering. Not novel; this is how evaluation is supposed to be done.
2. **A worked teaching example** of measurement failure: fabricated metrics
   (v4) → honest metrics → overfitting exposure → a trivial baseline (BM25,
   AUROC 87.8) beating the elaborate method (53.1). That has real pedagogical
   value and none of it requires a novelty claim.

If you want to pursue research here, the honest sequence is:

1. Read *The Illusion of Progress* (EMNLP 2025) and the abstention survey end
   to end. They cover two of my four suggestions and will show you the live
   open problems as the authors themselves state them.
2. Evaluate on VitaminC / Symmetric FEVER at n ≥ 2000. Establish where a
   competent implementation actually lands against a DeBERTa-MNLI cross-encoder.
3. Only then look for a gap — grounded in what you find missing while reading,
   not in a brainstorm.

The infrastructure is worth keeping. The novelty claims were not real, and I
should not have presented them as openings without checking first.
