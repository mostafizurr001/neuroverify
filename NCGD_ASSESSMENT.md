# Assessment of the "NeuroCausal Graph Dynamics" (NCGD) proposal

You asked me to read the NCGD document and produce updated, publishable files.
I checked its claims against the literature before writing any code. This is
what I found.

**Every one of NCGD's four "key innovations" is already published**, and the
fourth was published roughly two years ago. Building it would not produce a
publishable contribution; it would reproduce four existing papers and combine
them in a way the field has already connected.

---

## 1. The four "innovations", checked

| NCGD claim | Prior work |
|---|---|
| **#1 Causal-Temporal Attention Graph** — "dynamic graph per layer using real activations + attention... gradient-guided counterfactuals... edge causal importance" | **CausalGaze** (arXiv 2604.11087): "models LLMs' internal states as **dynamic causal graphs** and employs **counterfactual interventions** to disentangle causal reasoning paths." Reports +5.2% AUROC on TruthfulQA. This is #1, essentially verbatim. |
| **#2 Semantic Flow Dynamics** — "hidden state evolution as flow... curvature, divergence, bottleneck scores" | **LSD / "The Geometry of Truth"** (arXiv 2510.04933): layer-wise geometric trajectories of hidden states, semantic drift across depth, F1 0.92 / AUROC 0.96, 5–20× faster than sampling. Also **TOHA** (arXiv 2504.10063): topological divergence on attention graphs via zigzag persistence. |
| **#3 Neuro-inspired ERP proxy** | This is the **synthetic-EEG idea that was removed from v4** because it measured nothing. Re-adding it as a "learned modulator" does not fix the underlying problem: there is no ground-truth N400/P600 signal to train against, so the module would learn whatever the fusion loss pushes it to learn and the neuro framing would be decorative. |
| **#4 Meta-Causal Fusion** — "GNN on aggregated graph features" | **HaluGNN** (Expert Systems with Applications): "models the hidden states and attention maps as weighted directed graphs, and trains a GNN-based classifier." |
| **Ricci curvature on attention graphs** (part of #2) | **"The Geometry of Attention: Ricci Curvature and Transformers"** (OpenReview 2024): attention maps as weighted graphs, Ollivier-Ricci curvature analysis. Curvature-as-bottleneck is standard since Topping et al.'s over-squashing work. |

The document's own defence — *"no single paper does all four at this depth"* —
does not survive contact with the sources. CausalGaze's related-work section
**already cites HaluGNN**, i.e. the causal-graph and GNN-classifier lines are
already connected in print. Combining published components is not novelty
unless the combination itself yields a demonstrated, measured gain, and the
document provides none.

## 2. The document repeats v4's central failure

The reason v4 had to be rebuilt was **claiming performance it never measured**.
NCGD does the same thing, in more sophisticated language:

- *"Expected Superiority: Higher accuracy on subtle logical/relational
  hallucinations. Better generalization across models/tasks."* — asserted before
  any code runs. This is precisely how v4 arrived at its fabricated 85% AUROC.
- *"Why Novel & Publishable"* — a novelty claim with no literature search behind
  it. Section 1 above is what a search returns.
- *"This will make NeuroVerify truly state-of-the-art and publishable."* — a
  conclusion stated before the experiment.

The supplied `ncgd_detector.py` is **not an implementation**. `build_causal_graph`
is a comment followed by `return G`. `detect` is `pass`. There is nothing to
evaluate.

## 3. The gap table is not measured

The document's comparison table asserts NeuroVerify "lags in leveraging the
rich internal computation graph." The *measured* situation, from `evaluate.py`
in this repo:

| Method | Accuracy (95% CI) | AUROC (95% CI) |
|---|---|---|
| BM25 term-coverage | 64.3 [36–86] | **87.8 [63–100]** |
| **NeuroVerify** | 64.3 [36–86] | **53.1 [20–88]** |

A 30-line lexical baseline beats the current detector by ~35 AUROC points on
held-out data. **The bottleneck is not missing attention-graph geometry.** It is
that the detector has no working entailment capability, and that n=14 is too
small to measure anything. Adding a GNN over causal graphs would not address
either.

There is also a hard practical constraint the document ignores: #1, #2 and #4
all require **white-box access to hidden states and attention**. NeuroVerify's
supported backends are Groq, OpenAI, Anthropic and Gemini — all API-only. None
exposes activations. NCGD is not implementable against this system's actual
backends without switching to local open-weights models, which the document
never mentions.

## 4. What I did instead

I did not write `ncgd_detector.py`. Writing a stub that "models causal graph
dynamics" while computing nothing measurable would repeat exactly the pattern
this project has spent three rebuilds removing.

Instead this update ships the two things that genuinely move the project
forward, both concrete and both measurable:

1. **`nli_baseline.py`** — a real cross-encoder NLI detector (DeBERTa-MNLI).
   This is the honest way to fix the actual failure. It is the standard strong
   method the rule-based `evidence_nli.py` is a lightweight stand-in for, and
   on the holdout minimal pairs it should substantially outperform both the
   rule engine and BM25. It runs the moment `transformers` + weights are
   available, and reports UNAVAILABLE otherwise.

2. **`datasets_public.py`** (extended last session) — Symmetric FEVER and
   VitaminC loaders, so the next measurement happens at n≥1000 with
   artifact-controlled evidence rather than n=14.

Run order that would actually produce a defensible result:

```bash
pip install transformers torch datasets
python datasets_public.py --load fever_symmetric --out datasets/fsym.json
python evaluate.py --dataset datasets/fsym.json --bootstrap 10000
```

That single command sequence will tell you more than the entire NCGD document,
because it produces numbers instead of claims.

## 5. If you still want to pursue internal-state methods

That is a legitimate research direction — it is simply not *novel*, and it is
not this codebase's current bottleneck. The honest path:

1. Read LSD (2510.04933), CausalGaze (2604.11087), TOHA (2504.10063) and
   HaluGNN in full. They are your related work, and three of them postdate this
   repo's design.
2. Reproduce one of them on a public benchmark. If you cannot match the
   published number, that is the first real finding.
3. Switch to local open-weights models (Llama, Mistral, Qwen via
   `transformers`), since API backends cannot expose activations.
4. Only then look for what those authors list as unsolved.

Novelty comes from reading the field closely enough to see what is missing.
It does not come from combining four papers' titles into an acronym.
