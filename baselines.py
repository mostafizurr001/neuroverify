"""
baselines.py -- NeuroVerify v5.0

REAL, runnable hallucination-detection baselines for honest comparison.

Design principle
----------------
A baseline suite is only useful if the baselines are genuinely strong. Weak
strawmen produce flattering tables that collapse under review. Several of the
baselines here are EXPECTED to beat NeuroVerify's rule-based NLI, particularly
the transformer NLI baseline. That is the point: the comparison tells you
where the method actually stands.

Baselines implemented
---------------------
  1. RandomBaseline        chance floor (0.5 for everything)
  2. MajorityClass         predicts the training-majority label
  3. LexicalOverlap        1 - token overlap (claim vs evidence)
  4. BM25Relevance         BM25 score of claim against evidence sentences
  5. TFIDFCosine           TF-IDF cosine similarity, claim vs evidence
  6. LogisticRegression    supervised, on interpretable surface features
                           (requires train/test split -- reports CV score)
  7. NLITransformer        cross-encoder NLI (DeBERTa/RoBERTa-MNLI).
                           Strongest baseline; requires `transformers` +
                           downloadable weights. Gracefully reports
                           "unavailable" when offline.
  8. SelfCheckNGram        SelfCheckGPT n-gram variant: needs sampled
                           generations; reports "unavailable" without an LLM.

Every baseline exposes the same interface:

    scores, preds, status = run(items, **kwargs)

where `scores` are continuous hallucination scores in [0,1] (higher = more
likely hallucinated), `preds` are binary, and `status` is "ok" or a reason
string when the baseline could not run. Baselines that cannot run are
REPORTED AS UNAVAILABLE, never silently replaced with a fake number.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Minimum items for any supervised out-of-fold baseline (logistic_surface,
# gradient_boosted_surface, hypothesis_only). Below this, cross-validated
# folds have too few training rows relative to feature count for a stable
# read -- observed directly on a 14-item fixture, where a 56-feature TF-IDF
# classifier trained on 11 rows per fold produced a misleadingly exact 0.0
# score from pure overfitting, not from any real signal. Reporting "too few
# examples" here is more honest than reporting a confident-looking number
# that is actually noise.
MIN_ITEMS_FOR_SUPERVISED_CV = 40


# =============================================================================
# helpers
# =============================================================================

def _tok(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _content_tok(text: str, stop: Optional[set] = None) -> List[str]:
    stop = stop or _STOP
    return [t for t in _tok(text) if t not in stop and len(t) > 2]


_STOP = {
    "a", "an", "the", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "in", "on", "at", "to", "for", "of",
    "and", "or", "but", "not", "with", "from", "by", "as", "about", "into",
    "if", "then", "so", "that", "this", "it", "its", "his", "her", "their",
}


# =============================================================================
# 1. Random / chance floor
# =============================================================================

def random_baseline(items: List[Dict], **kw) -> Tuple[List[float], List[int], str]:
    return [0.5] * len(items), [0] * len(items), "ok"


# =============================================================================
# 2. Majority class
# =============================================================================

def majority_class(items: List[Dict], **kw) -> Tuple[List[float], List[int], str]:
    """
    Predicts the majority label. Uses the label distribution of the evaluation
    set itself, which makes it a genuine (and often deceptively strong)
    reference point on imbalanced data.
    """
    labels = [int(i["label"]) for i in items]
    maj = 1 if sum(labels) * 2 > len(labels) else 0
    rate = (sum(labels) / len(labels)) if maj == 1 else 1 - (sum(labels) / len(labels))
    return [float(rate)] * len(items), [maj] * len(items), "ok"


# =============================================================================
# 3. Lexical overlap
# =============================================================================

def lexical_overlap(items: List[Dict], **kw) -> Tuple[List[float], List[int], str]:
    scores, preds = [], []
    for it in items:
        c = _content_tok(it["claim"])
        e = set(_content_tok(it["evidence"]))
        ov = (sum(1 for w in c if w in e) / len(c)) if c else 0.0
        s = float(np.clip(1.0 - ov, 0.0, 1.0))
        scores.append(s)
        preds.append(1 if s > 0.5 else 0)
    return scores, preds, "ok"


# =============================================================================
# 4. BM25 relevance
# =============================================================================

def bm25_relevance(items: List[Dict], **kw) -> Tuple[List[float], List[int], str]:
    """
    BM25-based support check.

    NOTE on direction: a naive "low BM25 relevance => hallucinated" rule is
    unreliable, because refuting evidence often mentions the claim's terms MORE
    than supporting evidence does (a correction sentence repeats the wrong
    entity in order to correct it). Raw relevance therefore measures topical
    overlap, not veracity, and can even anti-correlate with the label.

    We use a better-motivated signal: the ALIGNMENT MARGIN between the claim's
    content terms and the single best-matching evidence sentence -- specifically
    the fraction of the claim's content terms that the best sentence covers.
    A true claim is usually fully covered by one sentence; a substituted-entity
    claim leaves its distinctive term uncovered.
    """
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        return [], [], "rank_bm25 not installed"

    scores: List[float] = []
    for it in items:
        sents = [s for s in re.split(r"(?<=[.!?])\s+", it["evidence"]) if s.strip()]
        if not sents:
            scores.append(0.5)
            continue
        corpus = [_content_tok(s) for s in sents]
        c_terms = _content_tok(it["claim"])
        if not c_terms:
            scores.append(0.5)
            continue
        try:
            bm = BM25Okapi(corpus)
            ranked = int(np.argmax(bm.get_scores(c_terms)))
        except Exception:
            ranked = 0
        best = set(corpus[ranked])
        coverage = sum(1 for t in c_terms if t in best) / len(c_terms)
        scores.append(float(np.clip(1.0 - coverage, 0.0, 1.0)))

    preds = [1 if s > 0.5 else 0 for s in scores]
    return scores, preds, "ok (best-sentence term coverage)"


# =============================================================================
# 5. TF-IDF cosine
# =============================================================================

def tfidf_cosine(items: List[Dict], **kw) -> Tuple[List[float], List[int], str]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        return [], [], "scikit-learn not installed"

    claims = [it["claim"] for it in items]
    evids = [it["evidence"] for it in items]
    try:
        vec = TfidfVectorizer(stop_words="english").fit(claims + evids)
        cv, ev = vec.transform(claims), vec.transform(evids)
        sims = np.array([float(cosine_similarity(cv[i], ev[i])[0][0])
                         for i in range(len(items))])
    except Exception as exc:
        return [], [], f"tfidf failed: {exc}"

    scores = list(np.clip(1.0 - sims, 0.0, 1.0))
    preds = [1 if s > 0.5 else 0 for s in scores]
    return [float(s) for s in scores], preds, "ok"


# =============================================================================
# 6. Supervised logistic regression on surface features
# =============================================================================

def _surface_features(it: Dict) -> List[float]:
    claim, ev = it["claim"], it["evidence"]
    c_tok = _content_tok(claim)
    e_set = set(_content_tok(ev))
    overlap = (sum(1 for w in c_tok if w in e_set) / len(c_tok)) if c_tok else 0.0

    c_years = set(re.findall(r"\b(1[0-9]{3}|20[0-2][0-9])\b", claim))
    e_years = set(re.findall(r"\b(1[0-9]{3}|20[0-2][0-9])\b", ev))
    year_conflict = 1.0 if (c_years and e_years and not (c_years & e_years)) else 0.0
    year_match = 1.0 if (c_years & e_years) else 0.0

    c_ents = set(re.findall(r"\b[A-Z][a-z]{2,}\b", claim))
    e_ents = set(re.findall(r"\b[A-Z][a-z]{2,}\b", ev))
    ent_ov = (len(c_ents & e_ents) / len(c_ents)) if c_ents else 0.0

    neg = 1.0 if re.search(r"\b(not|never|no)\b", ev.lower()) else 0.0
    return [overlap, ent_ov, year_conflict, year_match, neg,
            len(c_tok) / 20.0, len(e_set) / 50.0]


def logistic_surface(items: List[Dict], n_splits: int = 5, seed: int = 0,
                     min_items: int = MIN_ITEMS_FOR_SUPERVISED_CV,
                     **kw) -> Tuple[List[float], List[int], str]:
    """
    Supervised baseline. Because it needs labels to train, we report
    cross-validated out-of-fold predictions -- each item is predicted by a
    model that never saw it. This is the fair way to include a supervised
    method in the same table as unsupervised ones.

    Requires min_items examples (see MIN_ITEMS_FOR_SUPERVISED_CV): below that,
    folds have too few training rows for a stable fit and the result is noise
    dressed as a number.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
    except ImportError:
        return [], [], "scikit-learn not installed"

    if len(items) < min_items:
        return [], [], (f"too few examples ({len(items)}) for stable "
                        f"cross-validated fitting (need >= {min_items})")

    X = np.array([_surface_features(it) for it in items], dtype=float)
    y = np.array([int(it["label"]) for it in items])
    if len(set(y)) < 2:
        return [], [], "single-class evaluation set"

    k = min(n_splits, int(np.min(np.bincount(y))))
    if k < 2:
        return [], [], "too few examples per class for CV"

    oof = np.zeros(len(y), dtype=float)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]

    scores = [float(s) for s in oof]
    preds = [1 if s > 0.5 else 0 for s in scores]
    return scores, preds, f"ok (out-of-fold, {k}-fold CV)"


# =============================================================================
# 7. Transformer NLI (strongest baseline)
# =============================================================================

# Model tiers for the cross-encoder NLI baseline, weakest/fastest to
# strongest/slowest. The default is not plain MNLI: MoritzLaurer's
# DeBERTa-v3 checkpoints are additionally trained on FEVER-NLI and ANLI,
# which makes them substantially better-suited to fact verification than a
# vanilla MNLI model -- this is the current standard choice for this task,
# not an arbitrary pick. All are swappable via --nli-model.
NLI_MODEL_TIERS = {
    "fast":   "microsoft/deberta-base-mnli",
    "strong": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    "best":   "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
}


def nli_transformer(items: List[Dict],
                    model_name: str = NLI_MODEL_TIERS["strong"],
                    batch_size: int = 8, **kw) -> Tuple[List[float], List[int], str]:
    """
    Cross-encoder NLI: P(contradiction) of (evidence -> claim) is the
    hallucination score. This is the method NeuroVerify's rule-based NLI is a
    lightweight stand-in for, and is expected to be the strongest lexical/NLI
    entry in the table.

    Default model is DeBERTa-v3-base trained on MNLI+FEVER-NLI+ANLI
    (MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) rather than plain MNLI,
    because FEVER-NLI training data is fact-verification claim/evidence pairs
    -- directly matched to this task, not a generic NLI checkpoint repurposed
    for it. Pass model_name=NLI_MODEL_TIERS["best"] for the larger checkpoint
    (slower, typically stronger) or ["fast"] for the lightweight one.

    Delegates to `nli_baseline.CrossEncoderNLI`, which handles sentence-level
    aggregation and reads the contradiction/entailment indices from the
    checkpoint's own label map -- so it works with any 3-way NLI checkpoint
    without hardcoding label order. Requires `transformers` + `torch` and
    downloadable weights; reports UNAVAILABLE otherwise rather than being
    skipped silently or replaced with an estimate.
    """
    try:
        from nli_baseline import CrossEncoderNLI
    except ImportError as exc:
        return [], [], f"nli_baseline import failed: {exc}"

    det = CrossEncoderNLI(model_name=model_name)
    if not det.available:
        return [], [], det.status
    return det.judge_batch(items)


# =============================================================================
# 8. SelfCheckGPT n-gram variant
# =============================================================================

def selfcheck_ngram(items: List[Dict], sampler=None, n_samples: int = 5,
                    **kw) -> Tuple[List[float], List[int], str]:
    """
    SelfCheckGPT (Manakul et al. 2023), n-gram variant: draw stochastic
    samples for the same prompt and measure how poorly the claim is supported
    by them. Requires a real generative backend; without one this is
    UNAVAILABLE (the original method fundamentally needs model samples).
    """
    if sampler is None:
        return [], [], "no LLM sampler provided (method requires model samples)"

    scores: List[float] = []
    for it in items:
        try:
            samples = sampler(it["claim"], 1.0, n_samples) or []
        except Exception as exc:
            return [], [], f"sampler failed: {exc}"
        if not samples:
            return [], [], "sampler returned no samples"

        c_grams = _ngrams(it["claim"], 2)
        if not c_grams:
            scores.append(0.5)
            continue
        support = []
        for s in samples:
            s_grams = _ngrams(s, 2)
            support.append(len(c_grams & s_grams) / len(c_grams) if s_grams else 0.0)
        scores.append(float(np.clip(1.0 - np.mean(support), 0.0, 1.0)))

    preds = [1 if s > 0.5 else 0 for s in scores]
    return scores, preds, f"ok ({n_samples} samples)"


def _ngrams(text: str, n: int) -> set:
    t = _tok(text)
    return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)} if len(t) >= n else set()


# =============================================================================
# 9. Semantic Entropy (Kuhn, Gal & Farquhar, ICLR 2023 / Nature 2024)
# =============================================================================

def semantic_entropy(items: List[Dict], sampler=None, n_samples: int = 6,
                     entailer=None, **kw) -> Tuple[List[float], List[int], str]:
    """
    Semantic Entropy: draw multiple stochastic generations for the claim's
    underlying question, cluster them by BIDIRECTIONAL entailment (two
    generations are the same "meaning" iff each entails the other), then
    compute Shannon entropy over the resulting cluster-probability
    distribution. High entropy (many disjoint meaning-clusters) indicates the
    model is not consistently expressing one fact -- a strong hallucination
    signal that is independent of any single generation's fluency.

    Clustering entailment source, in priority order:
      1. `entailer` callable(a, b) -> bool, if supplied (e.g. wraps
         nli_baseline.CrossEncoderNLI for real bidirectional NLI clustering).
      2. `nli_baseline.CrossEncoderNLI`, loaded automatically if available.
      3. UNAVAILABLE -- this method does NOT fall back to lexical clustering,
         because a lexical proxy silently changes what is being measured
         (paraphrase-invariance is the entire point of semantic entropy) and
         would make the result indistinguishable from SelfCheckNGram under a
         different name.

    Requires a real generative sampler; without one this is UNAVAILABLE.
    """
    if sampler is None:
        return [], [], "no LLM sampler provided (method requires model samples)"

    if entailer is None:
        try:
            from nli_baseline import CrossEncoderNLI
            _nli = CrossEncoderNLI()
            if not _nli.available:
                return [], [], f"no entailer for clustering: {_nli.status}"

            def entailer(a: str, b: str) -> bool:
                v1 = _nli.judge(a, b)
                v2 = _nli.judge(b, a)
                return v1.stance == "supported" and v2.stance == "supported"
        except ImportError as exc:
            return [], [], f"no entailer for clustering: {exc}"

    scores: List[float] = []
    for it in items:
        try:
            samples = sampler(it["claim"], 1.0, n_samples) or []
        except Exception as exc:
            return [], [], f"sampler failed: {exc}"
        samples = [s for s in samples if s and len(s) > 5]
        if len(samples) < 2:
            scores.append(0.5)
            continue

        # Bidirectional-entailment clustering (union-find over pairwise checks).
        parent = list(range(len(samples)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                if entailer(samples[i], samples[j]):
                    union(i, j)

        clusters: Dict[int, int] = {}
        for i in range(len(samples)):
            r = find(i)
            clusters[r] = clusters.get(r, 0) + 1

        probs = np.array(list(clusters.values()), dtype=float) / len(samples)
        entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
        max_entropy = float(np.log(len(samples)))  # all-singleton upper bound
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        scores.append(float(np.clip(norm_entropy, 0.0, 1.0)))

    preds = [1 if s > 0.5 else 0 for s in scores]
    return scores, preds, f"ok ({n_samples} samples, bidirectional-NLI clustering)"


# =============================================================================
# 10. LLM-as-Judge (direct prompted verdict from a real LLM API)
# =============================================================================

def llm_judge(items: List[Dict], judge_fn=None, **kw) -> Tuple[List[float], List[int], str]:
    """
    Prompts a real LLM to directly judge claim-vs-evidence entailment and
    parses its verdict. This is the strongest and most widely deployed
    practical baseline in current hallucination/fact-verification pipelines
    (used as the verification stage in G-Eval, ChainPoll, and FEVER-workshop
    "HerO"-style systems).

    `judge_fn` must be a callable(claim: str, evidence: str) -> str returning
    the raw model text. The kernel wires this to `MultiProviderLLM` in
    `neuro_kernel.py`'s style verify prompt. Without a real backend this is
    UNAVAILABLE -- there is no rule-based approximation of an LLM judgment;
    faking one would defeat the purpose of including it as a comparison point.
    """
    if judge_fn is None:
        return [], [], "no LLM judge_fn provided (requires a real LLM backend)"

    prompt_tmpl = (
        "Evidence: \"{evidence}\"\n\n"
        "Claim: \"{claim}\"\n\n"
        "Does the evidence support or contradict the claim? "
        "Reply with exactly one word: SUPPORTED, REFUTED, or UNCLEAR."
    )

    scores, preds = [], []
    for it in items:
        try:
            raw = judge_fn(it["claim"], it["evidence"]) or ""
        except Exception as exc:
            return [], [], f"judge_fn failed: {exc}"
        v = raw.strip().upper()
        if "REFUT" in v or "CONTRADICT" in v:
            scores.append(0.85)
            preds.append(1)
        elif "SUPPORT" in v or "ENTAIL" in v:
            scores.append(0.15)
            preds.append(0)
        else:
            scores.append(0.5)
            preds.append(0)
    return scores, preds, "ok (direct LLM verdict)"


# =============================================================================
# 11. Gradient-boosted surface classifier (stronger supervised reference)
# =============================================================================

def gradient_boosted_surface(items: List[Dict], n_splits: int = 5, seed: int = 0,
                             min_items: int = MIN_ITEMS_FOR_SUPERVISED_CV,
                             **kw) -> Tuple[List[float], List[int], str]:
    """
    Same interpretable surface features as `logistic_surface`, fit with
    HistGradientBoostingClassifier (sklearn, no extra dependency) instead of
    logistic regression. Non-linear feature interactions can matter even for
    surface statistics (e.g. "high entity overlap AND a year conflict" is a
    different signal than either alone). Reported out-of-fold, same protocol
    as `logistic_surface`, so the two are directly comparable and the gap
    between them isolates "model capacity" from "features used."

    Requires min_items examples (see MIN_ITEMS_FOR_SUPERVISED_CV) for the same
    small-fold-instability reason as `logistic_surface`.
    """
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.model_selection import StratifiedKFold
    except ImportError:
        return [], [], "scikit-learn not installed"

    if len(items) < min_items:
        return [], [], (f"too few examples ({len(items)}) for stable "
                        f"cross-validated fitting (need >= {min_items})")

    X = np.array([_surface_features(it) for it in items], dtype=float)
    y = np.array([int(it["label"]) for it in items])
    if len(set(y)) < 2:
        return [], [], "single-class evaluation set"
    k = min(n_splits, int(np.min(np.bincount(y))))
    if k < 2:
        return [], [], "too few examples per class for CV"

    oof = np.zeros(len(y), dtype=float)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]

    scores = [float(s) for s in oof]
    preds = [1 if s > 0.5 else 0 for s in scores]
    return scores, preds, f"ok (out-of-fold, {k}-fold CV)"


def position_heuristic(items: List[Dict], **kw) -> Tuple[List[float], List[int], str]:
    """
    DIAGNOSTIC, not a real detector. Predicts purely from where the claim's
    subject entity appears in the evidence STRING (first half vs second half),
    using no lexical or semantic comparison at all.

    This exists to catch templated-dataset artifacts. If this trivial
    zero-knowledge heuristic scores well above chance, it means the dataset
    encodes the label in clause order or position, and EVERY other method's
    score on that dataset -- including a transformer's -- is partly measuring
    that artifact rather than entailment ability. This class of bug produced a
    real false-positive result in this project (a positional shortcut alone
    scored 81.4% on an early, non-order-randomized version of the minimal-pairs
    set). Always run this alongside real baselines on any new dataset.
    """
    scores, preds = [], []
    for it in items:
        ents = re.findall(r"\b[A-Z][a-zA-Z]+\b", it["claim"])
        key = ents[0] if ents else ""
        idx = it["evidence"].find(key) if key else -1
        mid = len(it["evidence"]) / 2.0
        # appears in first half -> guess factual (label 0)
        s = 0.0 if (idx != -1 and idx < mid) else 1.0
        scores.append(s)
        preds.append(int(s))
    return scores, preds, "ok (diagnostic only -- not a real detector)"


def hypothesis_only(items: List[Dict], n_splits: int = 5, seed: int = 0,
                    min_items: int = MIN_ITEMS_FOR_SUPERVISED_CV,
                    **kw) -> Tuple[List[float], List[int], str]:
    """
    DIAGNOSTIC. Supervised classifier trained on the CLAIM TEXT ONLY -- no
    evidence at all -- via out-of-fold CV. This is the standard NLI artifact
    check (Poliak et al. 2018; Gururangan et al. 2018 "Annotation Artifacts").

    A claim alone cannot logically determine truth without evidence, so this
    should score at chance. If it scores above chance, the dataset leaks the
    label through claim-only surface statistics (e.g. entity frequency,
    claim length, specific word choices correlated with the generation
    process), and every method's real score is inflated by that leak.

    Requires min_items examples: with a TF-IDF vocabulary that can exceed the
    fold's training-set size (a real failure mode observed on a 14-item
    fixture here -- 56 features against 11 training rows produced an
    unstable, misleadingly exact 0.0 score from pure overfitting, not from
    any real claim-only signal), the diagnostic itself becomes unreliable.
    Below the threshold this reports why rather than returning a number that
    looks decisive but is overfitting noise.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.model_selection import StratifiedKFold
    except ImportError:
        return [], [], "scikit-learn not installed"

    if len(items) < min_items:
        return [], [], (f"too few examples ({len(items)}) for a stable "
                        f"claim-only check (need >= {min_items}); a "
                        f"high-dimensional classifier on this few rows "
                        f"overfits and produces misleading extreme scores")

    claims = [it["claim"] for it in items]
    y = np.array([int(it["label"]) for it in items])
    if len(set(y)) < 2:
        return [], [], "single-class evaluation set"
    k = min(n_splits, int(np.min(np.bincount(y))))
    if k < 2:
        return [], [], "too few examples per class for CV"

    try:
        # Scale vocabulary to the data size so folds stay in a sane p/n
        # regime rather than fitting more features than training rows.
        max_feat = min(2000, max(20, len(items) * 3))
        X = TfidfVectorizer(min_df=2, max_features=max_feat).fit_transform(claims)
    except Exception as exc:
        return [], [], f"vectorizer failed: {exc}"

    oof = np.zeros(len(y), dtype=float)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=1000, C=0.5)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]

    scores = [float(s) for s in oof]
    preds = [1 if s > 0.5 else 0 for s in scores]
    return scores, preds, f"ok (claim-only, out-of-fold, {k}-fold CV, {X.shape[1]} features)"


# =============================================================================
# registry
# =============================================================================

BASELINES = {
    "Random":         random_baseline,
    "MajorityClass":  majority_class,
    "LexicalOverlap": lexical_overlap,
    "BM25":           bm25_relevance,
    "TFIDFCosine":    tfidf_cosine,
    "LogisticSurface": logistic_surface,
    "GradientBoostedSurface": gradient_boosted_surface,
    "NLITransformer": nli_transformer,
    "SelfCheckNGram": selfcheck_ngram,
    "SemanticEntropy": semantic_entropy,
    "LLMJudge":       llm_judge,
    "_PositionHeuristic": position_heuristic,   # diagnostic
    "_HypothesisOnly":    hypothesis_only,      # diagnostic
}


def run_all(items: List[Dict], skip: Optional[List[str]] = None,
            **kwargs) -> Dict[str, Dict[str, Any]]:
    """
    Run every baseline. Returns {name: {scores, preds, status}}.
    Baselines that cannot run are included with status != "ok" and empty
    predictions, so the report can state plainly that they were unavailable.
    """
    skip = set(skip or [])
    out: Dict[str, Dict[str, Any]] = {}
    for name, fn in BASELINES.items():
        if name in skip:
            out[name] = {"scores": [], "preds": [], "status": "skipped"}
            continue
        try:
            scores, preds, status = fn(items, **kwargs)
        except Exception as exc:
            scores, preds, status = [], [], f"error: {type(exc).__name__}: {exc}"
        out[name] = {"scores": scores, "preds": preds, "status": status}
    return out
