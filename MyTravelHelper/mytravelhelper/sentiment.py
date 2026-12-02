"""Overall and aspect-based sentiment analysis of travel reviews.

Approach (no extra training needed):
1. Split the review into clauses (sentences + contrast words like "but").
2. Detect the aspects mentioned in each clause with an English/Vietnamese
   keyword lexicon; if no keyword matches, optionally ask the zero-shot model.
3. Run the multilingual sentiment model on each clause and attribute the
   sentiment to the aspects found in that clause.
4. Aggregate per aspect: score = mean(P(positive) - P(negative)) in [-1, 1].
"""
from __future__ import annotations

from . import config
from .models import get_pipeline
from .text_utils import contains_keyword, normalize, split_clauses


def _normalize_label(label: str) -> str:
    label = label.lower()
    if label.startswith("pos") or label in {"label_2", "5 stars", "4 stars"}:
        return "positive"
    if label.startswith("neg") or label in {"label_0", "1 star", "2 stars"}:
        return "negative"
    return "neutral"


def score_to_label(score: float, band: float = config.SENTIMENT_NEUTRAL_BAND) -> str:
    if score > band:
        return "positive"
    if score < -band:
        return "negative"
    return "neutral"


def sentiment_batch(texts: list[str], pipe=None) -> list[dict]:
    """Sentiment of several texts -> [{label, score, probs}]."""
    if not texts:
        return []
    pipe = pipe or get_pipeline("sentiment")
    outputs = pipe(texts, top_k=None, truncation=True, batch_size=16)
    results = []
    for out in outputs:
        if isinstance(out, dict):  # older transformers versions
            out = [out]
        probs = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        for item in out:
            probs[_normalize_label(item["label"])] += float(item["score"])
        score = probs["positive"] - probs["negative"]
        label = max(probs, key=probs.get)
        results.append({"label": label, "score": round(score, 4),
                        "probs": {k: round(v, 4) for k, v in probs.items()}})
    return results


def analyze_sentiment(text: str, pipe=None) -> dict:
    """Overall sentiment of one text."""
    return sentiment_batch([normalize(text)], pipe=pipe)[0]


def detect_aspects_keywords(clause: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for aspect, keywords in config.ASPECTS.items():
        hits = [kw for kw in keywords if contains_keyword(clause, kw)]
        if hits:
            found[aspect] = hits
    return found


def detect_aspects_zero_shot(clause: str, threshold: float = config.ASPECT_ZS_THRESHOLD,
                             zs_pipe=None) -> dict[str, float]:
    zs_pipe = zs_pipe or get_pipeline("zero_shot")
    labels = list(config.ASPECT_LABELS.values())
    out = zs_pipe(clause, candidate_labels=labels,
                  hypothesis_template="This text is about {}.", multi_label=True, batch_size=16)
    reverse = {v: k for k, v in config.ASPECT_LABELS.items()}
    return {reverse[lab]: round(float(s), 4)
            for lab, s in zip(out["labels"], out["scores"]) if s >= threshold}


def analyze_aspects(text: str, use_zero_shot: bool = True,
                    zs_threshold: float = config.ASPECT_ZS_THRESHOLD,
                    sent_pipe=None, zs_pipe=None) -> dict:
    """Aspect-based sentiment analysis of a review.

    Returns ``{"clauses": [...], "aspects": {aspect: {...}}}``.
    """
    clauses = split_clauses(text)
    sentiments = sentiment_batch(clauses, pipe=sent_pipe)
    clause_rows = []
    per_aspect: dict[str, list[dict]] = {}

    for clause, sent in zip(clauses, sentiments):
        kw = detect_aspects_keywords(clause)
        aspects = {a: {"source": "keyword", "evidence": ", ".join(h)} for a, h in kw.items()}
        if not aspects and use_zero_shot:
            zs = detect_aspects_zero_shot(clause, zs_threshold, zs_pipe=zs_pipe)
            aspects = {a: {"source": "zero-shot", "evidence": f"p={p:.2f}"} for a, p in zs.items()}
        clause_rows.append({
            "clause": clause,
            "aspects": ", ".join(aspects) or "-",
            "sentiment": sent["label"],
            "score": sent["score"],
        })
        for a, info in aspects.items():
            per_aspect.setdefault(a, []).append({"clause": clause, **sent, **info})

    summary = {}
    for aspect, mentions in per_aspect.items():
        mean = sum(m["score"] for m in mentions) / len(mentions)
        summary[aspect] = {
            "label": score_to_label(mean),
            "score": round(mean, 4),
            "mentions": len(mentions),
            "evidence": mentions,
        }
    return {"clauses": clause_rows, "aspects": summary}
