"""Topic detection in travel reviews (zero-shot, multi-label)."""
from __future__ import annotations

from collections import Counter

from . import config
from .models import get_pipeline
from .text_utils import normalize


def detect_topics(text: str, threshold: float = config.TOPIC_THRESHOLD,
                  topics: list[str] | None = None, zs_pipe=None) -> dict:
    """Return the topics whose entailment probability >= threshold.

    ``multi_label=True`` scores each topic independently, so a review can
    mention several topics (e.g. food AND noise).
    """
    zs_pipe = zs_pipe or get_pipeline("zero_shot")
    topics = topics or config.TOPICS
    out = zs_pipe(normalize(text), candidate_labels=topics,
                  hypothesis_template=config.TOPIC_TEMPLATE, multi_label=True, batch_size=16)
    scores = {lab: round(float(s), 4) for lab, s in zip(out["labels"], out["scores"])}
    detected = [lab for lab, s in scores.items() if s >= threshold]
    return {"topics": detected, "scores": scores}


def topic_statistics(texts: list[str], threshold: float = config.TOPIC_THRESHOLD,
                     zs_pipe=None) -> Counter:
    """Count how many reviews mention each topic in a collection of reviews."""
    counter: Counter = Counter()
    for t in texts:
        counter.update(detect_topics(t, threshold, zs_pipe=zs_pipe)["topics"])
    return counter
