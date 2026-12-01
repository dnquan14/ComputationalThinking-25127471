"""MyTravelHelper - a travel assistant powered by free local Hugging Face models."""
from . import config  # noqa: F401  (configures the local model cache first)
from .intent import analyze_request, classify_intent, extract_entities
from .models import download_all_models, get_pipeline
from .sentiment import analyze_aspects, analyze_sentiment, sentiment_batch
from .topics import detect_topics, topic_statistics


def analyze_review(text: str, use_zero_shot_aspects: bool = True,
                   topic_threshold: float = config.TOPIC_THRESHOLD) -> dict:
    """Full review analysis: overall sentiment + aspects + topics."""
    return {
        "sentiment": analyze_sentiment(text),
        "aspects": analyze_aspects(text, use_zero_shot=use_zero_shot_aspects),
        "topics": detect_topics(text, threshold=topic_threshold),
    }


__all__ = [
    "analyze_review", "analyze_request", "analyze_sentiment", "analyze_aspects",
    "sentiment_batch", "classify_intent", "extract_entities", "detect_topics",
    "topic_statistics", "get_pipeline", "download_all_models",
]
