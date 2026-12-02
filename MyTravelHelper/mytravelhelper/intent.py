"""Intent classification and entity extraction for user travel requests."""
from __future__ import annotations

import re

from . import config
from .models import get_pipeline
from .text_utils import normalize

# ---------------------------------------------------------------------------
# Intent
# ---------------------------------------------------------------------------

def classify_intent(text: str, top_k: int = 3, zs_pipe=None) -> dict:
    """Zero-shot intent classification -> {intent, description, score, ranking}."""
    zs_pipe = zs_pipe or get_pipeline("zero_shot")
    descriptions = list(config.INTENTS.values())
    reverse = {v: k for k, v in config.INTENTS.items()}
    out = zs_pipe(normalize(text), candidate_labels=descriptions,
                  hypothesis_template=config.INTENT_TEMPLATE, multi_label=False, batch_size=16)
    ranking = [{"intent": reverse[lab], "description": lab, "score": round(float(s), 4)}
               for lab, s in zip(out["labels"], out["scores"])]
    best = ranking[0]
    return {**best, "ranking": ranking[:top_k]}


# ---------------------------------------------------------------------------
# Entities: NER model + rule-based patterns (dates, duration, people, budget)
# ---------------------------------------------------------------------------
NER_TYPES = {"LOC": "LOCATION", "ORG": "ORGANIZATION", "PER": "PERSON", "MISC": "MISC"}

# Small gazetteer to catch lower-case / accent-less destination names.
DESTINATIONS = [
    "Hà Nội", "Ha Noi", "Hanoi", "Hồ Chí Minh", "Ho Chi Minh", "Sài Gòn", "Saigon",
    "Đà Nẵng", "Da Nang", "Danang", "Hội An", "Hoi An", "Huế", "Hue", "Nha Trang",
    "Đà Lạt", "Da Lat", "Dalat", "Phú Quốc", "Phu Quoc", "Hạ Long", "Ha Long",
    "Sa Pa", "Sapa", "Vũng Tàu", "Vung Tau", "Cần Thơ", "Can Tho", "Quy Nhơn",
    "Quy Nhon", "Phan Thiết", "Mũi Né", "Mui Ne", "Ninh Bình", "Ninh Binh",
    "Côn Đảo", "Con Dao", "Bangkok", "Singapore", "Tokyo", "Seoul", "Paris",
    "London", "Bali", "Kyoto", "Osaka", "Taipei", "Hong Kong",
]

_MONTHS = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
           r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_NUM_WORDS = r"\d+|one|two|three|four|five|six|seven|eight|nine|ten|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười"

PATTERNS: list[tuple[str, str]] = [
    ("DATE", r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b"),
    ("DATE", rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTHS})|(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?)\b"),
    ("DATE", r"\bngày\s+\d{1,2}(?:\s*(?:tháng|/)\s*\d{1,2})?\b"),
    ("DATE", r"\btháng\s+\d{1,2}\b"),
    ("DATE", r"\b(?:today|tomorrow|tonight|this weekend|next weekend|next week|next month|"
             r"hôm nay|ngày mai|tối nay|cuối tuần này|cuối tuần|tuần sau|tuần tới|tháng sau|tháng tới)\b"),
    ("DURATION", rf"\b(?:{_NUM_WORDS})\s*(?:nights?|days?|weeks?|đêm|ngày|tuần)\b"),
    ("PEOPLE", rf"\b(?:{_NUM_WORDS})\s*(?:people|persons?|adults?|kids?|children|guests?|travell?ers|"
               r"người lớn|người|trẻ em|khách)\b"),
    ("BUDGET", r"(?:[$€£]\s?\d+(?:[.,]\d+)*\s?(?:k|m)?|\b\d+(?:[.,]\d+)*\s?(?:usd|vnd|vnđ|đồng|dollars?|euros?|"
               r"triệu|tr|nghìn|ngàn|k|million|m)\b|\bdưới\s+\d+(?:[.,]\d+)*\s?\w*)"),
]


def extract_rule_entities(text: str) -> list[dict]:
    text = normalize(text)
    entities = []
    for etype, pattern in PATTERNS:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            entities.append({"entity": m.group(0).strip(), "type": etype, "source": "rule",
                             "score": 1.0, "start": m.start(), "end": m.end()})
    for dest in DESTINATIONS:
        for m in re.finditer(r"(?<!\w)" + re.escape(dest) + r"(?!\w)", text, flags=re.IGNORECASE):
            entities.append({"entity": m.group(0), "type": "LOCATION", "source": "gazetteer",
                             "score": 1.0, "start": m.start(), "end": m.end()})
    return entities


def extract_ner_entities(text: str, ner_pipe=None, min_score: float = 0.5) -> list[dict]:
    ner_pipe = ner_pipe or get_pipeline("ner")
    out = []
    for ent in ner_pipe(normalize(text)):
        if float(ent["score"]) < min_score:
            continue
        word = ent["word"].replace(" ##", "").replace("##", "").strip()
        if len(word) < 2:
            continue
        out.append({"entity": word, "type": NER_TYPES.get(ent["entity_group"], ent["entity_group"]),
                    "source": "ner-model", "score": round(float(ent["score"]), 4),
                    "start": int(ent.get("start") or 0), "end": int(ent.get("end") or 0)})
    return out


def _dedupe(entities: list[dict]) -> list[dict]:
    """Remove overlapping spans, keeping the longest one (model wins ties)."""
    priority = {"ner-model": 0, "gazetteer": 1, "rule": 2}
    entities = sorted(entities, key=lambda e: (-(e["end"] - e["start"]), priority[e["source"]]))
    kept: list[dict] = []
    for e in entities:
        if any(e["start"] < k["end"] and k["start"] < e["end"] for k in kept):
            continue
        kept.append(e)
    return sorted(kept, key=lambda e: e["start"])


def extract_entities(text: str, use_model: bool = True, ner_pipe=None) -> list[dict]:
    entities = extract_rule_entities(text)
    if use_model:
        entities += extract_ner_entities(text, ner_pipe=ner_pipe)
    return _dedupe(entities)


def analyze_request(text: str, use_model: bool = True, zs_pipe=None, ner_pipe=None) -> dict:
    return {
        "intent": classify_intent(text, zs_pipe=zs_pipe),
        "entities": extract_entities(text, use_model=use_model, ner_pipe=ner_pipe),
    }
