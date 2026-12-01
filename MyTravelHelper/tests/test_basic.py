"""Basic tests for MyTravelHelper.

Rule-based parts run without models. Model tests run only when transformers
is installed (models are downloaded on first run).
Usage:  python -m pytest -q tests   (or: python tests/test_basic.py)
"""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mytravelhelper.intent import extract_entities  # noqa: E402
from mytravelhelper.sentiment import detect_aspects_keywords, score_to_label  # noqa: E402
from mytravelhelper.text_utils import split_clauses  # noqa: E402

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


def test_split_clauses():
    clauses = split_clauses("The staff were friendly, but the room was dirty. Great food!")
    assert clauses == ["The staff were friendly", "the room was dirty", "Great food!"]
    assert len(split_clauses("Phòng đẹp nhưng giá hơi đắt.")) == 2


def test_aspect_keywords():
    assert set(detect_aspects_keywords("The room was dirty and the price too high")) == {"rooms", "price"}
    assert "service" in detect_aspects_keywords("Nhân viên lễ tân thân thiện")
    assert "food" in detect_aspects_keywords("Bữa sáng rất ngon")


def test_score_to_label():
    assert score_to_label(0.8) == "positive"
    assert score_to_label(-0.8) == "negative"
    assert score_to_label(0.1) == "neutral"


def test_rule_entities():
    ents = extract_entities("Book a hotel in Da Nang for 2 adults from 12/24 to 12/27, budget $300, 3 nights",
                            use_model=False)
    types = {(e["entity"], e["type"]) for e in ents}
    assert ("Da Nang", "LOCATION") in types
    assert ("2 adults", "PEOPLE") in types
    assert ("12/24", "DATE") in types
    assert ("$300", "BUDGET") in types
    assert ("3 nights", "DURATION") in types
    vi = {(e["entity"], e["type"]) for e in extract_entities(
        "Đặt phòng ở Đà Lạt cho 4 người trong 3 đêm, ngân sách 5 triệu, tuần sau", use_model=False)}
    assert ("Đà Lạt", "LOCATION") in vi and ("4 người", "PEOPLE") in vi
    assert ("3 đêm", "DURATION") in vi and ("5 triệu", "BUDGET") in vi and ("tuần sau", "DATE") in vi


def test_models_end_to_end():
    if not HAS_TRANSFORMERS:
        print("transformers not installed - skipping model tests")
        return
    from mytravelhelper import analyze_request, analyze_review
    r = analyze_review("The staff were very friendly but the room was dirty.")
    assert r["aspects"]["aspects"]["service"]["label"] == "positive"
    assert r["aspects"]["aspects"]["rooms"]["label"] == "negative"
    q = analyze_request("I want to book a hotel in Hoi An for 2 people")
    assert q["intent"]["intent"] == "book_hotel"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
