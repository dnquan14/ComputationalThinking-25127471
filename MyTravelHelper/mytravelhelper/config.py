"""Central configuration for MyTravelHelper.

Importing this module sets the Hugging Face cache folder (``HF_HOME``) to a
local ``hf_cache`` folder inside the project, so every model is downloaded
once and re-used afterwards. The cache folder must NOT be submitted; it is
re-created automatically when the application runs.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(os.environ.get("MTH_CACHE_DIR", PROJECT_ROOT / "hf_cache"))

# Must be set before ``transformers`` / ``huggingface_hub`` are imported.
os.environ.setdefault("HF_HOME", str(CACHE_DIR))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

if os.name == "nt":
    # On Windows, creating symlinks often needs admin rights / Developer Mode
    # (WinError 1314). Tell huggingface_hub to copy files into the cache instead.
    try:
        import huggingface_hub.file_download as _hf_fd

        _hf_fd.are_symlinks_supported = lambda *args, **kwargs: False
    except Exception:  # pragma: no cover
        pass

# ---------------------------------------------------------------------------
# Models (all free, public, run locally on CPU with ``transformers``)
# ---------------------------------------------------------------------------
MODELS: dict[str, dict] = {
    "sentiment": {
        "name": "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        "task": "text-classification",
        "languages": "Multilingual (EN, VI, FR, DE, ES, JA, ZH, ... - 12 languages)",
        "size": "~135M parameters (~540 MB)",
        "used_for": "Overall and aspect-level sentiment (positive / neutral / negative)",
    },
    "zero_shot": {
        "name": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        "task": "zero-shot-classification",
        "languages": "~100 languages (trained on XNLI: 15 languages incl. Vietnamese)",
        "size": "~280M parameters (~560 MB)",
        "used_for": "Intent classification, topic detection, aspect detection fallback",
    },
    "ner": {
        "name": "Davlan/distilbert-base-multilingual-cased-ner-hrl",
        "task": "token-classification",
        "languages": "10 high-resource languages (EN, FR, DE, ES, ZH, AR, ...); works reasonably on VI names",
        "size": "~135M parameters (~540 MB)",
        "used_for": "Named entities: locations, organisations, persons",
    },
}

# ---------------------------------------------------------------------------
# Aspect-based sentiment: aspects and keywords (English + Vietnamese)
# ---------------------------------------------------------------------------
ASPECTS: dict[str, list[str]] = {
    "price": [
        "price", "prices", "cost", "costs", "expensive", "cheap", "value", "money",
        "overpriced", "affordable", "budget", "fee", "fees", "pricey", "worth",
        "giá", "đắt", "rẻ", "tiền", "chi phí", "phí", "hợp lý", "đáng tiền",
    ],
    "service": [
        "service", "staff", "reception", "receptionist", "friendly", "rude", "helpful",
        "manager", "waiter", "waitress", "check-in", "check in", "checkout", "check-out",
        "host", "employee", "employees", "polite",
        "phục vụ", "nhân viên", "lễ tân", "thân thiện", "nhiệt tình", "thái độ", "dịch vụ",
    ],
    "rooms": [
        "room", "rooms", "bed", "beds", "bathroom", "shower", "clean", "dirty",
        "spacious", "small", "view", "balcony", "air conditioning", "towel", "towels",
        "noisy", "quiet", "suite",
        "phòng", "giường", "nhà tắm", "phòng tắm", "sạch", "bẩn", "rộng", "chật",
        "ban công", "điều hòa", "khăn", "ồn",
    ],
    "food": [
        "food", "breakfast", "lunch", "dinner", "buffet", "meal", "meals", "restaurant",
        "delicious", "tasty", "dish", "dishes", "menu", "coffee", "drink", "drinks",
        "đồ ăn", "món ăn", "bữa sáng", "ăn sáng", "buffet", "nhà hàng", "ngon", "món",
        "thức ăn", "đồ uống",
    ],
    "location": [
        "location", "located", "beach", "center", "centre", "near", "far", "walk",
        "walking distance", "downtown", "area", "neighborhood",
        "vị trí", "gần", "xa", "bãi biển", "trung tâm", "khu vực",
    ],
}

# Natural-language descriptions used by the zero-shot fallback for aspects.
ASPECT_LABELS: dict[str, str] = {
    "price": "price and value for money",
    "service": "staff and service",
    "rooms": "the room and its cleanliness",
    "food": "food and drinks",
    "location": "the location",
}

# ---------------------------------------------------------------------------
# Intent classification (zero-shot) for user requests
# ---------------------------------------------------------------------------
INTENTS: dict[str, str] = {
    "book_hotel": "book a hotel or accommodation",
    "book_flight": "book a flight or plane ticket",
    "find_restaurant": "find a restaurant or food to eat",
    "find_attraction": "find tourist attractions or places to visit",
    "transportation": "find transportation such as a taxi, bus or train",
    "weather": "know the weather",
    "price_inquiry": "ask about prices or costs",
    "cancel_change": "cancel or change a booking",
    "plan_trip": "plan a trip or an itinerary",
}
INTENT_TEMPLATE = "The user wants to {}."

# ---------------------------------------------------------------------------
# Topic detection (zero-shot, multi-label) for travel reviews
# ---------------------------------------------------------------------------
TOPICS: list[str] = [
    "cleanliness",
    "staff and service",
    "food and dining",
    "price and value",
    "location and surroundings",
    "room comfort",
    "noise",
    "swimming pool and facilities",
    "wifi and internet",
    "transportation and parking",
    "check-in and check-out",
    "beach and nature",
    "family and kids",
    "safety and security",
]
TOPIC_TEMPLATE = "This review talks about {}."

# Thresholds (can be changed in the app sidebar)
TOPIC_THRESHOLD = 0.5
ASPECT_ZS_THRESHOLD = 0.6
SENTIMENT_NEUTRAL_BAND = 0.25
