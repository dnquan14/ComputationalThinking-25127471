"""MyTravelHelper - Streamlit user interface.

Run locally:   streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from mytravelhelper import config
from mytravelhelper.intent import classify_intent, extract_entities
from mytravelhelper.models import get_pipeline
from mytravelhelper.sentiment import analyze_aspects, analyze_sentiment
from mytravelhelper.topics import detect_topics

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")

SAMPLE_REVIEWS = {
    "-- choose a sample --": "",
    "EN - mixed hotel review": (
        "The location was perfect, just a few minutes walk from the beach. "
        "The staff were very friendly and helpful, but the room was small and the bathroom was dirty. "
        "Breakfast was delicious, however the price was too expensive for what you get."
    ),
    "EN - negative review": (
        "Terrible experience. The receptionist was rude and check-in took over an hour. "
        "Our room smelled bad and the air conditioning did not work. The wifi kept disconnecting."
    ),
    "VI - đánh giá khách sạn": (
        "Khách sạn có vị trí rất đẹp, gần bãi biển. Nhân viên lễ tân thân thiện và nhiệt tình. "
        "Tuy nhiên phòng hơi chật và điều hòa kêu ồn. Bữa sáng buffet ngon nhưng giá hơi đắt."
    ),
}

SAMPLE_REQUESTS = {
    "-- choose a sample --": "",
    "EN - book hotel": "I want to book a hotel in Da Nang for 2 adults from 12/24 to 12/27, budget under $300.",
    "EN - flight": "Find me a cheap flight from Hanoi to Bangkok next weekend.",
    "EN - restaurant": "Can you recommend a good seafood restaurant near Hoi An ancient town tonight?",
    "VI - đặt phòng": "Tôi muốn đặt phòng khách sạn ở Đà Lạt cho 4 người trong 3 đêm, ngân sách 5 triệu.",
    "VI - thời tiết": "Thời tiết ở Phú Quốc tuần sau thế nào?",
}

SENTIMENT_EMOJI = {"positive": "😀 positive", "neutral": "😐 neutral", "negative": "😞 negative"}


# ---------------------------------------------------------------------------
# Model loading (cached once per server process)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model (first run downloads it from Hugging Face)...")
def load(key: str):
    return get_pipeline(key)


def _set_text(target_key: str, sample_key: str, samples: dict) -> None:
    st.session_state[target_key] = samples[st.session_state[sample_key]]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🧳 MyTravelHelper")
    st.caption("Travel assistant using free Hugging Face models running locally (CPU).")
    st.subheader("Settings")
    topic_threshold = st.slider("Topic threshold", 0.1, 0.95, config.TOPIC_THRESHOLD, 0.05,
                                key="topic_threshold")
    use_zs_aspects = st.checkbox("Zero-shot fallback for aspects", value=True, key="use_zs_aspects",
                                 help="If no aspect keyword is found in a clause, ask the zero-shot model.")
    use_ner_model = st.checkbox("Use NER model for entities", value=True, key="use_ner_model")
    st.subheader("Models")
    for k, spec in config.MODELS.items():
        st.markdown(f"**{k}**: [`{spec['name']}`](https://huggingface.co/{spec['name']})")
    if st.button("Pre-load all models", key="preload"):
        for k in config.MODELS:
            load(k)
        st.success("All models loaded.")


st.title("MyTravelHelper ✈️🏨")
st.write("Analyze **travel reviews** (sentiment, aspects, topics) and **travel requests** "
         "(intent, entities). Supports English and Vietnamese.")

tab_review, tab_request, tab_batch, tab_about = st.tabs(
    ["📝 Review analysis", "💬 Request analysis", "📊 Batch analysis (CSV)", "ℹ️ About"])

# ---------------------------------------------------------------------------
# Tab 1 - Review analysis
# ---------------------------------------------------------------------------
with tab_review:
    st.selectbox("Load a sample review", list(SAMPLE_REVIEWS), key="review_sample",
                 on_change=_set_text, args=("review_text", "review_sample", SAMPLE_REVIEWS))
    review = st.text_area("Travel review", height=140, key="review_text",
                          placeholder="Paste a hotel / restaurant / tour review here...")
    if st.button("Analyze review", type="primary", key="analyze_review"):
        if not review.strip():
            st.warning("Please enter a review.")
        else:
            with st.spinner("Analyzing..."):
                sent_pipe, zs_pipe = load("sentiment"), load("zero_shot")
                overall = analyze_sentiment(review, pipe=sent_pipe)
                absa = analyze_aspects(review, use_zero_shot=use_zs_aspects,
                                       sent_pipe=sent_pipe, zs_pipe=zs_pipe)
                topics = detect_topics(review, threshold=topic_threshold, zs_pipe=zs_pipe)
            st.session_state["review_result"] = {"overall": overall, "absa": absa, "topics": topics}

    res = st.session_state.get("review_result")
    if res:
        overall = res["overall"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Overall sentiment", SENTIMENT_EMOJI[overall["label"]])
        c2.metric("Positive", f"{overall['probs']['positive']:.0%}")
        c3.metric("Neutral", f"{overall['probs']['neutral']:.0%}")
        c4.metric("Negative", f"{overall['probs']['negative']:.0%}")

        st.subheader("Aspect-based sentiment")
        aspects = res["absa"]["aspects"]
        if aspects:
            df_aspects = pd.DataFrame([
                {"aspect": a, "sentiment": v["label"], "score (-1..1)": v["score"], "mentions": v["mentions"]}
                for a, v in aspects.items()])
            col_a, col_b = st.columns([1, 1])
            col_a.dataframe(df_aspects, hide_index=True)
            col_b.bar_chart(df_aspects.set_index("aspect")["score (-1..1)"])
        else:
            st.info("No aspect (price, service, rooms, food, location) detected.")
        with st.expander("Clause-level details"):
            st.dataframe(pd.DataFrame(res["absa"]["clauses"]), hide_index=True)

        st.subheader("Topics mentioned")
        detected = res["topics"]["topics"]
        st.markdown(" ".join(f"`{t}`" for t in detected) if detected else "_No topic above the threshold._")
        df_topics = pd.DataFrame(res["topics"]["scores"].items(), columns=["topic", "probability"])
        st.bar_chart(df_topics.set_index("topic"))

# ---------------------------------------------------------------------------
# Tab 2 - Request analysis
# ---------------------------------------------------------------------------
with tab_request:
    st.selectbox("Load a sample request", list(SAMPLE_REQUESTS), key="request_sample",
                 on_change=_set_text, args=("request_text", "request_sample", SAMPLE_REQUESTS))
    request = st.text_area("Your travel request", height=100, key="request_text",
                           placeholder="e.g. Book a hotel in Hoi An for 2 people next weekend")
    if st.button("Analyze request", type="primary", key="analyze_request"):
        if not request.strip():
            st.warning("Please enter a request.")
        else:
            with st.spinner("Analyzing..."):
                intent = classify_intent(request, zs_pipe=load("zero_shot"))
                entities = extract_entities(request, use_model=use_ner_model,
                                            ner_pipe=load("ner") if use_ner_model else None)
            st.session_state["request_result"] = {"intent": intent, "entities": entities}

    res = st.session_state.get("request_result")
    if res:
        intent = res["intent"]
        st.metric("Detected intent", intent["intent"], f"confidence {intent['score']:.0%}")
        st.dataframe(pd.DataFrame(intent["ranking"]), hide_index=True)
        st.subheader("Extracted entities")
        if res["entities"]:
            df_ent = pd.DataFrame(res["entities"])[["entity", "type", "source", "score"]]
            st.dataframe(df_ent, hide_index=True)
        else:
            st.info("No entity found.")

# ---------------------------------------------------------------------------
# Tab 3 - Batch analysis of a CSV of reviews (extended feature)
# ---------------------------------------------------------------------------
with tab_batch:
    st.write("Upload a CSV file with a **`review`** column (or use the built-in sample) to get "
             "sentiment and topic statistics for many reviews.")
    uploaded = st.file_uploader("CSV file", type=["csv"], key="csv_file")
    use_sample = st.checkbox("Use sample file data/sample_reviews.csv", value=True,
                             key="use_sample_csv")
    max_rows = st.number_input("Max reviews", 1, 500, 20, key="max_rows")
    if st.button("Run batch analysis", key="run_batch"):
        try:
            if uploaded is not None:
                df = pd.read_csv(uploaded)
            elif use_sample:
                df = pd.read_csv(config.PROJECT_ROOT / "data" / "sample_reviews.csv")
            else:
                df = None
        except Exception as exc:  # pragma: no cover - UI feedback only
            st.error(f"Cannot read CSV: {exc}")
            df = None
        if df is not None:
            if "review" not in df.columns:
                st.error("The CSV must contain a 'review' column.")
            else:
                df = df.dropna(subset=["review"]).head(int(max_rows)).reset_index(drop=True)
                sent_pipe, zs_pipe = load("sentiment"), load("zero_shot")
                rows, progress = [], st.progress(0.0)
                for i, text in enumerate(df["review"].astype(str)):
                    s = analyze_sentiment(text, pipe=sent_pipe)
                    t = detect_topics(text, threshold=topic_threshold, zs_pipe=zs_pipe)
                    a = analyze_aspects(text, use_zero_shot=False, sent_pipe=sent_pipe)
                    rows.append({"review": text, "sentiment": s["label"], "score": s["score"],
                                 "topics": "; ".join(t["topics"]),
                                 **{f"aspect_{k}": v["label"] for k, v in a["aspects"].items()}})
                    progress.progress((i + 1) / len(df))
                st.session_state["batch_result"] = pd.DataFrame(rows)

    out = st.session_state.get("batch_result")
    if out is not None:
        st.dataframe(out, hide_index=True)
        c1, c2 = st.columns(2)
        c1.write("**Sentiment distribution**")
        c1.bar_chart(out["sentiment"].value_counts())
        topic_counts = out["topics"].str.split("; ").explode()
        topic_counts = topic_counts[topic_counts.str.len() > 0].value_counts()
        c2.write("**Most mentioned topics**")
        c2.bar_chart(topic_counts)
        st.download_button("Download results (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "mytravelhelper_results.csv", "text/csv", key="download_batch")

# ---------------------------------------------------------------------------
# Tab 4 - About
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown("""
**Pipeline**: text → pre-processing (normalize, split into clauses) → Hugging Face models (CPU) →
post-processing (aspect aggregation, entity merging, thresholds) → Streamlit UI.

| Task | Model | Technique |
|---|---|---|
| Sentiment (overall + aspects) | `lxyuan/distilbert-base-multilingual-cased-sentiments-student` | text-classification |
| Intent, topics, aspect fallback | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | zero-shot-classification (NLI) |
| Entities | `Davlan/distilbert-base-multilingual-cased-ner-hrl` + regex rules | token-classification |

All models are free and run locally with the `transformers` library — no API key or credits needed.
""")
