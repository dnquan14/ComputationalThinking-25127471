# MyTravelHelper (Student ID: 25127471)

Travel assistant using free Hugging Face models running locally (`transformers`, CPU build of `torch`) and a Streamlit UI.

## Run
```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python download_models.py         # optional: pre-download models into hf_cache/
streamlit run app.py
```
Open `MyTravelHelper.ipynb` for the full report (requirements, architecture, setup, models, tests, advanced tasks, deployment).

## Structure
- `app.py` – Streamlit app (review analysis, request analysis, batch CSV analysis)
- `mytravelhelper/` – modules: `config`, `models`, `text_utils`, `sentiment` (aspect-based), `intent` (intent + entities), `topics`
- `download_models.py`, `find_models.py` – model download / search with `huggingface_hub`
- `tests/test_basic.py` – basic tests
- `data/sample_reviews.csv` – sample data

The model cache `hf_cache/` is not included; models are downloaded automatically on first run.
