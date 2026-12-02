"""Loading of the Hugging Face pipelines (CPU only, cached in memory)."""
from __future__ import annotations

from functools import lru_cache

from . import config  # noqa: F401  (sets HF_HOME before transformers is imported)


_IGNORE_PATTERNS = [
    "*.h5", "*.msgpack", "*.onnx", "*.ot", "onnx/*",
    "tf_model*", "flax_model*", "rust_model*", "*.tflite",
]


def _resolve_model_dir(repo_id: str) -> str:
    """Return local cached snapshot path, downloading the model if absent."""
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_id=repo_id, local_files_only=True)
    except Exception:
        return snapshot_download(repo_id=repo_id, ignore_patterns=_IGNORE_PATTERNS)


@lru_cache(maxsize=None)
def get_pipeline(key: str):
    """Return a ready-to-use ``transformers`` pipeline for ``key``.

    ``key`` is one of ``config.MODELS`` (``sentiment``, ``zero_shot``, ``ner``).
    The model is downloaded into the local cache the first time and loaded from
    disk afterwards. ``device=-1`` forces CPU execution.
    """
    from transformers import pipeline

    spec = config.MODELS[key]
    model_path = _resolve_model_dir(spec["name"])
    kwargs = {}
    if spec["task"] == "token-classification":
        kwargs["aggregation_strategy"] = "simple"
    return pipeline(spec["task"], model=model_path, device=-1, **kwargs)


def download_all_models() -> dict[str, str]:
    """Download (only) the files needed by every model into the cache folder."""
    from huggingface_hub import snapshot_download

    paths = {}
    for key, spec in config.MODELS.items():
        paths[key] = snapshot_download(
            repo_id=spec["name"],
            ignore_patterns=_IGNORE_PATTERNS,
        )
    return paths
