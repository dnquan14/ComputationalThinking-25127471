"""Find candidate models on the Hugging Face Hub with ``huggingface_hub``.

Usage:  python find_models.py
"""
from mytravelhelper import config  # noqa: F401  (sets the cache folder)
from huggingface_hub import HfApi

api = HfApi()


def search(task: str, query: str | None = None, limit: int = 5):
    """Most downloaded models for a pipeline task (optionally filtered by text)."""
    return list(api.list_models(pipeline_tag=task, search=query, sort="downloads",
                                direction=-1, limit=limit))


def model_size_mb(repo_id: str) -> float:
    """Size of the PyTorch weights of a model (safetensors preferred)."""
    info = api.model_info(repo_id, files_metadata=True)
    files = {s.rfilename: (s.size or 0) for s in info.siblings}
    st = sum(v for k, v in files.items() if k.endswith(".safetensors"))
    pt = sum(v for k, v in files.items() if k.endswith(".bin"))
    return round((st or pt) / 1024 ** 2, 1)


if __name__ == "__main__":
    for task, query in [("text-classification", "multilingual sentiment"),
                        ("zero-shot-classification", "xnli"),
                        ("token-classification", "multilingual ner")]:
        print(f"\n=== {task} / '{query}' ===")
        for m in search(task, query):
            print(f"{m.id:70s} downloads={m.downloads}")
    print("\n=== Selected models ===")
    for key, spec in config.MODELS.items():
        info = api.model_info(spec["name"])
        print(f"{key:10s} {spec['name']:65s} task={info.pipeline_tag} "
              f"size={model_size_mb(spec['name'])} MB license={(info.card_data or {}).get('license')}")
