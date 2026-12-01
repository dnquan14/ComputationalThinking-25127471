"""Download all MyTravelHelper models into the local cache folder (hf_cache/).

Usage:  python download_models.py
"""
from mytravelhelper import config
from mytravelhelper.models import download_all_models

if __name__ == "__main__":
    print(f"Cache folder: {config.CACHE_DIR}")
    for key, path in download_all_models().items():
        print(f"[OK] {key:10s} -> {config.MODELS[key]['name']}\n     {path}")
