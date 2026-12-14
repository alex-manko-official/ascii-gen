from datasets import load_dataset
import pandas as pd
from pathlib import Path

def load_data(*args, **kwargs):
    """
    Try to load from data/raw, if doesn't exist, download from hugging face
    """
    data_dir = kwargs.get("data_dir", "data/raw")
    data_files = kwargs.get("data_files", ["ms-coco.parquet"])
    try:
        dataset = load_dataset(
            "parquet",
            data_dir=data_dir,
            data_files=data_files
        )
    except:
        split = kwargs.get("split", "train")
        dataset = load_dataset(
            "bitmind/MS-COCO",
            "default",
            split=split,
            cache_dir="data/cache"
        )
        dataset.to_parquet("data/raw/ms-coco.parquet")

    return dataset