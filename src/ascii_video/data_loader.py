from datasets import load_dataset, load_from_disk
import pandas as pd
from pathlib import Path

def load_coco(**kwargs):
    cache_dir = "data/cache/"
    data_dir = "data/raw/"
    file = "ms-coco.parquet"

    rows_number = kwargs.get("rows_number", 1000)

    if Path(data_dir + file).exists():
        return load_dataset("parquet", data_files="data/raw/ms-coco.parquet")
    else:
        dataset = load_dataset(
            "bitmind/MS-COCO",
            "default",
            split=f"train[:{rows_number}]",
            cache_dir=cache_dir
        )
        dataset.to_parquet(path_or_buf=(data_dir + file))

    return dataset