from datasets import load_dataset, load_from_disk
import pandas as pd
from pathlib import Path
import io

def serialize_row(row):
    image = row["image"]

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")

    row["image"] = buffer.getvalue()
    return row

def load_coco(**kwargs):
    data_path = Path("data/raw/ms-coco.parquet")
    data_path.parent.mkdir(parents=True, exist_ok=True)
    
    if data_path.exists():
        return load_dataset("parquet", data_files=str(data_path), split="train")

    dataset = load_dataset(
        "bitmind/MS-COCO",
        "default",
        split="train",
        streaming=True,
    )
    rows_number = kwargs.get("rows_number") # default None
    needed_data = dataset.take(rows_number) if rows_number is not None else dataset

    import pyarrow as pa
    import pyarrow.parquet as pq

    iterator = iter(needed_data)
    first = serialize_row(next(iterator, None))

    if first is None:
        raise ValueError("Dataset is empty")

    table = pa.Table.from_pylist([first])

    with pq.ParquetWriter(data_path, table.schema) as writer:
        writer.write_table(table)

        batch = []
        for row in iterator:
            batch.append(serialize_row(row))
            if len(batch) >= 100:
                writer.write_table(pa.Table.from_pylist(batch, table.schema))
                batch.clear()

        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=table.schema))

    return load_dataset("parquet", data_files="data/raw/ms-coco.parquet", split="train")