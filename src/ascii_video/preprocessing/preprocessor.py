from ascii_video.loader.data_loader import load_coco
from datasets import Dataset, load_dataset
from src.ascii_video.preprocessing.ascii import image_to_ascii
import io
from PIL import Image

raw_dataset = load_coco(rows_number=1000)
processed_dataset_dict = {
    "description": [],
    "ascii": [],
    "ascii_flattened": []
}

for row in raw_dataset:
    image_bytes = row["image"]
    image = Image.open(io.BytesIO(image_bytes))
    if image.size == (640, 480):
        image = image.resize((128, 96))
        description = row["sentences"]["raw"]
        processed_dataset_dict["description"].append(description)
        processed_dataset_dict["ascii"].append(image_to_ascii(image))
        processed_dataset_dict["ascii_flattened"].append([char for line in description for char in line])

print(len(processed_dataset_dict["description"]))
processed_dataset = Dataset.from_dict(processed_dataset_dict)
processed_dataset.to_parquet("data/processed/ms-coco-processed.parquet")

# dataset = load_dataset("parquet", data_files="data/processed/ms-coco-processed.parquet")["train"]