from ascii_gen.loader.data_loader import load_coco
from datasets import Dataset, load_dataset
from src.ascii_gen.preprocessing.ascii import image_to_ascii
import io
from PIL import Image
from ascii_gen.config import WIDTH, HEIGHT

raw_dataset = load_coco(rows_number=100000)
processed_dataset_dict = {
    "description": [],
    "ascii": [],
    "ascii_flattened": []
}

print(len(raw_dataset))

for row in raw_dataset:
    image_bytes = row["image"]
    image = Image.open(io.BytesIO(image_bytes))
    if image.size[0] % 640 == 0 and image.size[1] % 480 == 0:
        image = image.resize((WIDTH, HEIGHT))
        ascii_image = image_to_ascii(image)
        description = row["sentences"]["raw"]
        processed_dataset_dict["description"].append(description)
        processed_dataset_dict["ascii"].append(ascii_image)
        processed_dataset_dict["ascii_flattened"].append([char for line in ascii_image for char in line])

print(len(processed_dataset_dict["description"]))
processed_dataset = Dataset.from_dict(processed_dataset_dict)
processed_dataset.to_parquet("data/processed/ms-coco-processed.parquet")

# dataset = load_dataset("parquet", data_files="data/processed/ms-coco-processed.parquet")["train"]