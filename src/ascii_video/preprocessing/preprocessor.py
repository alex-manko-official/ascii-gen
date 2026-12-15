from src.ascii_video.data_loader import load_coco
from datasets import Dataset, load_dataset
from src.ascii_video.preprocessing.ascii import image_to_ascii, save_as_image
import io
from PIL import Image

raw_dataset = load_coco()
processed_dataset_dict = {
    "description": [],
    "ascii": [],
    "ascii_flattened": []
}

for row in raw_dataset:
    image_bytes = row["image"]
    image = Image.open(io.BytesIO(image_bytes))
    if image.size == (640, 480):
        image = image.resize((64, 48))
        description = row["sentences"]["raw"]
        processed_dataset_dict["description"].append(description)
        processed_dataset_dict["ascii"].append(image_to_ascii(image))
        processed_dataset_dict["ascii_flattened"].append([char for line in description for char in line])

processed_dataset = Dataset.from_dict(processed_dataset_dict)
processed_dataset.to_parquet("data/processed/ms-coco-processed.parquet")

data = load_dataset("parquet", data_files="data/processed/ms-coco-processed.parquet")

text = data["train"][10]["ascii"]

save_as_image(text)