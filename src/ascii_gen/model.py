import torch
import numpy as np
from ascii_gen.config import WIDTH, HEIGHT

# device selection
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

import torch.nn as nn

from sentence_transformers import SentenceTransformer

# model for embedings
# shape - (384,)
embeding_model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device=device,)

EMBEDING_SIZE = embeding_model.encode('hello world!').shape[0]

from datasets import Dataset, load_dataset

# imports data from parquet and prepares it for training (encodes prompts and uses one-hot encoding for each char in the ascii "image")
def import_data():
    data = load_dataset("parquet", data_files="data/processed/ms-coco-processed.parquet")['train']

    X = embeding_model.encode(data['description'],
        convert_to_tensor=True,
        normalize_embeddings=True,)

    X = X.clone()

    y = [chars_to_matrix(ascii) for ascii in data['ascii_flattened']]
    y = torch.stack(y)

    X = X.to(device)
    y = y.to(device)

    print(f'Data imported, {X.shape[0]} objects in train')

    return X, y

# MLP architecture
class TextMLP(nn.Module):
    def __init__(self, input_dim, width, height, chars):
        super().__init__()

        self.width = width
        self.height = height
        self.chars = chars

        output_dim = width * height * chars

        self.layers = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, 4096),
            nn.ReLU(),
            nn.Linear(4096, output_dim),
        )

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        y = self.layers(x)
        y = y.reshape(-1, self.width * self.height, self.chars)
        y = self.softmax(y)
        return y

from torch.nn import CrossEntropyLoss

# training of the MLP
def train(model, X, y, lr, epochs, log=False):
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        y_pred = model.forward(X).reshape(-1, WIDTH * HEIGHT * len(chars_to_analyze))

        loss = loss_fn(y_pred, y.float())

        loss.backward()

        optimizer.step()

        if log:
            if epoch % (epochs // 10) == 0:
                print(f'Epoch: {epoch}')

# inputs matrix (width * height, len(chars_dict)) (expected output of MLP) and returns array of strings (lines of the image)
def output_to_img(matrix, width, height, chars_dict):
    ids = torch.as_tensor(matrix).argmax(dim=-1).flatten().tolist()
    chars = [chars_dict[i] for i in ids]
    lines = [''.join(chars[i * width: (i + 1) * width]) for i in range(height)]

    return lines

from ascii_gen.config import chars_to_analyze
import torch.nn.functional as F

char_to_id = {char: i for i, char in enumerate(chars_to_analyze)}

# inputs an array of symbols and returns a vector, encoding it with One-Hot encoding (used in preparing y for training)
# shape - (n_chars, #chars in the dict)
def chars_to_matrix(img):

    ids = torch.tensor(
        [char_to_id[char] for char in img],
        dtype=torch.long,
    )

    return F.one_hot(ids, num_classes=len(char_to_id)).flatten()


# function to test "output_to_img" by generating image from random matrix
def random_img(width, height, chars_dict):
    img = np.random.rand(height * width, len(chars_dict))
    lines = output_to_img(img, width, height, chars_dict)

    [print(line) for line in lines]

# generates image from prompt (model inference), not ready
def text2img(prompt, model):
    model.eval()

    embeding = torch.tensor(embeding_model.encode(prompt,
                                                  convert_to_tensor=True,
                                                  normalize_embeddings=True,
                                                  device=device))

    img = output_to_img(model.forward(embeding), WIDTH, HEIGHT, chars_to_analyze)

    return img

if __name__ == '__main__':
    X, y = import_data()

    model = TextMLP(EMBEDING_SIZE, WIDTH, HEIGHT, len(chars_to_analyze)).to(device)

    train(model, X, y, 0.01, 100, log=True)

    print('Inference started, type your prompts')

    while True:
        prompt = input()

        [print(line) for line in text2img(prompt, model)]
    