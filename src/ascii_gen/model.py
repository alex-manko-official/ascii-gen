import torch
import numpy as np

#device selection
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

import torch.nn as nn

from sentence_transformers import SentenceTransformer

#model for embedings
embeding_model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device=device,)

from datasets import Dataset, load_dataset

#imports data from parquet and prepares it for training (uses one-hot encoding for each char in the ascii "image")
def import_data():
    data = load_dataset("parquet", data_files="data/processed/ms-coco-processed.parquet")['train']

    X = embeding_model.encode(data['description'],
        convert_to_tensor=True,
        normalize_embeddings=True,)

    y = [chars_to_matrix(ascii[0]) for ascii in data['ascii']]
#our MLP architecture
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

        self.softmax = nn.Softmax()

    def forward(self, x):
        y = self.layers(x)
        y.reshape(-1, self.width * self.height, self.chars)
        return self.softmax(y, dim=2)

from torch.nn import CrossEntropyLoss

# training of the MLP
def train(model, X, y, lr, epochs):
    optimizer = torch.optim.adam(model.parameters, lr=lr)
    loss_fn = CrossEntropyLoss()

    for epoch in range(epochs):
        optimizer.zero_grad()

        y_pred = model.forward(X)

        loss = loss_fn(y_pred, y)

        loss.backward()

        optimizer.update_weights()

# inputs matrix (width * height, len(chars_dict)) (expected output of MLP) and returns array of strings (lines of the image)
def output_to_img(matrix, width, height, chars_dict):
    chars = [chars_dict[i] for i in np.argmax(matrix, axis=1)]
    lines = [''.join(chars[i * width: (i + 1) * width]) for i in range(height)]

    return lines

def chars_to_matrix(img):
    pass
    

# function to test "output_to_img" by generating image from random matrix
def random_img(width, height, chars_dict):
    img = np.random.rand(height * width, len(chars_dict))
    lines = output_to_img(img, width, height, chars_dict)

    [print(line) for line in lines]

# generates image from prompt (model inference), not ready
def text2img(prompt):
    embeding = embeding_model(prompt)

    img = output_to_img()

import_data()