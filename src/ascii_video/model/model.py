import torch
import numpy as np

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

import torch.nn as nn

from sentence_transformers import SentenceTransformer

embeding_model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device=device,)

texts = ["query: красный автомобиль едет по дороге"]
vectors = embeding_model.encode(
    texts,
    normalize_embeddings=False,
)


print(vectors.shape)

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
        y.reshape(-1, self.width, self.height, self.chars)
        return self.softmax(y, dim=3)
from torch.nn import CrossEntropyLoss

def train(model, X, y, lr, epochs):
    optimizer = torch.optim.adam(model.parameters, lr=lr)


    for epoch in range(epochs):
        optimizer.zero_grad()

        y_pred = model.forward(X)

        loss = CrossEntropyLoss()


def output_to_img(vector, width, height, chars_dict):
    vector.reshape(width * height, -1)
    chars = [chars_dict[i] for i in np.argmax(vector, axis=1)]
    lines = [''.join(chars[i * width: (i + 1) * width]) for i in range(height)]

    return lines

def random_img(width, height, chars_dict):
    img = np.random.rand(height * width, len(chars_dict))
    lines = output_to_img(img, width, height, chars_dict)

    [print(line) for line in lines]

def text2img(prompt):
    embeding = embeding_model(prompt)

    img = output_to_img(embeding)

random_img(10, 10, '134jhk')