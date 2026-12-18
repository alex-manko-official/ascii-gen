import torch
import numpy as np
from ascii_gen.config import WIDTH, HEIGHT
from ascii_gen.preprocessing.ascii import save_as_image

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

EMBEDING_DIM = embeding_model.encode('hello world!').shape[0]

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

    X = X.cpu() # the dataset is on cpu for memory economy, it is beign transfered to GPU only by bathes in the training cycle
    y = y.cpu()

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

    def forward(self, embedding):
        y = self.layers(embedding)
        y = y.reshape(-1, self.width * self.height, self.chars)
        y = self.softmax(y)
        return y

# one block that builds the ImprovementNN
# takes image and embedding of a prompt, gets features from the image with CNN, processes embedding with an MLP and combines the results with an MLP 
# then adds the predicted result to the image (residual connection) so the net only needs no predict difference

class ImprovementBlock(nn.Module):
    def __init__(self, input_dim, width, height, chars):
        super().__init__()

        self.width = width
        self.height = height
        self.chars = chars

        output_dim = width * height * chars

        # processing the image
        self.conv_layers = nn.Sequential(
            nn.Conv2d(padding=2, kernel_size=5, in_channels=chars, out_channels=chars),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(padding=1, kernel_size=3, in_channels=chars, out_channels=chars),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten()
        )

        # processing the embedding of a prompt
        self.mlp_layers = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
        )

        # combining the results
        self.final_layers = nn.Sequential(
            nn.Linear(512 + self.width  * self.height // 16 * chars, 2048),
            nn.Linear(2048, 4096),
            nn.Linear(4096, output_dim)
        )

    def forward(self, image_embedding):
        image, embedding = image_embedding
        X = torch.concatenate((self.conv_layers(image.permute(0, 3, 2, 1)), self.mlp_layers(embedding)), dim=1)

        return image + self.final_layers(X).reshape_as(image), embedding # adding result to the image is a residual connection 
        # returning embedding is a trick to easily stack blocks on after each other

# experimental improvement architecture, consists from many improvement blocks
# the idea is, that the model slightly steers an image to the prompt

class ImprovementNN(nn.Module):
    def __init__(self, input_dim, width, height, chars):
        super().__init__()

        self.width = width
        self.height = height
        self.chars = chars

        # improvement blocks
        self.layers = nn.Sequential(
            *(ImprovementBlock(input_dim, width, height, chars) for _ in range(5)) 
        )

        self.softmax = nn.Softmax(dim=-1) # dim=-1 means the demention of chars for exmaple @ - 6, . - 4 -> softmax -> @ - 0.88, . - 0.12

    def forward(self, embedding):
        #image = torch.randn(embedding.shape[0], self.width, self.height, self.chars, device=device) 
        # the idea is random starting position, like in diffusion

        image = torch.randn(embedding.shape[0], self.width, self.height, self.chars, device=device) 
        # more determination


        return self.layers((image, embedding))[0] # [0] to get only image

from torch.nn import CrossEntropyLoss
from torch.utils.data import TensorDataset, DataLoader

# training of the model
def train(model, X, y, lr, epochs, log=False):
    model.train()

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            y_pred = model(X_batch).reshape(-1, len(chars_to_analyze))
            y_true = y_batch.reshape(-1, len(chars_to_analyze)).float()

            loss = loss_fn(y_pred, y_true)

            loss.backward()

            optimizer.step()

        if log:
            if epoch % (epochs // 5) == 0:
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

    embeding = embeding.reshape(1, -1)

    img = output_to_img(model.forward(embeding), WIDTH, HEIGHT, chars_to_analyze)

    return img

if __name__ == '__main__':
    X, y = import_data()

    model = ImprovementNN(EMBEDING_DIM, WIDTH, HEIGHT, len(chars_to_analyze)).to(device)

    train(model, X, y, 0.0001, 5, log=True)

    print('Inference started, type your prompts')

    while True:
        prompt = input()

        ascii_matrix = [list(line) for line in text2img(prompt, model)]
        save_as_image(ascii_matrix, WIDTH, HEIGHT, path=f"result/{prompt}.png") 
    