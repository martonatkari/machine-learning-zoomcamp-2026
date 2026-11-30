"""ML Zoomcamp 2026 - Homework 8 (PyTorch, CPU reference run).

Setup (Python 3.11 environment with uv; the pinned torch wheels do not exist for very new Python versions):
    pip install uv
    uv venv --python 3.11 hw08-env
    source hw08-env/bin/activate        # Windows: hw08-env\\Scripts\\activate
    uv pip install numpy==2.3.3 Pillow==11.3.0
    uv pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
    # on macOS drop the --index-url part from the last command

Usage:
    wget https://github.com/SVizor42/ML_Zoomcamp/releases/download/straight-curly-data/data.zip
    unzip -q data.zip
    python homework-8.py --data-dir data

Writes history_baseline.json and history_augmented.json and prints the answers to Q2-Q6.
Adjust the train/test folder names below if your unzipped folder layout differs.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default="data")
parser.add_argument("--train-dir", default="train")
parser.add_argument("--eval-dir", default="test")
args = parser.parse_args()

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
BILINEAR = transforms.InterpolationMode.BILINEAR
NEAREST = transforms.InterpolationMode.NEAREST

evaluation_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

train_transform_augmented = transforms.Compose([
    transforms.Resize((200, 200), interpolation=BILINEAR),
    transforms.RandomRotation(50, interpolation=NEAREST),
    transforms.RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1), interpolation=BILINEAR),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)


train_path = os.path.join(args.data_dir, args.train_dir)
eval_path = os.path.join(args.data_dir, args.eval_dir)

train_dataset = datasets.ImageFolder(train_path, transform=evaluation_transform)
evaluation_dataset = datasets.ImageFolder(eval_path, transform=evaluation_transform)
print("classes:", train_dataset.class_to_idx, "| train:", len(train_dataset), "| eval:", len(evaluation_dataset))

loader_generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(train_dataset, batch_size=20, shuffle=True, num_workers=0, generator=loader_generator)
evaluation_loader = DataLoader(evaluation_dataset, batch_size=20, shuffle=False, num_workers=0)

model = HairModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)

n_params = sum(p.numel() for p in model.parameters())
print("Q2 total parameters:", n_params)


def run_epoch(loader, train):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device), y.to(device).float().unsqueeze(1)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5).float() == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def fit(epochs):
    h = {"train_loss": [], "train_accuracy": [], "evaluation_loss": [], "evaluation_accuracy": []}
    for epoch in range(1, epochs + 1):
        tl, ta = run_epoch(train_loader, True)
        el, ea = run_epoch(evaluation_loader, False)
        h["train_loss"].append(tl)
        h["train_accuracy"].append(ta)
        h["evaluation_loss"].append(el)
        h["evaluation_accuracy"].append(ea)
        print(f"epoch {epoch:2d} | train {tl:.4f}/{ta:.4f} | eval {el:.4f}/{ea:.4f}")
    return h


# ---- baseline ----
print("\n== baseline ==")
hist_base = fit(10)
with open("history_baseline.json", "w") as f:
    json.dump(hist_base, f, indent=2)

# ---- augmented: same model + optimizer, only the training transform changes ----
print("\n== augmented ==")
train_dataset.transform = train_transform_augmented
hist_aug = fit(10)
with open("history_augmented.json", "w") as f:
    json.dump(hist_aug, f, indent=2)

print("\nQ3 median train_accuracy (baseline):", round(float(np.median(hist_base["train_accuracy"])), 2))
print("Q4 std train_loss (baseline, ddof=0):", round(float(np.std(hist_base["train_loss"], ddof=0)), 3))
print("Q5 mean evaluation_loss (augmented):", round(float(np.mean(hist_aug["evaluation_loss"])), 3))
print("Q6 mean last-5 evaluation_accuracy (augmented):", round(float(np.mean(hist_aug["evaluation_accuracy"][-5:])), 2))
