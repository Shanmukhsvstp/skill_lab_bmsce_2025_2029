
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)
from sklearn.utils.class_weight import compute_class_weight

from tqdm import tqdm


# ---------------- CONFIG ----------------

BASE = Path(__file__).resolve().parent

TRAIN_FILE = BASE / "exp3.csv"
TEST_FILE = BASE / "exp3_test.csv"

OUTPUT_DIR = BASE / "results" / "exp3_dual_distilbert"

MODEL_NAME = "distilbert-base-multilingual-cased"

# Keep the total token budget comparable to E2's 128
TITLE_MAX_LENGTH = 48
COMMENT_MAX_LENGTH = 80

BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- REPRODUCIBILITY ----------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ---------------- DATA ----------------

def load_data(path):
    df = pd.read_csv(path)

    required = {"vid_title", "comment", "spam"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Expected columns: {required}. Found: {list(df.columns)}"
        )

    df = df[["vid_title", "comment", "spam"]].copy()

    df["vid_title"] = df["vid_title"].fillna("").astype(str).str.strip()
    df["comment"] = df["comment"].fillna("").astype(str).str.strip()
    df["spam"] = pd.to_numeric(df["spam"], errors="coerce")

    df = df.dropna(subset=["spam"])
    df["spam"] = df["spam"].astype(int)

    if not set(df["spam"].unique()).issubset({0, 1}):
        raise ValueError("spam must contain only 0 and 1.")

    df = df[df["comment"] != ""].reset_index(drop=True)

    return df


train_df = load_data(TRAIN_FILE)
test_df = load_data(TEST_FILE)

print("\nTraining dataset:", len(train_df))
print(train_df["spam"].value_counts())

print("\nTesting dataset:", len(test_df))
print(test_df["spam"].value_counts())


# ---------------- VALIDATION SPLIT ----------------

train_part, val_part = train_test_split(
    train_df,
    test_size=0.10,
    random_state=SEED,
    stratify=train_df["spam"]
)

train_part = train_part.reset_index(drop=True)
val_part = val_part.reset_index(drop=True)

print("\nActual training rows:", len(train_part))
print("Validation rows:", len(val_part))


# ---------------- TOKENIZERS ----------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


class DualInputDataset(Dataset):

    def __init__(self, dataframe):
        self.titles = tokenizer(
            dataframe["vid_title"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=TITLE_MAX_LENGTH,
            return_tensors="pt"
        )

        self.comments = tokenizer(
            dataframe["comment"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=COMMENT_MAX_LENGTH,
            return_tensors="pt"
        )

        self.labels = dataframe["spam"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return {
            "title_input_ids": self.titles["input_ids"][index],
            "title_attention_mask": self.titles["attention_mask"][index],

            "comment_input_ids": self.comments["input_ids"][index],
            "comment_attention_mask": self.comments["attention_mask"][index],

            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


train_dataset = DualInputDataset(train_part)
val_dataset = DualInputDataset(val_part)
test_dataset = DualInputDataset(test_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ---------------- DUAL INPUT MODEL ----------------

class DualDistilBERT(nn.Module):

    def __init__(self, model_name):
        super().__init__()

        # One shared encoder for both inputs
        self.encoder = AutoModel.from_pretrained(model_name)

        hidden_size = self.encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),

            nn.Linear(hidden_size * 2, 512),
            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(512, 2)
        )

    def forward(
        self,
        title_input_ids,
        title_attention_mask,
        comment_input_ids,
        comment_attention_mask
    ):

        # Encode title
        title_output = self.encoder(
            input_ids=title_input_ids,
            attention_mask=title_attention_mask
        )

        title_embedding = title_output.last_hidden_state[:, 0, :]

        # Encode comment using the SAME encoder
        comment_output = self.encoder(
            input_ids=comment_input_ids,
            attention_mask=comment_attention_mask
        )

        comment_embedding = comment_output.last_hidden_state[:, 0, :]

        # Feature fusion
        combined = torch.cat(
            [title_embedding, comment_embedding],
            dim=1
        )

        return self.classifier(combined)


model = DualDistilBERT(MODEL_NAME).to(DEVICE)


# ---------------- LOSS AND OPTIMIZER ----------------

classes = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_part["spam"].values
)

class_weights = torch.tensor(
    weights,
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

total_steps = len(train_loader) * EPOCHS

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(total_steps * 0.1),
    num_training_steps=total_steps
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)


# ---------------- EVALUATION ----------------

def evaluate(loader):

    model.eval()

    all_labels = []
    all_probs = []

    total_loss = 0

    with torch.no_grad():

        for batch in loader:

            batch = {
                k: v.to(DEVICE)
                for k, v in batch.items()
            }

            labels = batch.pop("labels")

            with torch.amp.autocast(
                "cuda",
                enabled=(DEVICE.type == "cuda")
            ):
                logits = model(**batch)
                loss = criterion(logits, labels)

            probs = torch.softmax(
                logits.float(),
                dim=1
            )[:, 1]

            total_loss += loss.item()

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_probs = np.array(all_probs)
    y_pred = (y_probs >= 0.5).astype(int)

    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "pr_auc": average_precision_score(y_true, y_probs),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred
        ).tolist()
    }


# ---------------- TRAINING ----------------

best_f1 = -1

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for batch in progress:

        batch = {
            k: v.to(DEVICE)
            for k, v in batch.items()
        }

        labels = batch.pop("labels")

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            "cuda",
            enabled=(DEVICE.type == "cuda")
        ):
            logits = model(**batch)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    val_metrics = evaluate(val_loader)

    print(f"\nEpoch {epoch + 1} results:")
    print("Training loss:", running_loss / len(train_loader))
    print(json.dumps(val_metrics, indent=4))

    if val_metrics["f1"] > best_f1:

        best_f1 = val_metrics["f1"]

        torch.save(
            model.state_dict(),
            OUTPUT_DIR / "best_model.pt"
        )

        print("Best model checkpoint saved!")


# ---------------- FINAL TEST ----------------

print("\nLoading best checkpoint...")

model.load_state_dict(
    torch.load(
        OUTPUT_DIR / "best_model.pt",
        map_location=DEVICE,
        weights_only=True
    )
)

test_metrics = evaluate(test_loader)

print("\nFINAL E3 TEST RESULTS")
print(json.dumps(test_metrics, indent=4))

with open(OUTPUT_DIR / "metrics.json", "w") as f:
    json.dump(test_metrics, f, indent=4)


# Classification report
model.eval()

all_labels = []
all_probs = []

with torch.no_grad():

    for batch in test_loader:

        batch = {
            k: v.to(DEVICE)
            for k, v in batch.items()
        }

        labels = batch.pop("labels")

        with torch.amp.autocast(
            "cuda",
            enabled=(DEVICE.type == "cuda")
        ):
            logits = model(**batch)

        probs = torch.softmax(
            logits.float(),
            dim=1
        )[:, 1]

        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

predictions = (np.array(all_probs) >= 0.5).astype(int)

print("\nClassification report:")

print(classification_report(
    all_labels,
    predictions,
    target_names=["Not spam", "Spam"],
    zero_division=0
))

print("\nE3 training complete!")
