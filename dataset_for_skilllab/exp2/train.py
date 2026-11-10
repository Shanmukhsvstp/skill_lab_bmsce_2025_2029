
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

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

TRAIN_FILE = BASE / "exp2.csv"
TEST_FILE = BASE / "exp2_test.csv"

OUTPUT_DIR = BASE / "results" / "exp2_distilbert"

MODEL_NAME = "distilbert-base-multilingual-cased"

MAX_LENGTH = 128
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


# ---------------- LOAD DATA ----------------

def load_data(path):
    df = pd.read_csv(path)

    required = {"vid_title", "comment", "spam"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{path} must contain {required}. "
            f"Found: {list(df.columns)}"
        )

    df = df[["vid_title", "comment", "spam"]].copy()

    df["vid_title"] = df["vid_title"].fillna("").astype(str)
    df["comment"] = df["comment"].fillna("").astype(str)
    df["spam"] = pd.to_numeric(df["spam"], errors="coerce")

    df = df.dropna(subset=["spam"])
    df["spam"] = df["spam"].astype(int)

    if not set(df["spam"].unique()).issubset({0, 1}):
        raise ValueError("spam must contain only 0 and 1.")

    df = df[df["comment"].str.strip() != ""].reset_index(drop=True)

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


# ---------------- TOKENIZER ----------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def make_text(row):
    title = row["vid_title"].strip()
    comment = row["comment"].strip()

    return f"Video title: {title} [SEP] Comment: {comment}"


class SpamDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = [
            make_text(row)
            for _, row in dataframe.iterrows()
        ]

        self.labels = dataframe["spam"].tolist()

        self.encodings = tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item


train_dataset = SpamDataset(train_part)
val_dataset = SpamDataset(val_part)
test_dataset = SpamDataset(test_df)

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


# ---------------- MODEL ----------------

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

model.to(DEVICE)

# Class-weighted loss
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

criterion = torch.nn.CrossEntropyLoss(
    weight=class_weights
)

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
                outputs = model(**batch)
                loss = criterion(outputs.logits, labels)

            probs = torch.softmax(
                outputs.logits.float(),
                dim=1
            )[:, 1]

            total_loss += loss.item()

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_probs = np.array(all_probs)
    y_pred = (y_probs >= 0.5).astype(int)

    metrics = {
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

    return metrics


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
            outputs = model(**batch)
            loss = criterion(outputs.logits, labels)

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

    # Save best checkpoint using validation F1
    if val_metrics["f1"] > best_f1:

        best_f1 = val_metrics["f1"]

        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)

        print("Best model checkpoint saved!")


# ---------------- FINAL TEST ----------------

print("\nLoading best checkpoint...")

model = AutoModelForSequenceClassification.from_pretrained(
    OUTPUT_DIR
).to(DEVICE)

test_metrics = evaluate(test_loader)

print("\nFINAL E2 TEST RESULTS")
print(json.dumps(test_metrics, indent=4))

with open(OUTPUT_DIR / "metrics.json", "w") as f:
    json.dump(test_metrics, f, indent=4)

print("\nClassification report:")

# Recalculate predictions for the classification report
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
            outputs = model(**batch)

        probs = torch.softmax(
            outputs.logits.float(),
            dim=1
        )[:, 1]

        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

predictions = (np.array(all_probs) >= 0.5).astype(int)

print(classification_report(
    all_labels,
    predictions,
    target_names=["Not spam", "Spam"],
    zero_division=0
))

print("\nE2 training complete!")
