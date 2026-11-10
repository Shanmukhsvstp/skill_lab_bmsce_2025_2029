
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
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

from tqdm import tqdm


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "exp1.csv"
TEST_FILE = BASE_DIR / "exp1_test.csv"

MODEL_NAME = "distilbert-base-multilingual-cased"

OUTPUT_DIR = BASE_DIR / "results" / "exp1_distilbert"

EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
MAX_LENGTH = 128
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# DATA LOADING
# ==========================================

def load_data(path):

    df = pd.read_csv(path)

    # Remove accidental CSV index columns
    df = df.loc[
        :, ~df.columns.astype(str).str.startswith("Unnamed:")
    ]

    required = {"comment", "spam"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{path.name} must contain: {required}"
        )

    df = df[["comment", "spam"]].copy()

    df["comment"] = (
        df["comment"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["spam"] = pd.to_numeric(
        df["spam"], errors="coerce"
    )

    df = df.dropna(subset=["spam"])

    df = df[df["spam"].isin([0, 1])]

    df = df[df["comment"] != ""]

    df["spam"] = df["spam"].astype(int)

    return df.reset_index(drop=True)


# ==========================================
# DATASET
# ==========================================

class SpamDataset(Dataset):

    def __init__(self, dataframe, tokenizer):

        self.comments = dataframe["comment"].tolist()
        self.labels = dataframe["spam"].tolist()
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.comments)

    def __getitem__(self, idx):

        encoding = self.tokenizer(
            self.comments[idx],
            truncation=True,
            max_length=MAX_LENGTH
        )

        encoding["labels"] = self.labels[idx]

        return encoding


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(labels, probabilities):

    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),

        "precision": precision_score(
            labels, predictions, zero_division=0
        ),

        "recall": recall_score(
            labels, predictions, zero_division=0
        ),

        "f1": f1_score(
            labels, predictions, zero_division=0
        ),

        "pr_auc": average_precision_score(
            labels, probabilities
        ),

        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).tolist()
    }


# ==========================================
# EVALUATION
# ==========================================

@torch.no_grad()
def evaluate(model, loader):

    model.eval()

    all_labels = []
    all_probabilities = []

    for batch in loader:

        batch = {
            k: v.to(DEVICE)
            for k, v in batch.items()
        }

        labels = batch.pop("labels")

        outputs = model(**batch)

        probabilities = torch.softmax(
            outputs.logits, dim=1
        )[:, 1]

        all_labels.extend(labels.cpu().numpy())
        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

    return (
        np.array(all_labels),
        np.array(all_probabilities)
    )


# ==========================================
# MAIN
# ==========================================

def main():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nDevice:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Load datasets
    train_df = load_data(TRAIN_FILE)
    test_df = load_data(TEST_FILE)

    print("\nTraining dataset:", len(train_df))
    print(train_df["spam"].value_counts())

    print("\nTesting dataset:", len(test_df))
    print(test_df["spam"].value_counts())

    if train_df["spam"].nunique() != 2:
        raise ValueError("Training data must contain both classes.")

    if test_df["spam"].nunique() != 2:
        raise ValueError("Test data must contain both classes.")

    # Check exact comment overlap
    train_comments = set(
        train_df["comment"].str.casefold()
    )

    test_comments = set(
        test_df["comment"].str.casefold()
    )

    overlap = train_comments.intersection(test_comments)

    print("\nTrain/Test exact comment overlap:", len(overlap))

    if overlap:
        print("WARNING: Investigate overlapping comments!")

    # Stratified validation split
    train_part, val_part = train_test_split(
        train_df,
        test_size=0.10,
        random_state=SEED,
        stratify=train_df["spam"]
    )

    print("\nTraining rows:", len(train_part))
    print("Validation rows:", len(val_part))

    # Tokenizer
    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # Data loaders
    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt"
    )

    train_loader = DataLoader(
        SpamDataset(train_part, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=0
    )

    val_loader = DataLoader(
        SpamDataset(val_part, tokenizer),
        batch_size=BATCH_SIZE,
        collate_fn=collator,
        num_workers=0
    )

    test_loader = DataLoader(
        SpamDataset(test_df, tokenizer),
        batch_size=BATCH_SIZE,
        collate_fn=collator,
        num_workers=0
    )

    # Model
    print("\nLoading DistilBERT...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    model.to(DEVICE)

    # Class weights
    counts = np.bincount(
        train_part["spam"].values,
        minlength=2
    )

    weights = len(train_part) / (2.0 * counts)

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nClass weights:", class_weights)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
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

    best_f1 = -1

    # ======================================
    # TRAINING LOOP
    # ======================================

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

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

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(**batch)

                loss = criterion(
                    outputs.logits,
                    labels
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            scaler.step(optimizer)
            scaler.update()

            scheduler.step()

            total_loss += loss.item()

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        # Validation
        val_labels, val_probs = evaluate(
            model, val_loader
        )

        metrics = calculate_metrics(
            val_labels, val_probs
        )

        avg_loss = total_loss / len(train_loader)

        print(f"\nEpoch {epoch + 1}")
        print(f"Training Loss: {avg_loss:.4f}")
        print(f"Validation F1: {metrics['f1']:.4f}")
        print(f"Validation Precision: {metrics['precision']:.4f}")
        print(f"Validation Recall: {metrics['recall']:.4f}")
        print(f"Validation PR-AUC: {metrics['pr_auc']:.4f}")

        # Save best checkpoint
        if metrics["f1"] > best_f1:

            best_f1 = metrics["f1"]

            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)

            print("Saved new best model!")

    # ======================================
    # FINAL TEST EVALUATION
    # ======================================

    print("\nLoading best checkpoint...")

    model = AutoModelForSequenceClassification.from_pretrained(
        OUTPUT_DIR
    ).to(DEVICE)

    test_labels, test_probs = evaluate(
        model, test_loader
    )

    test_metrics = calculate_metrics(
        test_labels, test_probs
    )

    print("\n========== FINAL TEST RESULTS ==========")

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    predictions = (test_probs >= 0.5).astype(int)

    print("\nClassification Report:")

    print(
        classification_report(
            test_labels,
            predictions,
            target_names=["Not Spam", "Spam"],
            zero_division=0
        )
    )

    # Save results
    with open(
        OUTPUT_DIR / "metrics.json",
        "w"
    ) as f:

        json.dump(
            test_metrics,
            f,
            indent=4
        )

    print("\nResults saved to:", OUTPUT_DIR)
    print("Experiment 1 completed!")


if __name__ == "__main__":
    main()
