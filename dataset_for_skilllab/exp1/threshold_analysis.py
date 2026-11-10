
import torch
import pandas as pd
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from train import load_data, SpamDataset, SEED, DEVICE

BASE = Path(__file__).resolve().parent

MODEL_DIR = BASE / "results" / "exp1_distilbert"

# Reproduce the exact validation split
df = load_data(BASE / "exp1.csv")

df["_key"] = (
    df["comment"]
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
    .str.casefold()
)

df = df.drop_duplicates("_key").drop(
    columns="_key"
).reset_index(drop=True)

train_df, val_df = train_test_split(
    df,
    test_size=0.10,
    random_state=SEED,
    stratify=df["spam"]
)

print("Validation rows:", len(val_df))

# Load trained model
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
).to(DEVICE)

model.eval()

collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    return_tensors="pt"
)

loader = DataLoader(
    SpamDataset(val_df, tokenizer),
    batch_size=16,
    collate_fn=collator
)

# Generate probabilities
all_probs = []
all_labels = []

with torch.no_grad():

    for batch in loader:

        batch = {
            k: v.to(DEVICE)
            for k, v in batch.items()
        }

        labels = batch.pop("labels")

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):
            outputs = model(**batch)

        probs = torch.softmax(
            outputs.logits, dim=1
        )[:, 1]

        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

y_true = np.array(all_labels)
y_probs = np.array(all_probs)

# Compare thresholds
results = []

for threshold in np.arange(0.1, 0.91, 0.05):

    predictions = (
        y_probs >= threshold
    ).astype(int)

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ).tolist()
    })

results_df = pd.DataFrame(results)

print("\n========== THRESHOLD ANALYSIS ==========")

print(
    results_df[
        ["threshold", "precision", "recall", "f1"]
    ].to_string(index=False)
)

results_df.to_csv(
    BASE / "results" / "threshold_analysis.csv",
    index=False
)

print("\nSaved threshold_analysis.csv")

print("\nSpam probability distribution:")

for label, name in [(0, "Not spam"), (1, "Spam")]:
    scores = y_probs[y_true == label]

    print(f"\n{name}:")
    print("Min:", scores.min())
    print("25%:", np.percentile(scores, 25))
    print("Median:", np.median(scores))
    print("75%:", np.percentile(scores, 75))
    print("Max:", scores.max())