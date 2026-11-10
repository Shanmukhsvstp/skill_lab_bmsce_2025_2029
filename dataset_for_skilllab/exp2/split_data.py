
import pandas as pd
from sklearn.model_selection import train_test_split
from datetime import datetime
from pathlib import Path
import shutil
import re

BASE = Path(__file__).resolve().parent

TRAIN_FILE = BASE / "exp2.csv"
TEST_FILE = BASE / "exp2_test.csv"

SEED = 42
TEST_SIZE = 0.10

# Check files
if not TRAIN_FILE.exists():
    raise FileNotFoundError(f"Missing: {TRAIN_FILE}")

# Back up existing files before modifying anything
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

shutil.copy2(
    TRAIN_FILE,
    BASE / f"exp2_backup_{timestamp}.csv"
)

if TEST_FILE.exists():
    shutil.copy2(
        TEST_FILE,
        BASE / f"exp2_test_backup_{timestamp}.csv"
    )

# Load data
df = pd.read_csv(TRAIN_FILE)

required = {"vid_title", "comment", "spam"}

if not required.issubset(df.columns):
    raise ValueError(f"Expected columns: {required}. Found: {list(df.columns)}")

df = df[["vid_title", "comment", "spam"]].copy()

# Clean data
df["comment"] = df["comment"].fillna("").astype(str).str.strip()
df["vid_title"] = df["vid_title"].fillna("").astype(str).str.strip()

df["spam"] = pd.to_numeric(df["spam"], errors="coerce")

df = df.dropna(subset=["spam"])
df["spam"] = df["spam"].astype(int)

if not set(df["spam"].unique()).issubset({0, 1}):
    raise ValueError("spam must contain only 0 and 1.")

df = df[df["comment"] != ""].copy()

# Normalize comments for duplicate detection
def normalize(text):
    return re.sub(r"\s+", " ", str(text)).casefold().strip()

df["comment_key"] = df["comment"].apply(normalize)

# Stop if identical comments have conflicting labels
conflicts = df.groupby("comment_key")["spam"].nunique()
conflicts = conflicts[conflicts > 1]

if len(conflicts):
    raise ValueError(
        f"Found {len(conflicts)} comments with conflicting labels. "
        "Resolve these before splitting."
    )

# Remove duplicate comments
before = len(df)
df = df.drop_duplicates(subset="comment_key", keep="first")
df = df.drop(columns=["comment_key"])

print("Duplicate rows removed:", before - len(df))
print("\nDataset distribution:")
print(df["spam"].value_counts())

# Stratified split
train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=df["spam"]
)

# Save
train_df.to_csv(TRAIN_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)

# Verify no comment overlap
train_keys = set(train_df["comment"].apply(normalize))
test_keys = set(test_df["comment"].apply(normalize))

overlap = train_keys.intersection(test_keys)

print("\n--- SPLIT COMPLETE ---")
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))
print("\nTraining distribution:")
print(train_df["spam"].value_counts())
print("\nTesting distribution:")
print(test_df["spam"].value_counts())
print("\nComment overlap:", len(overlap))

assert len(overlap) == 0

print("\nE2 dataset is ready!")
