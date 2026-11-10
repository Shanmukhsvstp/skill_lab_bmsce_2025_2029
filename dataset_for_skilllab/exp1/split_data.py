
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from datetime import datetime
import shutil

BASE = Path(__file__).resolve().parent

TRAIN = BASE / "exp1.csv"
TEST = BASE / "exp1_test.csv"

# ------------------------------------
# 1. Backup existing files
# ------------------------------------

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

shutil.copy2(TRAIN, BASE / f"exp1_backup_{timestamp}.csv")

if TEST.exists():
    shutil.copy2(TEST, BASE / f"exp1_test_backup_{timestamp}.csv")

print("Backups created.")

# ------------------------------------
# 2. Load source dataset
# ------------------------------------

df = pd.read_csv(TRAIN)

df = df.loc[
    :, ~df.columns.astype(str).str.startswith("Unnamed:")
]

df = df[["comment", "spam"]].copy()

df["comment"] = (
    df["comment"]
    .fillna("")
    .astype(str)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

df["spam"] = pd.to_numeric(
    df["spam"], errors="coerce"
)

df = df.dropna(subset=["spam"])
df = df[df["spam"].isin([0, 1])]
df["spam"] = df["spam"].astype(int)

df = df[df["comment"] != ""]

print("\nOriginal rows:", len(df))

# ------------------------------------
# 3. Normalize for duplicate detection
# ------------------------------------

df["_key"] = df["comment"].str.casefold()

# Detect conflicting labels
conflicts = df.groupby("_key")["spam"].nunique()
conflicts = conflicts[conflicts > 1]

if len(conflicts):
    print("\nERROR: Conflicting labels detected!")
    print("Conflicting comments:", len(conflicts))
    print(conflicts.head(10))
    raise SystemExit("Resolve label conflicts before splitting.")

# Remove duplicate comments
df = df.drop_duplicates(
    subset="_key",
    keep="first"
).reset_index(drop=True)

print("Unique comments:", len(df))

# ------------------------------------
# 4. Stratified 90/10 split
# ------------------------------------

train_df, test_df = train_test_split(
    df,
    test_size=0.10,
    random_state=42,
    stratify=df["spam"]
)

train_df = train_df.drop(columns="_key")
test_df = test_df.drop(columns="_key")

# ------------------------------------
# 5. Verify no leakage
# ------------------------------------

train_keys = set(
    train_df["comment"].str.casefold()
)

test_keys = set(
    test_df["comment"].str.casefold()
)

overlap = train_keys.intersection(test_keys)

assert len(overlap) == 0, "DATA LEAKAGE DETECTED!"

# ------------------------------------
# 6. Save datasets
# ------------------------------------

train_df.to_csv(
    TRAIN,
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    TEST,
    index=False,
    encoding="utf-8-sig"
)

# ------------------------------------
# 7. Print statistics
# ------------------------------------

print("\n========== FINAL DATASETS ==========")

print("\nTraining:")
print("Rows:", len(train_df))
print(train_df["spam"].value_counts())

print("\nTesting:")
print("Rows:", len(test_df))
print(test_df["spam"].value_counts())

print("\nTrain/Test overlap:", len(overlap))

print("\nTraining spam percentage:",
      round(train_df["spam"].mean() * 100, 2), "%")

print("Testing spam percentage:",
      round(test_df["spam"].mean() * 100, 2), "%")

print("\nSUCCESS! Clean datasets generated.")
