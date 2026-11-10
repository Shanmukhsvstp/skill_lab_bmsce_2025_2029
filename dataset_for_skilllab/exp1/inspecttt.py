
import pandas as pd

train = pd.read_csv("exp1.csv")
test = pd.read_csv("exp1_test.csv")

for df in (train, test):
    df["comment"] = (
        df["comment"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
    )
    df["spam"] = df["spam"].astype(int)

train_counts = train.groupby("comment")["spam"].nunique()

test_counts = test.groupby("comment")["spam"].nunique()

train_comments = set(train["comment"])
test_comments = set(test["comment"])

overlap = train_comments & test_comments

print("\n========== DATASET INSPECTION ==========")

print("Train rows:", len(train))
print("Test rows:", len(test))

print("\nUnique train comments:", train["comment"].nunique())
print("Unique test comments:", test["comment"].nunique())

print("\nDuplicate train rows:", train.duplicated().sum())
print("Duplicate test rows:", test.duplicated().sum())

print("\nUnique overlapping comments:", len(overlap))

# Check whether overlapping comments have conflicting labels
conflicts = []

for comment in overlap:
    train_labels = set(
        train.loc[train["comment"] == comment, "spam"]
    )
    test_labels = set(
        test.loc[test["comment"] == comment, "spam"]
    )

    if train_labels != test_labels:
        conflicts.append(comment)

print("Overlapping comments with conflicting labels:", len(conflicts))

print("\nSample overlapping comments:")

for comment in list(overlap)[:10]:
    print("-", comment[:150])

print("\nConflicting label examples:")

for comment in conflicts[:10]:
    print(
        comment[:150],
        "TRAIN:",
        set(train.loc[train["comment"] == comment, "spam"]),
        "TEST:",
        set(test.loc[test["comment"] == comment, "spam"])
    )

print("\n========================================")
