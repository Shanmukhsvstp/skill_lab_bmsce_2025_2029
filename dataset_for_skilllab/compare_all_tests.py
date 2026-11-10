
import pandas as pd
import re

FILES = {
    "E1": "exp1/exp1_test.csv",
    "E2": "exp2/exp2_test.csv",
    "E3": "exp3/exp3_test.csv"
}

def normalize(text):
    return re.sub(r"\s+", " ", str(text)).casefold().strip()

datasets = {}

for name, path in FILES.items():
    df = pd.read_csv(path)
    df["key"] = df["comment"].fillna("").map(normalize)
    datasets[name] = df

for a, b in [("E1", "E2"), ("E1", "E3"), ("E2", "E3")]:
    x = set(datasets[a]["key"])
    y = set(datasets[b]["key"])

    print(f"\n{a} vs {b}")
    print("Common comments:", len(x & y))
    print(f"Only in {a}:", len(x - y))
    print(f"Only in {b}:", len(y - x))
    print("Identical:", x == y)

# Check label consistency for common comments
for a, b in [("E1", "E2"), ("E1", "E3"), ("E2", "E3")]:
    left = datasets[a].drop_duplicates("key").set_index("key")["spam"]
    right = datasets[b].drop_duplicates("key").set_index("key")["spam"]

    common = left.index.intersection(right.index)
    conflicts = (left.loc[common] != right.loc[common]).sum()

    print(f"\n{a} vs {b} label conflicts:", conflicts)
