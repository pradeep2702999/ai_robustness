
from pathlib import Path
from itertools import combinations
import pandas as pd
import random

# -----------------------------
# CONFIGURATION
# -----------------------------
SEED = 42
random.seed(SEED)

PROJECT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT / "pair_verification" / "data"

MANIFEST_PATH = DATA_DIR / "image_manifest.csv"

# Load IDs as strings to preserve values such as 001
df = pd.read_csv(MANIFEST_PATH, dtype={"source_id": str})

# -----------------------------
# VALIDATE MANIFEST
# -----------------------------
required_columns = {
    "source_id", "relative_path", "role", "transformation"
}

if not required_columns.issubset(df.columns):
    raise ValueError("Manifest is missing required columns.")

groups = {
    str(source_id): group.to_dict("records")
    for source_id, group in df.groupby("source_id")
}

source_ids = sorted(groups)

if len(source_ids) != 100:
    raise ValueError(
        f"Expected 100 source identities, found {len(source_ids)}"
    )

# Verify every identity has 19 records
for source_id, records in groups.items():

    if len(records) != 19:
        raise ValueError(
            f"Identity {source_id} has {len(records)} records, expected 19"
        )

    originals = [
        r for r in records if r["role"] == "original"
    ]

    if len(originals) != 1:
        raise ValueError(
            f"Identity {source_id} must have exactly one original"
        )

# Verify files exist
missing_files = [
    r["relative_path"]
    for records in groups.values()
    for r in records
    if not (PROJECT / r["relative_path"]).is_file()
]

if missing_files:
    raise FileNotFoundError(
        f"{len(missing_files)} files are missing. "
        f"First examples: {missing_files[:5]}"
    )

# -----------------------------
# SPLIT SOURCE IDENTITIES FIRST
# -----------------------------
random.shuffle(source_ids)

train_ids = source_ids[:70]
val_ids = source_ids[70:85]
test_ids = source_ids[85:100]

splits = {
    "train": train_ids,
    "validation": val_ids,
    "test": test_ids
}

# Save identity assignments
split_rows = []

for split_name, ids in splits.items():
    for source_id in ids:
        split_rows.append({
            "source_id": source_id,
            "split": split_name
        })

pd.DataFrame(split_rows).to_csv(
    DATA_DIR / "identity_splits.csv",
    index=False
)

# -----------------------------
# PAIR GENERATION FUNCTION
# -----------------------------
def generate_pairs(identity_list, split_name):

    positive_pairs = []
    negative_pairs = []

    # Positive pairs: same source identity
    for source_id in identity_list:

        images = groups[source_id]

        for img1, img2 in combinations(images, 2):

            positive_pairs.append({
                "image1": img1["relative_path"],
                "image2": img2["relative_path"],
                "source_id1": source_id,
                "source_id2": source_id,
                "transformation1": img1["transformation"],
                "transformation2": img2["transformation"],
                "label": 1,
                "split": split_name
            })

    # Negative pairs: different source identities
    # Sample without creating millions of candidates
    target = len(positive_pairs)

    identity_set = set(identity_list)
    used_pairs = set()

    while len(negative_pairs) < target:

        id1, id2 = random.sample(identity_list, 2)

        img1 = random.choice(groups[id1])
        img2 = random.choice(groups[id2])

        # Avoid duplicate unordered image pairs
        pair_key = tuple(sorted([
            img1["relative_path"],
            img2["relative_path"]
        ]))

        if pair_key in used_pairs:
            continue

        used_pairs.add(pair_key)

        negative_pairs.append({
            "image1": img1["relative_path"],
            "image2": img2["relative_path"],
            "source_id1": id1,
            "source_id2": id2,
            "transformation1": img1["transformation"],
            "transformation2": img2["transformation"],
            "label": 0,
            "split": split_name
        })

    # Combine and shuffle
    pairs = positive_pairs + negative_pairs
    random.shuffle(pairs)

    result = pd.DataFrame(pairs)

    # Validate labels
    assert (
        result.loc[result.label == 1, "source_id1"]
        ==
        result.loc[result.label == 1, "source_id2"]
    ).all()

    assert (
        result.loc[result.label == 0, "source_id1"]
        !=
        result.loc[result.label == 0, "source_id2"]
    ).all()

    return result

# -----------------------------
# GENERATE INDEPENDENT PAIR SETS
# -----------------------------
results = {}

for split_name, ids in splits.items():

    print(f"\nGenerating {split_name} pairs...")

    pairs = generate_pairs(ids, split_name)

    output_file = DATA_DIR / f"{split_name}_pairs.csv"
    pairs.to_csv(output_file, index=False)

    results[split_name] = pairs

    print("Source identities:", len(ids))
    print("Positive pairs:", int((pairs.label == 1).sum()))
    print("Negative pairs:", int((pairs.label == 0).sum()))
    print("Total pairs:", len(pairs))
    print("Saved:", output_file)

# -----------------------------
# LEAKAGE VALIDATION
# -----------------------------
train_set = set(train_ids)
val_set = set(val_ids)
test_set = set(test_ids)

assert train_set.isdisjoint(val_set)
assert train_set.isdisjoint(test_set)
assert val_set.isdisjoint(test_set)

print("\n========== FINAL VALIDATION ==========")
print("Training identities:", len(train_set))
print("Validation identities:", len(val_set))
print("Testing identities:", len(test_set))
print("Identity leakage: NONE")
print("Pair labels: VALID")
print("Dataset splitting: SUCCESSFUL")
