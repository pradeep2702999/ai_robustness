
from pathlib import Path
from itertools import combinations
import pandas as pd
import random

# Reproducibility
SEED = 42
random.seed(SEED)

PROJECT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT / "pair_verification" / "data"

MANIFEST = DATA_DIR / "image_manifest.csv"
OUTPUT = DATA_DIR / "all_pairs.csv"

# Load image manifest
df = pd.read_csv(MANIFEST)

# Group images by source identity
groups = {}

for source_id, group in df.groupby("source_id"):
    groups[str(source_id)] = group.to_dict("records")

source_ids = sorted(groups.keys())

positive_pairs = []
negative_candidates = []

# 1. Generate positive pairs
for source_id in source_ids:

    images = groups[source_id]

    for img1, img2 in combinations(images, 2):

        positive_pairs.append({
            "image1": img1["relative_path"],
            "image2": img2["relative_path"],
            "source_id1": source_id,
            "source_id2": source_id,
            "label": 1,
            "transformation1": img1["transformation"],
            "transformation2": img2["transformation"]
        })

# 2. Generate negative pair candidates
for id1, id2 in combinations(source_ids, 2):

    images1 = groups[id1]
    images2 = groups[id2]

    for img1 in images1:
        for img2 in images2:

            negative_candidates.append({
                "image1": img1["relative_path"],
                "image2": img2["relative_path"],
                "source_id1": id1,
                "source_id2": id2,
                "label": 0,
                "transformation1": img1["transformation"],
                "transformation2": img2["transformation"]
            })

# 3. Balance negative and positive pairs
number_of_negatives = len(positive_pairs)

negative_pairs = random.sample(
    negative_candidates,
    number_of_negatives
)

# 4. Combine and shuffle
all_pairs = positive_pairs + negative_pairs

random.shuffle(all_pairs)

pairs_df = pd.DataFrame(all_pairs)

# 5. Save
pairs_df.to_csv(OUTPUT, index=False)

print("\n========== PAIR GENERATION ==========")
print("Source identities:", len(source_ids))
print("Positive pairs:", len(positive_pairs))
print("Negative pairs:", len(negative_pairs))
print("Total pairs:", len(pairs_df))

print("\nLabel distribution:")
print(pairs_df["label"].value_counts())

print("\nSaved:", OUTPUT)

# 6. Verify source identity labels
assert (
    pairs_df.loc[
        pairs_df["label"] == 1, "source_id1"
    ].values
    ==
    pairs_df.loc[
        pairs_df["label"] == 1, "source_id2"
    ].values
).all()

assert (
    pairs_df.loc[
        pairs_df["label"] == 0, "source_id1"
    ].values
    !=
    pairs_df.loc[
        pairs_df["label"] == 0, "source_id2"
    ].values
).all()

print("\nPAIR LABEL VALIDATION: PASSED")
