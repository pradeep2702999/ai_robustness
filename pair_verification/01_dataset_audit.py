
from pathlib import Path
import csv
import re
from collections import Counter

PROJECT = Path(__file__).resolve().parent.parent
ORIGINAL_DIR = PROJECT / "Dataset" / "original"
TRANSFORMED_DIR = PROJECT / "Dataset" / "Transformed"

OUTPUT_DIR = PROJECT / "pair_verification" / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

def get_images(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

# Original image IDs
original_images = get_images(ORIGINAL_DIR)
original_ids = {}

for image in original_images:
    image_id = image.stem

    if image_id in original_ids:
        raise ValueError(f"Duplicate original ID: {image_id}")

    original_ids[image_id] = image

manifest = []
summary = []

# Add originals
for image_id, image in original_ids.items():
    manifest.append({
        "source_id": image_id,
        "filename": image.name,
        "role": "original",
        "transformation": "none",
        "relative_path": image.relative_to(PROJECT).as_posix()
    })

# Process transformed images
for folder in sorted(TRANSFORMED_DIR.iterdir()):

    if not folder.is_dir():
        continue

    images = get_images(folder)
    found_ids = []

    for image in images:

        # Extract leading numeric ID
        match = re.match(r"^(\d+)", image.stem)

        if not match:
            print("WARNING: Cannot identify image ID:", image.name)
            continue

        image_id = match.group(1)

        if image_id not in original_ids:
            print("WARNING: Unknown source ID:", image.name)
            continue

        found_ids.append(image_id)

        manifest.append({
            "source_id": image_id,
            "filename": image.name,
            "role": "transformed",
            "transformation": folder.name,
            "relative_path": image.relative_to(PROJECT).as_posix()
        })

    duplicates = [
        image_id for image_id, count
        in Counter(found_ids).items() if count > 1
    ]

    found_set = set(found_ids)
    missing = set(original_ids) - found_set
    unmatched = found_set - set(original_ids)

    summary.append({
        "transformation": folder.name,
        "image_count": len(images),
        "matching_count": len(found_set & set(original_ids)),
        "missing_count": len(missing),
        "unmatched_count": len(unmatched),
        "duplicate_ids": len(duplicates)
    })

    print(f"\n{folder.name}")
    print("Images:", len(images))
    print("Matched IDs:", len(found_set))
    print("Missing IDs:", len(missing))
    print("Duplicate IDs:", len(duplicates))

# Save corrected manifest
manifest_file = OUTPUT_DIR / "image_manifest.csv"

with open(manifest_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=manifest[0].keys())
    writer.writeheader()
    writer.writerows(manifest)

# Save corrected summary
summary_file = OUTPUT_DIR / "audit_summary.csv"

with open(summary_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("\n========== FINAL AUDIT ==========")
print("Original images:", len(original_images))
print("Transformation folders:", len(summary))
print("Manifest records:", len(manifest))
print("Total transformed images:", sum(s["image_count"] for s in summary))
print("Manifest saved:", manifest_file)
print("Summary saved:", summary_file)

# Final validation
all_valid = all(
    s["matching_count"] == len(original_ids)
    and s["missing_count"] == 0
    and s["unmatched_count"] == 0
    and s["duplicate_ids"] == 0
    for s in summary
)

print("\nDATASET STATUS:", "VALID" if all_valid else "REQUIRES REVIEW")
