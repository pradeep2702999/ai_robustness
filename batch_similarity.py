import torch
import torch.nn.functional as F

from PIL import Image
from pathlib import Path
from torchvision import transforms

import csv
import statistics
import re


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\prade\ai_robust\Dataset"
)

ORIGINAL_DIR = DATASET_DIR / "Original"

TRANSFORMED_DIR = DATASET_DIR / "Transformed" / "AIInpainting_mild"

OUTPUT_CSV = Path(
    "inpainting_results.csv"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# LOAD DINOv2
# ============================================================

print("\nLoading DINOv2...")

model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14"
)

model = model.to(device)
model.eval()

print("DINOv2 loaded successfully.")


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


# ============================================================
# FIND IMAGE FILES
# ============================================================

extensions = [
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.webp"
]


def get_images(folder):

    files = []

    for extension in extensions:
        files.extend(folder.glob(extension))

    return files


# ============================================================
# EXTRACT ORIGINAL IMAGE ID
# ============================================================

def get_original_id(filename):

    """
    Examples:

    001.jpg
    -> 001

    025.png
    -> 025
    """

    stem = Path(filename).stem

    return stem.split("~")[0]


# ============================================================
# EXTRACT TRANSFORMATION INFORMATION
# ============================================================

def parse_transformed_filename(filename):

    """
    Example:

    001~AIInpainting~severity~medium.jpg

    Returns:

    image_id     = 001
    transformation = AIInpainting
    parameter     = severity
    strength     = medium
    """

    stem = Path(filename).stem

    parts = stem.split("~")

    if len(parts) < 4:

        raise ValueError(
            f"Unexpected filename format: {filename}"
        )

    image_id = parts[0]

    transformation = parts[1]

    parameter = parts[2]

    strength = parts[3]

    return (
        image_id,
        transformation,
        parameter,
        strength
    )


# ============================================================
# CREATE ORIGINAL IMAGE DICTIONARY
# ============================================================

original_files = get_images(
    ORIGINAL_DIR
)

original_dict = {}

for file in original_files:

    image_id = get_original_id(
        file.name
    )

    original_dict[image_id] = file


print("\nOriginal images found:",
      len(original_dict))


# ============================================================
# FIND TRANSFORMED IMAGES
# ============================================================

transformed_files = get_images(
    TRANSFORMED_DIR
)

print(
    "Transformed images found:",
    len(transformed_files)
)


# ============================================================
# EMBEDDING FUNCTION
# ============================================================

def get_embedding(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    image_tensor = transform(
        image
    )

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)

    with torch.no_grad():

        embedding = model(
            image_tensor
        )

    # L2 normalize
    embedding = F.normalize(
        embedding,
        p=2,
        dim=1
    )

    return embedding


# ============================================================
# PROCESS TRANSFORMED IMAGES
# ============================================================

results = []

print("\nStarting comparison...")
print("-----------------------")


for index, transformed_path in enumerate(
    transformed_files,
    start=1
):

    # --------------------------------------------------------
    # Parse transformed filename
    # --------------------------------------------------------

    (
        image_id,
        transformation,
        parameter,
        strength
    ) = parse_transformed_filename(
        transformed_path.name
    )


    # --------------------------------------------------------
    # Find corresponding original
    # --------------------------------------------------------

    if image_id not in original_dict:

        print(
            f"WARNING: Original image "
            f"{image_id} not found."
        )

        continue


    original_path = original_dict[
        image_id
    ]


    # --------------------------------------------------------
    # Print progress
    # --------------------------------------------------------

    print(
        f"[{index}/{len(transformed_files)}] "
        f"{transformed_path.name}"
    )


    # --------------------------------------------------------
    # Extract embeddings
    # --------------------------------------------------------

    original_embedding = get_embedding(
        original_path
    )

    transformed_embedding = get_embedding(
        transformed_path
    )


    # --------------------------------------------------------
    # Cosine similarity
    # --------------------------------------------------------

    similarity = torch.sum(
        original_embedding *
        transformed_embedding,
        dim=1
    ).item()


    # --------------------------------------------------------
    # Store result
    # --------------------------------------------------------

    results.append({

        "image_id": image_id,

        "original_image":
            original_path.name,

        "transformed_image":
            transformed_path.name,

        "transformation":
            transformation,

        "parameter":
            parameter,

        "strength":
            strength,

        "similarity":
            similarity

    })


# ============================================================
# CHECK RESULTS
# ============================================================

if len(results) == 0:

    raise RuntimeError(
        "No valid image pairs were processed."
    )


# ============================================================
# SAVE CSV
# ============================================================

with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_id",
            "original_image",
            "transformed_image",
            "transformation",
            "parameter",
            "strength",
            "similarity"
        ]
    )

    writer.writeheader()

    writer.writerows(results)


# ============================================================
# STATISTICS
# ============================================================

similarities = [

    result["similarity"]

    for result in results

]


mean_similarity = statistics.mean(
    similarities
)

median_similarity = statistics.median(
    similarities
)

minimum_similarity = min(
    similarities
)

maximum_similarity = max(
    similarities
)

std_similarity = statistics.stdev(
    similarities
) if len(similarities) > 1 else 0


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")

print("=" * 60)

print("DINOv2 BATCH SIMILARITY RESULTS")

print("=" * 60)

print(
    f"Pairs processed : {len(results)}"
)

print(
    f"Mean similarity  : "
    f"{mean_similarity:.6f}"
)

print(
    f"Median similarity: "
    f"{median_similarity:.6f}"
)

print(
    f"Minimum          : "
    f"{minimum_similarity:.6f}"
)

print(
    f"Maximum          : "
    f"{maximum_similarity:.6f}"
)

print(
    f"Std deviation    : "
    f"{std_similarity:.6f}"
)

print("=" * 60)

print(
    f"\nCSV saved to:"
    f"\n{OUTPUT_CSV.resolve()}"
)