import torch
import torch.nn.functional as F

from PIL import Image
from pathlib import Path
from torchvision import transforms

import csv
import time


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(
    r"C:\Users\prade\ai_robust"
)

DATASET_DIR = BASE_DIR / "Dataset"

ORIGINAL_DIR = DATASET_DIR / "Original"

TRANSFORMED_DIR = DATASET_DIR / "Transformed"

EMBEDDING_FILE = BASE_DIR / "original_embeddings.pt"

OUTPUT_CSV = BASE_DIR / "master_dinov2_results.csv"


# ============================================================
# TRANSFORMATION FOLDERS
# ============================================================

TRANSFORMATION_FOLDERS = [

    "AIDeblurring_mild",
    "AIDeblurring_medium",
    "AIDeblurring_strong",

    "AIDenoising_sigma15",
    "AIDenoising_sigma25",
    "AIDenoising_sigma50",

    "AIInpainting_mild",
    "AIInpainting_medium",
    "AIInpainting_strong",

    "AIOutpainting_mild",
    "AIOutpainting_medium",
    "AIOutpainting_strong",

    "AI_SuperResolution_mild",
    "AI_SuperResolution_medium",
    "AI_SuperResolution_strong",

    "DiffusionImg2Img_0.2",
    "DiffusionImg2Img_0.4",
    "DiffusionImg2Img_0.6"
]


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("DINOv2 FULL ROBUSTNESS EXPERIMENT")
print("=" * 70)

print("Using device:", device)


# ============================================================
# LOAD ORIGINAL EMBEDDINGS
# ============================================================

print("\nLoading cached original embeddings...")

original_embeddings = torch.load(
    EMBEDDING_FILE,
    map_location="cpu"
)

print(
    "Original embeddings loaded:",
    len(original_embeddings)
)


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

    embedding = F.normalize(
        embedding,
        p=2,
        dim=1
    )

    return embedding.squeeze(0).cpu()


# ============================================================
# PARSE TRANSFORMATION FOLDER
# ============================================================

def parse_folder_name(folder_name):

    """
    Examples:

    AIInpainting_mild
    -> transformation = AIInpainting
    -> strength = mild

    AIDenoising_sigma15
    -> transformation = AIDenoising
    -> strength = sigma15

    DiffusionImg2Img_0.2
    -> transformation = DiffusionImg2Img
    -> strength = 0.2
    """

    parts = folder_name.rsplit(
        "_",
        1
    )

    if len(parts) == 2:

        transformation = parts[0]

        strength = parts[1]

    else:

        transformation = folder_name

        strength = ""

    return transformation, strength


# ============================================================
# GET TRANSFORMED IMAGE ID
# ============================================================

def get_image_id(filename):

    """
    Example:

    001~AIInpainting~severity~mild.png

    returns:

    001
    """

    stem = Path(filename).stem

    parts = stem.split("~")

    return parts[0]


# ============================================================
# FIND IMAGE FILES
# ============================================================

def get_image_files(folder):

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    ]

    return sorted([
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in extensions
    ])


# ============================================================
# START EXPERIMENT
# ============================================================

all_results = []

experiment_start = time.time()


for folder_index, folder_name in enumerate(
    TRANSFORMATION_FOLDERS,
    start=1
):

    print("\n")
    print("=" * 70)

    print(
        f"[{folder_index}/{len(TRANSFORMATION_FOLDERS)}]"
    )

    print(
        f"Processing: {folder_name}"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Transformation information
    # --------------------------------------------------------

    transformation, folder_strength = (
        parse_folder_name(folder_name)
    )


    # --------------------------------------------------------
    # Folder path
    # --------------------------------------------------------

    folder_path = (
        TRANSFORMED_DIR /
        folder_name
    )


    if not folder_path.exists():

        print(
            "WARNING: Folder not found:",
            folder_path
        )

        continue


    # --------------------------------------------------------
    # Images
    # --------------------------------------------------------

    image_files = get_image_files(
        folder_path
    )


    print(
        "Images found:",
        len(image_files)
    )


    # --------------------------------------------------------
    # Process images
    # --------------------------------------------------------

    folder_results = []

    for image_index, transformed_path in enumerate(
        image_files,
        start=1
    ):

        image_id = get_image_id(
            transformed_path.name
        )


        # ----------------------------------------------------
        # Check original embedding
        # ----------------------------------------------------

        if image_id not in original_embeddings:

            print(
                f"WARNING: Original embedding "
                f"not found for {image_id}"
            )

            continue


        # ----------------------------------------------------
        # Original embedding
        # ----------------------------------------------------

        original_embedding = (
            original_embeddings[image_id]
        )


        # ----------------------------------------------------
        # Transformed embedding
        # ----------------------------------------------------

        transformed_embedding = (
            get_embedding(
                transformed_path
            )
        )


        # ----------------------------------------------------
        # Cosine similarity
        # ----------------------------------------------------

        similarity = torch.dot(
            original_embedding,
            transformed_embedding
        ).item()


        # ----------------------------------------------------
        # Save result
        # ----------------------------------------------------

        folder_results.append({

            "image_id":
                image_id,

            "transformed_file":
                transformed_path.name,

            "transformation":
                transformation,

            "condition":
                folder_name,

            "strength":
                folder_strength,

            "similarity":
                similarity

        })


        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if image_index % 10 == 0:

            print(
                f"  Processed "
                f"{image_index}/{len(image_files)}"
            )


    # --------------------------------------------------------
    # Add results
    # --------------------------------------------------------

    all_results.extend(
        folder_results
    )


    # --------------------------------------------------------
    # Folder summary
    # --------------------------------------------------------

    if folder_results:

        similarities = torch.tensor([

            r["similarity"]

            for r in folder_results

        ])


        print("\nFolder summary:")

        print(
            "Mean:",
            f"{similarities.mean():.6f}"
        )

        print(
            "Median:",
            f"{similarities.median():.6f}"
        )

        print(
            "Minimum:",
            f"{similarities.min():.6f}"
        )

        print(
            "Maximum:",
            f"{similarities.max():.6f}"
        )


# ============================================================
# SAVE MASTER CSV
# ============================================================

print("\n")
print("=" * 70)

print("Saving master results...")

print("=" * 70)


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
            "transformed_file",
            "transformation",
            "condition",
            "strength",
            "similarity"
        ]
    )

    writer.writeheader()

    writer.writerows(
        all_results
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

total_time = (
    time.time() -
    experiment_start
)


print("\n")
print("=" * 70)

print("FULL EXPERIMENT COMPLETED")

print("=" * 70)

print(
    "Total results:",
    len(all_results)
)

print(
    "Expected results:",
    len(TRANSFORMATION_FOLDERS) * 100
)

print(
    "Time taken:",
    f"{total_time / 60:.2f} minutes"
)

print()

print(
    "Results saved to:"
)

print(
    OUTPUT_CSV.resolve()
)

print("=" * 70)