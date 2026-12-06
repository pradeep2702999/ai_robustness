import os
import random
import numpy as np
import pandas as pd
import cv2
import torch

from transformers import AutoImageProcessor, AutoModel
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment


# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_DIR = r"C:\Users\prade\ai_robust\Dataset\Original"

TRANSFORMED_DIR = r"C:\Users\prade\ai_robust\Dataset\Transformed"

OUTPUT_FILE = r"C:\Users\prade\ai_robust\DINOv2_Evaluation.xlsx"

MODEL_NAME = "facebook/dinov2-base"

NUM_NEGATIVE_PAIRS = 500

RANDOM_SEED = 12345

# Sir's requested thresholds
THRESHOLDS = [
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0
]


# ============================================================
# START
# ============================================================

print("=" * 70)
print("DINOv2 IMAGE HASH EVALUATION")
print("=" * 70)


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():

    device = torch.device("cuda")

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "GPU memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2
        ),
        "GB"
    )

else:

    device = torch.device("cpu")

    print("GPU: Not available")
    print("Using CPU")


# ============================================================
# RANDOM SEED
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ============================================================
# CHECK DIRECTORIES
# ============================================================

if not os.path.isdir(ORIGINAL_DIR):

    raise RuntimeError(
        "Original directory does not exist:\n"
        + ORIGINAL_DIR
    )


if not os.path.isdir(TRANSFORMED_DIR):

    raise RuntimeError(
        "Transformed directory does not exist:\n"
        + TRANSFORMED_DIR
    )


# ============================================================
# LOAD DINOV2
# ============================================================

print()
print("-" * 70)
print("Loading DINOv2...")
print("-" * 70)

print("Model:", MODEL_NAME)

processor = AutoImageProcessor.from_pretrained(
    MODEL_NAME
)

model = AutoModel.from_pretrained(
    MODEL_NAME
)

model = model.to(device)

model.eval()

print("DINOv2 loaded successfully.")


# ============================================================
# DINOv2 HASH FUNCTION
# ============================================================

def dino_hash(image_path):

    """
    Generate a 768-dimensional DINOv2 embedding.

    OpenCV reads images as BGR.
    DINOv2 expects RGB.

    Returns:
        numpy array of shape (768,)
    """

    image = cv2.imread(image_path)

    if image is None:

        raise RuntimeError(
            "Could not read image:\n"
            + image_path
        )


    # --------------------------------------------------------
    # BGR -> RGB
    # --------------------------------------------------------

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # DINOv2 preprocessing
    # --------------------------------------------------------

    inputs = processor(
        images=image_rgb,
        return_tensors="pt"
    )


    # --------------------------------------------------------
    # Move input to GPU / CPU
    # --------------------------------------------------------

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }


    # --------------------------------------------------------
    # Generate embedding
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            **inputs
        )


    # --------------------------------------------------------
    # CLS token
    # --------------------------------------------------------

    embedding = outputs.last_hidden_state[
        :, 0, :
    ]


    # --------------------------------------------------------
    # L2 normalize
    # --------------------------------------------------------

    embedding = torch.nn.functional.normalize(
        embedding,
        p=2,
        dim=1
    )


    # --------------------------------------------------------
    # Convert to NumPy
    # --------------------------------------------------------

    embedding = (
        embedding
        .squeeze(0)
        .cpu()
        .numpy()
        .astype(np.float32)
    )


    # --------------------------------------------------------
    # Verify 768 dimensions
    # --------------------------------------------------------

    if embedding.shape != (768,):

        raise RuntimeError(
            "Unexpected DINOv2 hash dimension: "
            + str(embedding.shape)
        )


    return embedding


# ============================================================
# COSINE DISTANCE
# ============================================================

def cosine_distance(hash1, hash2):

    """
    Cosine distance:

        distance = 1 - cosine similarity

    Because the vectors are L2-normalized,
    their dot product is cosine similarity.
    """

    similarity = float(
        np.dot(
            hash1,
            hash2
        )
    )

    distance = 1.0 - similarity

    return distance


# ============================================================
# FIND ORIGINAL IMAGES
# ============================================================

print()
print("-" * 70)
print("Finding original images...")
print("-" * 70)

valid_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)

original_files = sorted(
    [
        filename
        for filename in os.listdir(
            ORIGINAL_DIR
        )
        if filename.lower().endswith(
            valid_extensions
        )
    ]
)


print(
    "Original images found:",
    len(original_files)
)


if len(original_files) == 0:

    raise RuntimeError(
        "No images found in:\n"
        + ORIGINAL_DIR
    )


# ============================================================
# CREATE POSITIVE PAIRS
# ============================================================

print()
print("-" * 70)
print("Creating positive pairs...")
print("-" * 70)

positive_pairs = []

missing = []


for original_filename in original_files:

    # Example:
    #
    # Cat.jpg
    #
    # becomes:
    #
    # Cat~DiffusionImg2Img~strength~0.40.png

    original_stem = os.path.splitext(
        original_filename
    )[0]


    transformed_filename = (
        original_stem
        + "~DiffusionImg2Img"
        + "~strength~0.40.png"
    )


    original_path = os.path.join(
        ORIGINAL_DIR,
        original_filename
    )


    transformed_path = os.path.join(
        TRANSFORMED_DIR,
        transformed_filename
    )


    if not os.path.exists(
        transformed_path
    ):

        missing.append(
            transformed_filename
        )

        continue


    positive_pairs.append({

        "image1_path":
            original_path,

        "image1_name":
            original_filename,

        "image2_path":
            transformed_path,

        "image2_name":
            transformed_filename,

        "label":
            1,

        "pair_type":
            "Positive"

    })


print(
    "Positive pairs:",
    len(positive_pairs)
)


if len(missing) > 0:

    print()
    print(
        "WARNING:",
        len(missing),
        "transformed images were not found."
    )

    for filename in missing[:10]:

        print(
            "Missing:",
            filename
        )


# ============================================================
# CREATE NEGATIVE PAIR CANDIDATES
# ============================================================

print()
print("-" * 70)
print("Creating negative pair candidates...")
print("-" * 70)

negative_candidates = []


for filename1 in original_files:

    stem1 = os.path.splitext(
        filename1
    )[0]


    image1_path = os.path.join(
        ORIGINAL_DIR,
        filename1
    )


    for filename2 in original_files:

        stem2 = os.path.splitext(
            filename2
        )[0]


        # Do not pair image with itself
        if stem1 == stem2:

            continue


        transformed_filename = (
            stem2
            + "~DiffusionImg2Img"
            + "~strength~0.40.png"
        )


        image2_path = os.path.join(
            TRANSFORMED_DIR,
            transformed_filename
        )


        if not os.path.exists(
            image2_path
        ):

            continue


        negative_candidates.append({

            "image1_path":
                image1_path,

            "image1_name":
                filename1,

            "image2_path":
                image2_path,

            "image2_name":
                transformed_filename,

            "label":
                0,

            "pair_type":
                "Negative"

        })


print(
    "Possible negative pairs:",
    len(negative_candidates)
)


# ============================================================
# SELECT NEGATIVE PAIRS
# ============================================================

if len(negative_candidates) <= NUM_NEGATIVE_PAIRS:

    negative_pairs = negative_candidates

else:

    negative_pairs = random.sample(
        negative_candidates,
        NUM_NEGATIVE_PAIRS
    )


print(
    "Selected negative pairs:",
    len(negative_pairs)
)


# ============================================================
# COMBINE PAIRS
# ============================================================

all_pairs = (
    positive_pairs
    +
    negative_pairs
)


# Shuffle reproducibly
random.shuffle(
    all_pairs
)


print()
print(
    "Total pairs:",
    len(all_pairs)
)


# ============================================================
# COLLECT UNIQUE IMAGES
# ============================================================

unique_images = {}


for pair in all_pairs:

    unique_images[
        pair["image1_path"]
    ] = pair["image1_name"]


    unique_images[
        pair["image2_path"]
    ] = pair["image2_name"]


print(
    "Unique images:",
    len(unique_images)
)


# ============================================================
# CALCULATE DINOv2 HASH FOR EACH IMAGE ONCE
# ============================================================

print()
print("=" * 70)
print("GENERATING DINOv2 768-D HASHES")
print("=" * 70)

hash_cache = {}

image_hash_rows = []


total_images = len(
    unique_images
)


for index, (
    image_path,
    image_name
) in enumerate(
    unique_images.items()
):

    print()
    print(
        f"[{index + 1}/{total_images}] "
        f"{image_name}"
    )


    # --------------------------------------------------------
    # Generate hash
    # --------------------------------------------------------

    embedding = dino_hash(
        image_path
    )


    # --------------------------------------------------------
    # Store in cache
    # --------------------------------------------------------

    hash_cache[
        image_path
    ] = embedding


    # --------------------------------------------------------
    # Determine image type
    # --------------------------------------------------------

    original_dir_abs = os.path.abspath(
        ORIGINAL_DIR
    )

    image_path_abs = os.path.abspath(
        image_path
    )


    try:

        common_path = os.path.commonpath(
            [
                original_dir_abs,
                image_path_abs
            ]
        )

    except ValueError:

        common_path = ""


    if common_path == original_dir_abs:

        image_type = "Original"

    else:

        image_type = "Transformed"


    # --------------------------------------------------------
    # Convert 768-D hash to Excel text
    # --------------------------------------------------------

    hash_string = "["

    hash_string += ", ".join(
        f"{float(value):.8f}"
        for value in embedding
    )

    hash_string += "]"


    # --------------------------------------------------------
    # IMPORTANT:
    # Explicitly create all five columns
    # --------------------------------------------------------

    image_hash_rows.append({

        "Image":
            str(image_name),

        "Image Type":
            str(image_type),

        "Full Path":
            str(image_path),

        "Hash Dimension":
            768,

        "DINOv2 768-D Hash":
            hash_string

    })


# ============================================================
# VERIFY IMAGE HASH DATA
# ============================================================

print()
print("-" * 70)
print("Verifying Image Hash table...")
print("-" * 70)

print(
    "Number of rows:",
    len(image_hash_rows)
)


print(
    "Columns:"
)

print(
    [
        "Image",
        "Image Type",
        "Full Path",
        "Hash Dimension",
        "DINOv2 768-D Hash"
    ]
)


# ============================================================
# CREATE PAIR RESULTS
# ============================================================

print()
print("=" * 70)
print("CALCULATING PAIR DISTANCES")
print("=" * 70)

pair_rows = []


for index, pair in enumerate(
    all_pairs
):

    print(
        f"\rPair {index + 1}/{len(all_pairs)}",
        end="",
        flush=True
    )


    hash1 = hash_cache[
        pair["image1_path"]
    ]


    hash2 = hash_cache[
        pair["image2_path"]
    ]


    distance = cosine_distance(
        hash1,
        hash2
    )


    row = {

        "Pair ID":
            index + 1,

        "Image 1":
            pair["image1_name"],

        "Image 2":
            pair["image2_name"],

        "Pair Type":
            pair["pair_type"],

        "Ground Truth":
            pair["label"],

        "Cosine Distance":
            distance

    }


    # --------------------------------------------------------
    # Test every threshold
    # --------------------------------------------------------

    for threshold in THRESHOLDS:

        threshold_text = (
            f"{threshold:.1f}"
        )


        # Sir's rule:
        #
        # distance < threshold
        #     => similar = 1
        #
        # distance >= threshold
        #     => dissimilar = 0

        if distance < threshold:

            prediction = 1

        else:

            prediction = 0


        if prediction == pair["label"]:

            correct = "Yes"

        else:

            correct = "No"


        row[
            f"{threshold_text} Prediction"
        ] = prediction


        row[
            f"{threshold_text} Correct"
        ] = correct


    pair_rows.append(
        row
    )


print()


# ============================================================
# CREATE DATAFRAMES
# ============================================================

pair_df = pd.DataFrame(
    pair_rows
)


image_hash_df = pd.DataFrame(
    image_hash_rows,

    columns=[
        "Image",
        "Image Type",
        "Full Path",
        "Hash Dimension",
        "DINOv2 768-D Hash"
    ]
)


# ============================================================
# FINAL CHECK OF IMAGE HASH COLUMNS
# ============================================================

print()
print("-" * 70)
print("Image Hash DataFrame")
print("-" * 70)

print(
    image_hash_df.columns.tolist()
)

print()

print(
    image_hash_df[
        [
            "Image",
            "Image Type",
            "Hash Dimension"
        ]
    ].head()
)


# ============================================================
# CALCULATE SUMMARY
# ============================================================

summary_rows = []


for threshold in THRESHOLDS:

    threshold_text = (
        f"{threshold:.1f}"
    )


    predictions = pair_df[
        f"{threshold_text} Prediction"
    ].to_numpy()


    labels = pair_df[
        "Ground Truth"
    ].to_numpy()


    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    TP = int(
        np.sum(
            (labels == 1)
            &
            (predictions == 1)
        )
    )


    TN = int(
        np.sum(
            (labels == 0)
            &
            (predictions == 0)
        )
    )


    FP = int(
        np.sum(
            (labels == 0)
            &
            (predictions == 1)
        )
    )


    FN = int(
        np.sum(
            (labels == 1)
            &
            (predictions == 0)
        )
    )


    total = (
        TP +
        TN +
        FP +
        FN
    )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = (
        (TP + TN) / total
        if total > 0
        else 0.0
    )


    precision = (
        TP / (TP + FP)
        if (TP + FP) > 0
        else 0.0
    )


    recall = (
        TP / (TP + FN)
        if (TP + FN) > 0
        else 0.0
    )


    f1 = (
        2 * precision * recall
        /
        (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )


    summary_rows.append({

        "Threshold":
            threshold,

        "TP":
            TP,

        "TN":
            TN,

        "FP":
            FP,

        "FN":
            FN,

        "Accuracy":
            accuracy,

        "Precision":
            precision,

        "Recall":
            recall,

        "F1 Score":
            f1

    })


summary_df = pd.DataFrame(
    summary_rows
)


# ============================================================
# DELETE OLD EXCEL FILE
# ============================================================

if os.path.exists(
    OUTPUT_FILE
):

    print()
    print(
        "Deleting previous Excel file..."
    )

    try:

        os.remove(
            OUTPUT_FILE
        )

    except PermissionError:

        raise RuntimeError(
            "Could not overwrite the Excel file.\n"
            "Please CLOSE DINOv2_Evaluation.xlsx "
            "in Excel and run the program again."
        )


# ============================================================
# WRITE EXCEL
# ============================================================

print()
print("=" * 70)
print("CREATING EXCEL WORKBOOK")
print("=" * 70)


with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl"
) as writer:

    # --------------------------------------------------------
    # Sheet 1
    # --------------------------------------------------------

    pair_df.to_excel(
        writer,
        sheet_name="Pair Results",
        index=False
    )


    # --------------------------------------------------------
    # Sheet 2
    # --------------------------------------------------------

    image_hash_df.to_excel(
        writer,
        sheet_name="Image Hashes",
        index=False
    )


    # --------------------------------------------------------
    # Sheet 3
    # --------------------------------------------------------

    summary_df.to_excel(
        writer,
        sheet_name="Summary",
        index=False
    )


# ============================================================
# OPEN WORKBOOK FOR FORMATTING
# ============================================================

workbook = load_workbook(
    OUTPUT_FILE
)


# ============================================================
# FORMAT: PAIR RESULTS
# ============================================================

sheet = workbook[
    "Pair Results"
]


# Header
for cell in sheet[1]:

    cell.font = Font(
        bold=True
    )

    cell.alignment = Alignment(
        horizontal="center"
    )


sheet.freeze_panes = "A2"


# Find distance column
distance_column = None


for cell in sheet[1]:

    if cell.value == "Cosine Distance":

        distance_column = cell.column

        break


if distance_column is not None:

    for row in range(
        2,
        sheet.max_row + 1
    ):

        sheet.cell(
            row=row,
            column=distance_column
        ).number_format = "0.000000"


# Column widths
for column_cells in sheet.columns:

    column_letter = (
        column_cells[0].column_letter
    )

    max_length = 0


    for cell in column_cells:

        try:

            max_length = max(
                max_length,
                len(str(cell.value))
            )

        except:

            pass


    sheet.column_dimensions[
        column_letter
    ].width = min(
        max(max_length + 2, 12),
        35
    )


# ============================================================
# FORMAT: IMAGE HASHES
# ============================================================

sheet = workbook[
    "Image Hashes"
]


# Header
for cell in sheet[1]:

    cell.font = Font(
        bold=True
    )

    cell.alignment = Alignment(
        horizontal="center",
        vertical="center"
    )


sheet.freeze_panes = "A2"


# Explicit column widths
sheet.column_dimensions["A"].width = 45
sheet.column_dimensions["B"].width = 18
sheet.column_dimensions["C"].width = 65
sheet.column_dimensions["D"].width = 18
sheet.column_dimensions["E"].width = 80


# Wrap long hash text
for row in range(
    2,
    sheet.max_row + 1
):

    sheet.cell(
        row=row,
        column=5
    ).alignment = Alignment(
        wrap_text=True,
        vertical="top"
    )


# ============================================================
# FORMAT: SUMMARY
# ============================================================

sheet = workbook[
    "Summary"
]


# Header
for cell in sheet[1]:

    cell.font = Font(
        bold=True
    )

    cell.alignment = Alignment(
        horizontal="center"
    )


sheet.freeze_panes = "A2"


# Metric columns
for row in range(
    2,
    sheet.max_row + 1
):

    for column in range(
        6,
        10
    ):

        sheet.cell(
            row=row,
            column=column
        ).number_format = "0.0000"


# Column widths
sheet.column_dimensions["A"].width = 15
sheet.column_dimensions["B"].width = 10
sheet.column_dimensions["C"].width = 10
sheet.column_dimensions["D"].width = 10
sheet.column_dimensions["E"].width = 10
sheet.column_dimensions["F"].width = 15
sheet.column_dimensions["G"].width = 15
sheet.column_dimensions["H"].width = 15
sheet.column_dimensions["I"].width = 15


# ============================================================
# SAVE
# ============================================================

workbook.save(
    OUTPUT_FILE
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 70)
print("EVALUATION COMPLETED")
print("=" * 70)

print()
print("Positive pairs:",
      len(positive_pairs))

print("Negative pairs:",
      len(negative_pairs))

print("Total pairs:",
      len(all_pairs))

print("Unique images:",
      len(unique_images))

print()
print("Excel file:")
print(OUTPUT_FILE)

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print(
    summary_df.to_string(
        index=False
    )
)

print()
print("=" * 70)
print("EXCEL SHEETS")
print("=" * 70)

print("1. Pair Results")
print("2. Image Hashes")
print("3. Summary")

print()
print("Image Hashes columns:")
print("1. Image")
print("2. Image Type")
print("3. Full Path")
print("4. Hash Dimension")
print("5. DINOv2 768-D Hash")

print()
print("Done.")