from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import csv

# =========================
# PATHS
# =========================
BASE_DIR = Path(r"C:\Users\prade\ai_robust")

ORIGINAL_EMBEDDINGS = BASE_DIR / "original_embeddings.pt"

TRANSFORMED_DIR = BASE_DIR / "Dataset" / "Transformed" / "AIInpainting_mild"

OUTPUT_CSV = BASE_DIR / "inpainting_results_cached.csv"

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

# =========================
# LOAD DINOv2
# =========================
print("Loading DINOv2...")

model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14"
)

model = model.to(device)
model.eval()

# =========================
# IMAGE PREPROCESSING
# =========================
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

# =========================
# LOAD CACHED ORIGINALS
# =========================
print("Loading cached original embeddings...")

original_embeddings = torch.load(
    ORIGINAL_EMBEDDINGS,
    map_location="cpu"
)

print("Loaded", len(original_embeddings), "original embeddings")

# =========================
# EXTRACT EMBEDDING
# =========================
def get_embedding(image_path):

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model(image_tensor)

    embedding = F.normalize(embedding, p=2, dim=1)

    return embedding.squeeze(0).cpu()

# =========================
# FIND TRANSFORMED IMAGES
# =========================
image_files = sorted([
    p for p in TRANSFORMED_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
])

print("Transformed images found:", len(image_files))

# =========================
# PROCESS
# =========================
results = []

for i, transformed_path in enumerate(image_files, start=1):

    # Example:
    # 001~AIInpainting~severity~mild.png

    parts = transformed_path.stem.split("~")

    image_id = parts[0]

    transformation = parts[1] if len(parts) > 1 else ""
    parameter = parts[2] if len(parts) > 2 else ""
    strength = parts[3] if len(parts) > 3 else ""

    # Find cached original
    if image_id not in original_embeddings:
        print("WARNING: Original embedding not found:", image_id)
        continue

    original_embedding = original_embeddings[image_id]

    # Get transformed embedding
    transformed_embedding = get_embedding(transformed_path)

    # Cosine similarity
    similarity = torch.dot(
        original_embedding,
        transformed_embedding
    ).item()

    results.append({
        "image_id": image_id,
        "transformed_file": transformed_path.name,
        "transformation": transformation,
        "parameter": parameter,
        "strength": strength,
        "cosine_similarity": similarity
    })

    if i % 10 == 0:
        print(f"Processed {i}/{len(image_files)}")

# =========================
# SAVE CSV
# =========================
with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_id",
            "transformed_file",
            "transformation",
            "parameter",
            "strength",
            "cosine_similarity"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

# =========================
# STATISTICS
# =========================
if results:

    similarities = [
        r["cosine_similarity"]
        for r in results
    ]

    tensor = torch.tensor(similarities)

    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)

    print("Pairs processed :", len(results))
    print("Mean similarity :", f"{tensor.mean():.6f}")
    print("Median similarity:", f"{tensor.median():.6f}")
    print("Minimum         :", f"{tensor.min():.6f}")
    print("Maximum         :", f"{tensor.max():.6f}")
    print("Std deviation   :", f"{tensor.std():.6f}")

    print("=" * 60)
    print("Results saved to:")
    print(OUTPUT_CSV)
    print("=" * 60)