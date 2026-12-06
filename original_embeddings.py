import torch
import torch.nn.functional as F

from PIL import Image
from pathlib import Path
from torchvision import transforms


# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\prade\ai_robust\Dataset"
)

ORIGINAL_DIR = DATASET_DIR / "Original"

OUTPUT_FILE = Path(
    "original_embeddings.pt"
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

print("DINOv2 loaded.")


# ============================================================
# PREPROCESSING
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
# FIND IMAGES
# ============================================================

extensions = [
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.webp"
]


image_files = []

for extension in extensions:
    image_files.extend(
        ORIGINAL_DIR.glob(extension)
    )

image_files = sorted(image_files)


print(
    f"\nFound {len(image_files)} original images."
)


# ============================================================
# EXTRACT EMBEDDINGS
# ============================================================

embeddings = {}

print("\nExtracting embeddings...")
print("------------------------")


for index, image_path in enumerate(
    image_files,
    start=1
):

    print(
        f"[{index}/{len(image_files)}] "
        f"{image_path.name}"
    )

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


    # Normalize
    embedding = F.normalize(
        embedding,
        p=2,
        dim=1
    )


    # Store CPU tensor
    embeddings[image_path.stem] = (
        embedding.squeeze(0).cpu()
    )


# ============================================================
# SAVE
# ============================================================

torch.save(
    embeddings,
    OUTPUT_FILE
)


# ============================================================
# VERIFY
# ============================================================

print("\n")
print("=" * 60)

print("ORIGINAL EMBEDDINGS SAVED")

print("=" * 60)

print(
    "Number of embeddings:",
    len(embeddings)
)

first_key = next(
    iter(embeddings)
)

print(
    "Example image:",
    first_key
)

print(
    "Embedding shape:",
    embeddings[first_key].shape
)

print(
    "Saved file:",
    OUTPUT_FILE.resolve()
)

print("=" * 60)