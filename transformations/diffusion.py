import os
import csv
import torch

from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline


# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_DIR = r"C:\Users\prade\ai_robust\Dataset\Original"

TRANSFORMED_DIR = r"C:\Users\prade\ai_robust\Dataset\Transformed\DiffusionImg2Img_0.6"

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

TRANSFORMATION_NAME = "DiffusionImg2Img"

STRENGTH = 0.60

NUM_INFERENCE_STEPS = 10

GUIDANCE_SCALE = 7.5

# Starting seed.
# Each image gets a different seed.
START_SEED = 10001

# Maximum internal generation dimension.
# Final output is resized back to original dimensions.
MAX_GENERATION_SIZE = 384


# ============================================================
# PROMPT
# ============================================================

PROMPT = (
    "a realistic photograph of the same subject, "
    "preserve the main subject, pose, composition, "
    "colors and overall scene"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    TRANSFORMED_DIR,
    exist_ok=True
)


# ============================================================
# FIND ORIGINAL IMAGES
# ============================================================

extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)

files = [
    f
    for f in os.listdir(ORIGINAL_DIR)
    if f.lower().endswith(extensions)
]

files.sort()


print("=" * 70)
print("AI IMAGE BATCH TRANSFORMATION")
print("=" * 70)

print(
    f"Original directory : {ORIGINAL_DIR}"
)

print(
    f"Output directory   : {TRANSFORMED_DIR}"
)

print(
    f"Images found       : {len(files)}"
)

print(
    f"Transformation     : {TRANSFORMATION_NAME}"
)

print(
    f"Strength           : {STRENGTH}"
)

print(
    f"Steps              : {NUM_INFERENCE_STEPS}"
)

print(
    f"Guidance           : {GUIDANCE_SCALE}"
)

print("=" * 70)


if len(files) == 0:
    raise RuntimeError(
        "No images found in Original directory."
    )


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Stable Diffusion model...")

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available."
    )

print(
    "GPU:",
    torch.cuda.get_device_name(0)
)

print(
    "VRAM:",
    round(
        torch.cuda.get_device_properties(0)
        .total_memory / 1024**3,
        2
    ),
    "GB"
)


# IMPORTANT:
# Use FP32 because your GTX 1650 produced invalid
# values with the FP16 configuration.

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    use_safetensors=True,
    safety_checker=None
)

print("Model loaded.")


# ============================================================
# MEMORY OPTIMIZATION
# ============================================================

pipe.enable_attention_slicing()

if hasattr(pipe.vae, "enable_slicing"):
    pipe.vae.enable_slicing()

if hasattr(pipe.vae, "enable_tiling"):
    pipe.vae.enable_tiling()

pipe.enable_sequential_cpu_offload()

print("Memory optimization configured.")


# ============================================================
# METADATA FILE
# ============================================================

metadata_path = os.path.join(
    TRANSFORMED_DIR,
    "metadata.csv"
)

metadata_exists = os.path.exists(
    metadata_path
)

metadata_file = open(
    metadata_path,
    "a",
    newline="",
    encoding="utf-8"
)

writer = csv.writer(metadata_file)

if not metadata_exists:

    writer.writerow([
        "original",
        "transformed",
        "transformation",
        "strength",
        "steps",
        "guidance_scale",
        "seed",
        "original_width",
        "original_height",
        "generation_width",
        "generation_height"
    ])


# ============================================================
# PROCESS IMAGES
# ============================================================

successful = 0
failed = 0
skipped = 0


for index, filename in enumerate(files):

    print("\n")
    print("=" * 70)

    print(
        f"IMAGE {index + 1} / {len(files)}"
    )

    print(
        f"File: {filename}"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    input_path = os.path.join(
        ORIGINAL_DIR,
        filename
    )

    stem = os.path.splitext(
        filename
    )[0]


    output_filename = (
        f"{stem}"
        f"~{TRANSFORMATION_NAME}"
        f"~strength~{STRENGTH:.2f}"
        ".png"
    )

    output_path = os.path.join(
        TRANSFORMED_DIR,
        output_filename
    )


    # --------------------------------------------------------
    # Skip existing
    # --------------------------------------------------------

    if os.path.exists(output_path):

        print(
            "Already exists. Skipping."
        )

        skipped += 1

        continue


    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    try:

        original = Image.open(
            input_path
        ).convert("RGB")

    except Exception as e:

        print(
            "ERROR loading image:",
            e
        )

        failed += 1

        continue


    original_width, original_height = (
        original.size
    )

    print(
        f"Original size: "
        f"{original_width} x {original_height}"
    )


    # --------------------------------------------------------
    # Calculate generation size
    # --------------------------------------------------------

    scale = min(
        MAX_GENERATION_SIZE / original_width,
        MAX_GENERATION_SIZE / original_height
    )

    generation_width = int(
        original_width * scale
    )

    generation_height = int(
        original_height * scale
    )

    # Stable Diffusion requires dimensions
    # divisible by 8.

    generation_width = max(
        8,
        (generation_width // 8) * 8
    )

    generation_height = max(
        8,
        (generation_height // 8) * 8
    )

    diffusion_image = original.resize(
        (
            generation_width,
            generation_height
        ),
        Image.Resampling.LANCZOS
    )

    print(
        f"Generation size: "
        f"{generation_width} x {generation_height}"
    )


    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    seed = START_SEED + index

    print(
        f"Seed: {seed}"
    )


    generator = torch.Generator(
        device="cuda"
    ).manual_seed(seed)


    # --------------------------------------------------------
    # Generate
    # --------------------------------------------------------

    try:

        print(
            "Generating..."
        )

        with torch.inference_mode():

            result = pipe(
                prompt=PROMPT,
                image=diffusion_image,
                strength=STRENGTH,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=generator
            )

        generated = result.images[0]


    except Exception as e:

        print(
            "ERROR during generation:"
        )

        print(e)

        failed += 1

        continue


    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    generated = generated.convert(
        "RGB"
    )

    extrema = generated.getextrema()

    minimum = min(
        x[0]
        for x in extrema
    )

    maximum = max(
        x[1]
        for x in extrema
    )

    print(
        f"Pixel range: "
        f"{minimum} - {maximum}"
    )


    if maximum == 0:

        print(
            "ERROR: generated image is black."
        )

        failed += 1

        continue


    if maximum <= minimum:

        print(
            "ERROR: generated image has no variation."
        )

        failed += 1

        continue


    # --------------------------------------------------------
    # Restore original dimensions
    # --------------------------------------------------------

    generated = generated.resize(
        (
            original_width,
            original_height
        ),
        Image.Resampling.LANCZOS
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    generated.save(
        output_path,
        format="PNG"
    )

    print(
        f"Saved: {output_filename}"
    )


    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    writer.writerow([
        filename,
        output_filename,
        TRANSFORMATION_NAME,
        STRENGTH,
        NUM_INFERENCE_STEPS,
        GUIDANCE_SCALE,
        seed,
        original_width,
        original_height,
        generation_width,
        generation_height
    ])

    metadata_file.flush()

    successful += 1


# ============================================================
# CLOSE METADATA
# ============================================================

metadata_file.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("BATCH GENERATION COMPLETED")
print("=" * 70)

print(
    f"Total images : {len(files)}"
)

print(
    f"Successful   : {successful}"
)

print(
    f"Skipped      : {skipped}"
)

print(
    f"Failed       : {failed}"
)

print(
    f"Metadata     : {metadata_path}"
)

print("=" * 70)