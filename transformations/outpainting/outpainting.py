
import os
import hashlib
import gc

import torch
import pandas as pd


from PIL import Image, ImageFilter
from diffusers import StableDiffusionInpaintPipeline


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = r"C:\Users\prade\ai_robust\Dataset\Original"

OUTPUT_BASE_DIR = r"C:\Users\prade\ai_robust\Dataset\Transformed"

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"

START_SEED = 40001

MAX_WORK_SIZE = 512

MIN_SIZE = 256

NUM_INFERENCE_STEPS = 15

GUIDANCE_SCALE = 7.5


# ============================================================
# OUTPAINTING SETTINGS
# ============================================================

SEVERITIES = {
    "mild": {
        "expansion": 0.10,
        "strength": 0.55,
        "mask_blur": 8
    },

    "medium": {
        "expansion": 0.20,
        "strength": 0.70,
        "mask_blur": 12
    },

    "strong": {
        "expansion": 0.30,
        "strength": 0.85,
        "mask_blur": 16
    }
}


# ============================================================
# PROMPT
# ============================================================

PROMPT = (
    "photorealistic continuation of the original scene, "
    "natural continuation of the environment, realistic details, "
    "consistent lighting, consistent colors, seamless continuation, "
    "high quality photograph"
)

NEGATIVE_PROMPT = (
    "distorted, deformed, duplicate objects, unnatural objects, "
    "blurry, low quality, artifacts, unrealistic, cartoon, painting, "
    "text, watermark"
)


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.float16
else:
    DEVICE = "cpu"
    DTYPE = torch.float32

print("=" * 70)
print("AI OUTPAINTING")
print("=" * 70)
print("Device:", DEVICE)
print("Torch:", torch.__version__)

if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("=" * 70)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading existing downloaded model...")

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    use_safetensors=False
)

if DEVICE == "cuda":

    pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()

else:

    pipe = pipe.to("cpu")


print("Model loaded successfully.")


# ============================================================
# SHA256
# ============================================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:

        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# IMAGE RESIZING
# ============================================================

def resize_for_model(image):

    original_width, original_height = image.size

    scale = min(
        1.0,
        MAX_WORK_SIZE / max(original_width, original_height)
    )

    new_width = max(
        MIN_SIZE,
        int(original_width * scale)
    )

    new_height = max(
        MIN_SIZE,
        int(original_height * scale)
    )

    # Stable Diffusion works better with dimensions
    # divisible by 8.

    new_width = (new_width // 8) * 8
    new_height = (new_height // 8) * 8

    new_width = max(64, new_width)
    new_height = max(64, new_height)

    if (new_width, new_height) != image.size:

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

    return image


# ============================================================
# CREATE OUTPAINT CANVAS
# ============================================================

def create_outpaint_canvas(image, expansion):

    width, height = image.size

    horizontal_expansion = max(
        8,
        int(width * expansion)
    )

    vertical_expansion = max(
        8,
        int(height * expansion)
    )

    new_width = width + (2 * horizontal_expansion)

    new_height = height + (2 * vertical_expansion)

    # RGB canvas
    canvas = Image.new(
        "RGB",
        (new_width, new_height),
        (0, 0, 0)
    )

    # Paste original image in center
    canvas.paste(
        image,
        (horizontal_expansion, vertical_expansion)
    )

    # ========================================================
    # MASK
    # ========================================================
    #
    # Black = preserve original image
    # White = generate new content
    #

    mask = Image.new(
        "L",
        (new_width, new_height),
        255
    )

    mask.paste(
        0,
        (
            horizontal_expansion,
            vertical_expansion,
            horizontal_expansion + width,
            vertical_expansion + height
        )
    )

    return (
        canvas,
        mask,
        horizontal_expansion,
        vertical_expansion
    )


# ============================================================
# OUTPAINT ONE IMAGE
# ============================================================

def generate_outpainting(
    image,
    expansion,
    strength,
    mask_blur,
    seed
):

    original_width, original_height = image.size

    # Resize only for Stable Diffusion processing
    working_image = resize_for_model(image)

    working_width, working_height = working_image.size

    # Create expanded canvas
    (
        canvas,
        mask,
        left,
        top
    ) = create_outpaint_canvas(
        working_image,
        expansion
    )

    # Blur mask edges
    if mask_blur > 0:

        mask = mask.filter(
            ImageFilter.GaussianBlur(mask_blur)
        )

    # Generator
    generator = torch.Generator(
        device="cpu"
    ).manual_seed(seed)

    # ========================================================
    # GENERATION
    # ========================================================

    result = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        image=canvas,
        mask_image=mask,
        strength=strength,
        guidance_scale=GUIDANCE_SCALE,
        num_inference_steps=NUM_INFERENCE_STEPS,
        generator=generator
    ).images[0]

    # ========================================================
    # PRESERVE ORIGINAL CENTER
    # ========================================================

    result.paste(
        working_image,
        (left, top)
    )

    # ========================================================
    # RESTORE ORIGINAL DIMENSIONS
    # ========================================================

    result = result.resize(
        (original_width, original_height),
        Image.Resampling.LANCZOS
    )

    return result, working_width, working_height


# ============================================================
# SAVE METADATA TO EXCEL
# ============================================================

def save_metadata(rows, output_dir):

    metadata_path = os.path.join(
        output_dir,
        "metadata.xlsx"
    )

    df = pd.DataFrame(rows)

    df.to_excel(
        metadata_path,
        index=False,
        engine="openpyxl"
    )

    return metadata_path


# ============================================================
# LOAD EXISTING METADATA
# ============================================================

def load_existing_metadata(output_dir):

    metadata_path = os.path.join(
        output_dir,
        "metadata.xlsx"
    )

    if os.path.exists(metadata_path):

        try:

            df = pd.read_excel(metadata_path)

            return df.to_dict("records")

        except Exception:

            return []

    return []


# ============================================================
# MAIN PROCESSING
# ============================================================

def process_severity(
    severity_name,
    settings,
    severity_offset
):

    output_dir = os.path.join(
        OUTPUT_BASE_DIR,
        f"AIOutpainting_{severity_name}"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load previous metadata
    # --------------------------------------------------------

    metadata_rows = load_existing_metadata(
        output_dir
    )

    completed_files = set()

    for row in metadata_rows:

        if row.get("status") == "success":

            completed_files.add(
                row.get("transformed")
            )

    # --------------------------------------------------------
    # Get images
    # --------------------------------------------------------

    image_files = []

    for filename in os.listdir(INPUT_DIR):

        if filename.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        ):

            image_files.append(filename)

    image_files.sort()

    print("\n")
    print("=" * 70)
    print("SEVERITY:", severity_name)
    print("Expansion:", settings["expansion"])
    print("Strength:", settings["strength"])
    print("Mask blur:", settings["mask_blur"])
    print("=" * 70)

    # --------------------------------------------------------
    # Process images
    # --------------------------------------------------------

    for index, filename in enumerate(image_files):

        input_path = os.path.join(
            INPUT_DIR,
            filename
        )

        base_name = os.path.splitext(filename)[0]

        output_filename = (
            f"{base_name}"
            f"~AIOutpainting"
            f"~severity"
            f"~{severity_name}"
            f".png"
        )

        output_path = os.path.join(
            output_dir,
            output_filename
        )

        # ----------------------------------------------------
        # Resume support
        # ----------------------------------------------------

        if (
            output_filename in completed_files
            and os.path.exists(output_path)
        ):

            print(
                f"[{index + 1}/{len(image_files)}] "
                f"Already completed: {filename}"
            )

            continue

        print("\n" + "-" * 70)
        print(
            f"[{index + 1}/{len(image_files)}] "
            f"Processing: {filename}"
        )

        try:

            # ------------------------------------------------
            # Read image
            # ------------------------------------------------

            image = Image.open(
                input_path
            ).convert("RGB")

            original_width, original_height = image.size

            # ------------------------------------------------
            # Original hash
            # ------------------------------------------------

            original_sha256 = calculate_sha256(
                input_path
            )

            # ------------------------------------------------
            # Seed
            # ------------------------------------------------

            seed = (
                START_SEED
                + index
                + severity_offset
            )

            # ------------------------------------------------
            # Generate
            # ------------------------------------------------

            result, working_width, working_height = (
                generate_outpainting(
                    image=image,
                    expansion=settings["expansion"],
                    strength=settings["strength"],
                    mask_blur=settings["mask_blur"],
                    seed=seed
                )
            )

            # ------------------------------------------------
            # Ensure exact original dimensions
            # ------------------------------------------------

            result = result.resize(
                (
                    original_width,
                    original_height
                ),
                Image.Resampling.LANCZOS
            )

            # ------------------------------------------------
            # Save
            # ------------------------------------------------

            result.save(
                output_path,
                format="PNG"
            )

            # ------------------------------------------------
            # Verify dimensions
            # ------------------------------------------------

            saved_image = Image.open(
                output_path
            )

            transformed_width, transformed_height = (
                saved_image.size
            )

            saved_image.close()

            # ------------------------------------------------
            # Transformed hash
            # ------------------------------------------------

            transformed_sha256 = calculate_sha256(
                output_path
            )

            # ------------------------------------------------
            # Metadata
            # ------------------------------------------------

            metadata = {

                "original":
                    filename,

                "transformed":
                    output_filename,

                "transformation":
                    "AIOutpainting",

                "severity":
                    severity_name,

                "expansion":
                    settings["expansion"],

                "strength":
                    settings["strength"],

                "mask_blur":
                    settings["mask_blur"],

                "seed":
                    seed,

                "original_width":
                    original_width,

                "original_height":
                    original_height,

                "working_width":
                    working_width,

                "working_height":
                    working_height,

                "transformed_width":
                    transformed_width,

                "transformed_height":
                    transformed_height,

                "working_max_size":
                    MAX_WORK_SIZE,

                "inference_steps":
                    NUM_INFERENCE_STEPS,

                "guidance_scale":
                    GUIDANCE_SCALE,

                "device":
                    DEVICE,

                "model":
                    MODEL_ID,

                "original_sha256":
                    original_sha256,

                "transformed_sha256":
                    transformed_sha256,

                "status":
                    "success",

                "error":
                    ""
            }

            # ------------------------------------------------
            # Remove old metadata for same output
            # ------------------------------------------------

            metadata_rows = [
                row
                for row in metadata_rows
                if row.get("transformed")
                != output_filename
            ]

            metadata_rows.append(
                metadata
            )

            # ------------------------------------------------
            # SAVE EXCEL IMMEDIATELY
            # ------------------------------------------------

            metadata_path = save_metadata(
                metadata_rows,
                output_dir
            )

            print(
                "Saved:",
                output_filename
            )

            print(
                "Metadata:",
                metadata_path
            )

            print(
                "Dimensions:",
                f"{transformed_width} x {transformed_height}"
            )

            print(
                "Seed:",
                seed
            )

        except Exception as e:

            print(
                f"ERROR processing {filename}: {e}"
            )

            # ------------------------------------------------
            # Save failed image information
            # ------------------------------------------------

            failed_metadata = {

                "original":
                    filename,

                "transformed":
                    output_filename,

                "transformation":
                    "AIOutpainting",

                "severity":
                    severity_name,

                "expansion":
                    settings["expansion"],

                "strength":
                    settings["strength"],

                "mask_blur":
                    settings["mask_blur"],

                "seed":
                    (
                        START_SEED
                        + index
                        + severity_offset
                    ),

                "original_width":
                    "",

                "original_height":
                    "",

                "working_width":
                    "",

                "working_height":
                    "",

                "transformed_width":
                    "",

                "transformed_height":
                    "",

                "working_max_size":
                    MAX_WORK_SIZE,

                "inference_steps":
                    NUM_INFERENCE_STEPS,

                "guidance_scale":
                    GUIDANCE_SCALE,

                "device":
                    DEVICE,

                "model":
                    MODEL_ID,

                "original_sha256":
                    "",

                "transformed_sha256":
                    "",

                "status":
                    "failed",

                "error":
                    str(e)
            }

            metadata_rows = [
                row
                for row in metadata_rows
                if row.get("transformed")
                != output_filename
            ]

            metadata_rows.append(
                failed_metadata
            )

            save_metadata(
                metadata_rows,
                output_dir
            )

        finally:

            # Free memory after every image
            gc.collect()

            if torch.cuda.is_available():

                torch.cuda.empty_cache()


# ============================================================
# RUN ALL THREE SEVERITIES
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("STARTING AI OUTPAINTING DATASET GENERATION")
    print("=" * 70)

    os.makedirs(
        OUTPUT_BASE_DIR,
        exist_ok=True
    )

    severity_offsets = {
        "mild": 0,
        "medium": 10000,
        "strong": 20000
    }

    for severity_name, settings in SEVERITIES.items():

        process_severity(
            severity_name=severity_name,
            settings=settings,
            severity_offset=severity_offsets[
                severity_name
            ]
        )

    print("\n")
    print("=" * 70)
    print("ALL OUTPAINTING TRANSFORMATIONS COMPLETED")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
