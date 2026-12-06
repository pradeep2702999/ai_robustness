
import os
import hashlib
import gc

import cv2
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = r"C:\Users\prade\ai_robust\Dataset\Original"

OUTPUT_BASE_DIR = r"C:\Users\prade\ai_robust\Dataset\Transformed"

# ------------------------------------------------------------
# Put your already-downloaded EDSR model here
# ------------------------------------------------------------

MODEL_PATH = r"C:\Users\prade\ai_robust\transformations\AiSuperResolution\EDSR_x2.pb"

MODEL_NAME = "EDSR_x2"

SCALE = 2


# ============================================================
# SEVERITY SETTINGS
# ============================================================
#
# EDSR produces a 2x super-resolved image.
#
# To create different transformation strengths, we blend
# the EDSR result with the original image after returning
# to the original dimensions.
#
# 0.40 = mild
# 0.70 = medium
# 1.00 = strong
#
# ============================================================

SEVERITIES = {
    "mild": {
        "blend": 0.40
    },

    "medium": {
        "blend": 0.70
    },

    "strong": {
        "blend": 1.00
    }
}


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        "\nEDSR model was not found.\n\n"
        f"Expected model path:\n{MODEL_PATH}\n\n"
        "Change MODEL_PATH at the top of super_resolution.py "
        "to the location of your EDSR_x2.pb file."
    )


# ============================================================
# LOAD EDSR MODEL
# ============================================================

print("=" * 70)
print("AI SUPER-RESOLUTION")
print("=" * 70)

print("Model:", MODEL_NAME)
print("Scale:", SCALE)
print("Model path:", MODEL_PATH)


print("\nLoading EDSR model...")

sr = cv2.dnn_superres.DnnSuperResImpl_create()

sr.readModel(MODEL_PATH)

sr.setModel(
    "edsr",
    SCALE
)

print("EDSR model loaded successfully.")


# ============================================================
# SHA256
# ============================================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# SAFE IMAGE LOADING
# ============================================================

def load_image(image_path):

    image = cv2.imread(
        image_path,
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            f"Could not read image: {image_path}"
        )

    return image


# ============================================================
# AI SUPER-RESOLUTION
# ============================================================

def generate_super_resolution(image):

    original_height, original_width = image.shape[:2]

    # --------------------------------------------------------
    # Large images can consume a lot of RAM.
    #
    # EDSR works on the complete image, so for very large
    # images we temporarily resize the image before inference.
    # --------------------------------------------------------

    MAX_INFERENCE_DIMENSION = 1024

    max_dimension = max(
        original_width,
        original_height
    )

    inference_scale = 1.0

    if max_dimension > MAX_INFERENCE_DIMENSION:

        inference_scale = (
            MAX_INFERENCE_DIMENSION
            / max_dimension
        )

        inference_width = max(
            32,
            int(original_width * inference_scale)
        )

        inference_height = max(
            32,
            int(original_height * inference_scale)
        )

        inference_image = cv2.resize(
            image,
            (
                inference_width,
                inference_height
            ),
            interpolation=cv2.INTER_AREA
        )

    else:

        inference_image = image.copy()

        inference_width = original_width
        inference_height = original_height

    # --------------------------------------------------------
    # EDSR x2
    # --------------------------------------------------------

    sr_image = sr.upsample(
        inference_image
    )

    sr_height, sr_width = sr_image.shape[:2]

    # --------------------------------------------------------
    # Resize EDSR output back to original dimensions
    # --------------------------------------------------------

    sr_original_size = cv2.resize(
        sr_image,
        (
            original_width,
            original_height
        ),
        interpolation=cv2.INTER_LANCZOS4
    )

    return (
        sr_original_size,
        inference_width,
        inference_height,
        sr_width,
        sr_height,
        inference_scale
    )


# ============================================================
# APPLY SEVERITY
# ============================================================

def apply_severity(
    original_image,
    sr_image,
    blend
):

    # --------------------------------------------------------
    # Both images have the same dimensions here.
    #
    # blend = 0.0 -> original
    # blend = 1.0 -> complete EDSR result
    # --------------------------------------------------------

    result = cv2.addWeighted(
        original_image,
        1.0 - blend,
        sr_image,
        blend,
        0
    )

    return result


# ============================================================
# SAVE METADATA
# ============================================================

def save_metadata(
    metadata_rows,
    output_dir
):

    metadata_path = os.path.join(
        output_dir,
        "metadata.xlsx"
    )

    df = pd.DataFrame(
        metadata_rows
    )

    df.to_excel(
        metadata_path,
        index=False,
        engine="openpyxl"
    )

    return metadata_path


# ============================================================
# LOAD EXISTING METADATA
# ============================================================

def load_existing_metadata(
    output_dir
):

    metadata_path = os.path.join(
        output_dir,
        "metadata.xlsx"
    )

    if not os.path.exists(
        metadata_path
    ):

        return []

    try:

        df = pd.read_excel(
            metadata_path
        )

        return df.to_dict(
            "records"
        )

    except Exception as e:

        print(
            "Warning: Could not read existing metadata.xlsx"
        )

        print(e)

        return []


# ============================================================
# PROCESS ONE SEVERITY
# ============================================================

def process_severity(
    severity_name,
    settings
):

    output_dir = os.path.join(
        OUTPUT_BASE_DIR,
        f"AI_SuperResolution_{severity_name}"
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
    # Find input images
    # --------------------------------------------------------

    image_files = []

    for filename in os.listdir(
        INPUT_DIR
    ):

        if filename.lower().endswith(
            (
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".webp"
            )
        ):

            image_files.append(
                filename
            )

    image_files.sort()

    print("\n")
    print("=" * 70)
    print(
        "SEVERITY:",
        severity_name
    )
    print(
        "Blend:",
        settings["blend"]
    )
    print("=" * 70)

    # ========================================================
    # PROCESS EACH IMAGE
    # ========================================================

    for index, filename in enumerate(
        image_files
    ):

        input_path = os.path.join(
            INPUT_DIR,
            filename
        )

        base_name = os.path.splitext(
            filename
        )[0]

        output_filename = (
            f"{base_name}"
            f"~AISuperResolution"
            f"~severity"
            f"~{severity_name}"
            f".png"
        )

        output_path = os.path.join(
            output_dir,
            output_filename
        )

        # ----------------------------------------------------
        # RESUME SUPPORT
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
            # Load original
            # ------------------------------------------------

            image = load_image(
                input_path
            )

            original_height, original_width = (
                image.shape[:2]
            )

            print(
                "Original:",
                f"{original_width} x {original_height}"
            )

            # ------------------------------------------------
            # Original SHA256
            # ------------------------------------------------

            original_sha256 = (
                calculate_sha256(
                    input_path
                )
            )

            # ------------------------------------------------
            # EDSR
            # ------------------------------------------------

            (
                sr_image,
                inference_width,
                inference_height,
                sr_width,
                sr_height,
                inference_scale
            ) = generate_super_resolution(
                image
            )

            print(
                "EDSR output:",
                f"{sr_width} x {sr_height}"
            )

            # ------------------------------------------------
            # Apply severity
            # ------------------------------------------------

            result = apply_severity(
                original_image=image,
                sr_image=sr_image,
                blend=settings["blend"]
            )

            # ------------------------------------------------
            # Explicitly restore original dimensions
            # ------------------------------------------------

            result = cv2.resize(
                result,
                (
                    original_width,
                    original_height
                ),
                interpolation=cv2.INTER_LANCZOS4
            )

            # ------------------------------------------------
            # Save PNG
            # ------------------------------------------------

            success = cv2.imwrite(
                output_path,
                result
            )

            if not success:

                raise RuntimeError(
                    "OpenCV failed to save output image."
                )

            # ------------------------------------------------
            # Verify saved image
            # ------------------------------------------------

            saved_image = cv2.imread(
                output_path,
                cv2.IMREAD_COLOR
            )

            if saved_image is None:

                raise RuntimeError(
                    "Saved image could not be reopened."
                )

            transformed_height, transformed_width = (
                saved_image.shape[:2]
            )

            del saved_image

            # ------------------------------------------------
            # Transformed SHA256
            # ------------------------------------------------

            transformed_sha256 = (
                calculate_sha256(
                    output_path
                )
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
                    "AISuperResolution",

                "severity":
                    severity_name,

                "model":
                    MODEL_NAME,

                "model_path":
                    MODEL_PATH,

                "scale":
                    SCALE,

                "blend":
                    settings["blend"],

                "original_width":
                    original_width,

                "original_height":
                    original_height,

                "inference_width":
                    inference_width,

                "inference_height":
                    inference_height,

                "sr_output_width":
                    sr_width,

                "sr_output_height":
                    sr_height,

                "transformed_width":
                    transformed_width,

                "transformed_height":
                    transformed_height,

                "inference_scale":
                    inference_scale,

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
            # Remove previous record if present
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
                "Final dimensions:",
                f"{transformed_width} x "
                f"{transformed_height}"
            )

            print(
                "Blend:",
                settings["blend"]
            )

            print(
                "Metadata:",
                metadata_path
            )

        except Exception as e:

            print(
                f"ERROR processing {filename}:"
            )

            print(e)

            # ------------------------------------------------
            # Failure metadata
            # ------------------------------------------------

            failed_metadata = {

                "original":
                    filename,

                "transformed":
                    output_filename,

                "transformation":
                    "AISuperResolution",

                "severity":
                    severity_name,

                "model":
                    MODEL_NAME,

                "model_path":
                    MODEL_PATH,

                "scale":
                    SCALE,

                "blend":
                    settings["blend"],

                "original_width":
                    "",

                "original_height":
                    "",

                "inference_width":
                    "",

                "inference_height":
                    "",

                "sr_output_width":
                    "",

                "sr_output_height":
                    "",

                "transformed_width":
                    "",

                "transformed_height":
                    "",

                "inference_scale":
                    "",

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

            gc.collect()


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("AI SUPER-RESOLUTION DATASET GENERATION")
    print("=" * 70)

    os.makedirs(
        OUTPUT_BASE_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Run all three severity levels
    # --------------------------------------------------------

    for severity_name, settings in SEVERITIES.items():

        process_severity(
            severity_name,
            settings
        )

    print("\n")
    print("=" * 70)
    print("AI SUPER-RESOLUTION COMPLETED")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
