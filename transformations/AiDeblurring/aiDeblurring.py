
import os
import sys
import csv
import hashlib
import urllib.request
import subprocess
import importlib

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_DIR = r"C:\Users\prade\ai_robust\Dataset\Original"

TRANSFORMED_BASE_DIR = (
    r"C:\Users\prade\ai_robust\Dataset\Transformed"
)

TRANSFORMATION_NAME = "AIDeblurring"

# ============================================================
# THREE BLUR SEVERITIES
# ============================================================

SEVERITIES = {
    "mild": 7,
    "medium": 15,
    "strong": 25
}

# Random seed
START_SEED = 30001

# ============================================================
# GPU / TILE SETTINGS
# ============================================================

# GTX 1650 4GB
TILE_SIZE = 256
TILE_OVERLAP = 32

# Keep False for maximum compatibility with GTX 1650
USE_FP16 = False

# ============================================================
# MODEL
# ============================================================

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    SCRIPT_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "motion_deblurring.pth"
)

MODEL_URL = (
    "https://github.com/swz30/Restormer/releases/"
    "download/v1.0/motion_deblurring.pth"
)

ARCH_DIR = os.path.join(
    SCRIPT_DIR,
    "restormer_arch"
)

ARCH_FILE = os.path.join(
    ARCH_DIR,
    "restormer_arch.py"
)

ARCH_URL = (
    "https://raw.githubusercontent.com/"
    "swz30/Restormer/main/basicsr/models/archs/"
    "restormer_arch.py"
)


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():

    DEVICE = torch.device("cuda")

    print("CUDA GPU detected.")

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

else:

    DEVICE = torch.device("cpu")

    print(
        "CUDA not available. Using CPU."
    )

print(
    "Device:",
    DEVICE
)

print()


# ============================================================
# DEPENDENCY CHECK
# ============================================================

def ensure_dependency(
    package_name,
    import_name=None
):

    if import_name is None:
        import_name = package_name

    try:

        importlib.import_module(
            import_name
        )

    except ImportError:

        print(
            f"Installing missing package: "
            f"{package_name}"
        )

        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            package_name
        ])


# Restormer architecture uses einops
ensure_dependency(
    "einops"
)


# ============================================================
# DOWNLOAD RESTORMER ARCHITECTURE
# ============================================================

def download_architecture():

    os.makedirs(
        ARCH_DIR,
        exist_ok=True
    )

    if os.path.exists(
        ARCH_FILE
    ):

        print(
            "Restormer architecture already exists."
        )

        return

    print()
    print(
        "Downloading Restormer architecture..."
    )

    urllib.request.urlretrieve(
        ARCH_URL,
        ARCH_FILE
    )

    print(
        "Restormer architecture downloaded."
    )


# ============================================================
# IMPORT RESTORMER
# ============================================================

download_architecture()

sys.path.insert(
    0,
    ARCH_DIR
)

from restormer_arch import Restormer


# ============================================================
# DOWNLOAD MODEL
# ============================================================

def download_model():

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    if os.path.exists(
        MODEL_PATH
    ):

        print(
            "Restormer model already exists."
        )

        return

    print()
    print(
        "Downloading Restormer motion deblurring model..."
    )

    print(
        MODEL_URL
    )

    urllib.request.urlretrieve(
        MODEL_URL,
        MODEL_PATH
    )

    print(
        "Restormer model downloaded successfully."
    )


# ============================================================
# LOAD RESTORMER
# ============================================================

def load_model():

    download_model()

    print()
    print(
        "Loading Restormer motion deblurring model..."
    )

    # --------------------------------------------------------
    # Official motion deblurring architecture
    # --------------------------------------------------------

    model = Restormer(
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="WithBias",
        dual_pixel_task=False
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    # Official checkpoint stores parameters
    if isinstance(
        checkpoint,
        dict
    ) and "params" in checkpoint:

        state_dict = checkpoint[
            "params"
        ]

    elif isinstance(
        checkpoint,
        dict
    ) and "state_dict" in checkpoint:

        state_dict = checkpoint[
            "state_dict"
        ]

    else:

        state_dict = checkpoint

    # Remove module. prefix if necessary
    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith(
            "module."
        ):

            key = key[7:]

        cleaned_state_dict[
            key
        ] = value

    model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    model.to(
        DEVICE
    )

    # --------------------------------------------------------
    # Optional FP16
    # --------------------------------------------------------

    if (
        USE_FP16
        and DEVICE.type == "cuda"
    ):

        model.half()

        print(
            "Using FP16 inference."
        )

    else:

        print(
            "Using FP32 inference."
        )

    model.eval()

    print(
        "Restormer model loaded successfully."
    )

    return model


# ============================================================
# FIND IMAGES
# ============================================================

def get_image_files():

    extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff"
    )

    files = []

    if not os.path.exists(
        ORIGINAL_DIR
    ):

        raise FileNotFoundError(
            "Original directory not found:\n"
            + ORIGINAL_DIR
        )

    for filename in os.listdir(
        ORIGINAL_DIR
    ):

        if filename.lower().endswith(
            extensions
        ):

            files.append(
                filename
            )

    files.sort()

    return files


# ============================================================
# SHA256
# ============================================================

def file_hash(
    filepath
):

    h = hashlib.sha256()

    with open(
        filepath,
        "rb"
    ) as f:

        while True:

            data = f.read(
                1024 * 1024
            )

            if not data:
                break

            h.update(
                data
            )

    return h.hexdigest()


# ============================================================
# CREATE MOTION BLUR KERNEL
# ============================================================

def create_motion_kernel(
    length,
    angle
):

    length = int(
        length
    )

    if length < 3:
        length = 3

    if length % 2 == 0:
        length += 1

    kernel = np.zeros(
        (
            length,
            length
        ),
        dtype=np.float32
    )

    center = (
        length // 2
    )

    # Draw horizontal line
    cv2.line(
        kernel,
        (
            0,
            center
        ),
        (
            length - 1,
            center
        ),
        1.0,
        1
    )

    # Rotate kernel
    matrix = cv2.getRotationMatrix2D(
        (
            center,
            center
        ),
        angle,
        1.0
    )

    kernel = cv2.warpAffine(
        kernel,
        matrix,
        (
            length,
            length
        ),
        flags=cv2.INTER_LINEAR
    )

    total = kernel.sum()

    if total > 0:

        kernel /= total

    return kernel


# ============================================================
# APPLY MOTION BLUR
# ============================================================

def apply_motion_blur(
    image,
    kernel_length,
    seed
):

    rng = np.random.default_rng(
        seed
    )

    # Random but deterministic angle
    angle = float(
        rng.uniform(
            -45.0,
            45.0
        )
    )

    kernel = create_motion_kernel(
        kernel_length,
        angle
    )

    blurred = cv2.filter2D(
        image,
        -1,
        kernel,
        borderType=cv2.BORDER_REFLECT_101
    )

    return blurred, angle


# ============================================================
# CONVERT IMAGE TO TENSOR
# ============================================================

def image_to_tensor(
    image
):

    # OpenCV BGR -> RGB
    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    array = (
        rgb.astype(
            np.float32
        )
        / 255.0
    )

    tensor = torch.from_numpy(
        array
    )

    tensor = tensor.permute(
        2,
        0,
        1
    )

    tensor = tensor.unsqueeze(
        0
    )

    if USE_FP16 and DEVICE.type == "cuda":

        tensor = tensor.half()

    else:

        tensor = tensor.float()

    tensor = tensor.to(
        DEVICE
    )

    return tensor


# ============================================================
# TENSOR TO IMAGE
# ============================================================

def tensor_to_image(
    tensor
):

    output = tensor.squeeze(
        0
    )

    output = output.clamp(
        0,
        1
    )

    output = output.float()

    output = (
        output.cpu()
        .permute(
            1,
            2,
            0
        )
        .numpy()
    )

    output = (
        output * 255.0
    )

    output = np.clip(
        output,
        0,
        255
    ).astype(
        np.uint8
    )

    # RGB -> BGR
    output = cv2.cvtColor(
        output,
        cv2.COLOR_RGB2BGR
    )

    return output


# ============================================================
# DENOISE / DEBLUR ONE TILE
# ============================================================

@torch.no_grad()
def deblur_tile(
    tile,
    model
):

    original_height, original_width = (
        tile.shape[:2]
    )

    # --------------------------------------------------------
    # Restormer requires dimensions divisible by 8
    # --------------------------------------------------------

    padded_height = (
        (original_height + 7)
        // 8
    ) * 8

    padded_width = (
        (original_width + 7)
        // 8
    ) * 8

    pad_bottom = (
        padded_height
        - original_height
    )

    pad_right = (
        padded_width
        - original_width
    )

    if (
        pad_bottom > 0
        or pad_right > 0
    ):

        tile_padded = cv2.copyMakeBorder(
            tile,
            0,
            pad_bottom,
            0,
            pad_right,
            cv2.BORDER_REFLECT_101
        )

    else:

        tile_padded = tile

    # --------------------------------------------------------
    # Tensor
    # --------------------------------------------------------

    tensor = image_to_tensor(
        tile_padded
    )

    # --------------------------------------------------------
    # Restormer
    # --------------------------------------------------------

    restored = model(
        tensor
    )

    # --------------------------------------------------------
    # Remove padding
    # --------------------------------------------------------

    restored = restored[
        :,
        :,
        :original_height,
        :original_width
    ]

    # --------------------------------------------------------
    # Convert back
    # --------------------------------------------------------

    result = tensor_to_image(
        restored
    )

    return result


# ============================================================
# BLEND WEIGHTS
# ============================================================

def create_blend_weights(
    height,
    width,
    overlap,
    top_overlap,
    bottom_overlap,
    left_overlap,
    right_overlap
):

    weight_y = np.ones(
        height,
        dtype=np.float32
    )

    weight_x = np.ones(
        width,
        dtype=np.float32
    )

    if overlap <= 0:
        return np.ones(
            (
                height,
                width
            ),
            dtype=np.float32
        )

    overlap_y = min(
        overlap,
        height // 2
    )

    overlap_x = min(
        overlap,
        width // 2
    )

    if top_overlap and overlap_y > 0:

        weight_y[
            :overlap_y
        ] = np.linspace(
            0.1,
            1.0,
            overlap_y,
            dtype=np.float32
        )

    if bottom_overlap and overlap_y > 0:

        weight_y[
            -overlap_y:
        ] = np.linspace(
            1.0,
            0.1,
            overlap_y,
            dtype=np.float32
        )

    if left_overlap and overlap_x > 0:

        weight_x[
            :overlap_x
        ] = np.linspace(
            0.1,
            1.0,
            overlap_x,
            dtype=np.float32
        )

    if right_overlap and overlap_x > 0:

        weight_x[
            -overlap_x:
        ] = np.linspace(
            1.0,
            0.1,
            overlap_x,
            dtype=np.float32
        )

    return (
        weight_y[:, None]
        * weight_x[None, :]
    )


# ============================================================
# TILE-BASED DEBLURRING
# ============================================================

def deblur_image_tiled(
    image,
    model
):

    height, width = image.shape[:2]

    # --------------------------------------------------------
    # Small image
    # --------------------------------------------------------

    if (
        height <= TILE_SIZE
        and width <= TILE_SIZE
    ):

        return deblur_tile(
            image,
            model
        )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    output = np.zeros(
        (
            height,
            width,
            3
        ),
        dtype=np.float32
    )

    weights = np.zeros(
        (
            height,
            width
        ),
        dtype=np.float32
    )

    step = (
        TILE_SIZE
        - TILE_OVERLAP
    )

    y_positions = list(
        range(
            0,
            max(
                height - TILE_SIZE + 1,
                1
            ),
            step
        )
    )

    x_positions = list(
        range(
            0,
            max(
                width - TILE_SIZE + 1,
                1
            ),
            step
        )
    )

    if not y_positions:
        y_positions = [0]

    if not x_positions:
        x_positions = [0]

    last_y = max(
        height - TILE_SIZE,
        0
    )

    last_x = max(
        width - TILE_SIZE,
        0
    )

    if y_positions[-1] != last_y:

        y_positions.append(
            last_y
        )

    if x_positions[-1] != last_x:

        x_positions.append(
            last_x
        )

    y_positions = sorted(
        set(y_positions)
    )

    x_positions = sorted(
        set(x_positions)
    )

    total_tiles = (
        len(y_positions)
        * len(x_positions)
    )

    tile_number = 0

    # --------------------------------------------------------
    # Process tiles
    # --------------------------------------------------------

    for y in y_positions:

        for x in x_positions:

            tile_number += 1

            y1 = y
            x1 = x

            y2 = min(
                y1 + TILE_SIZE,
                height
            )

            x2 = min(
                x1 + TILE_SIZE,
                width
            )

            tile = image[
                y1:y2,
                x1:x2
            ]

            tile_height, tile_width = (
                tile.shape[:2]
            )

            print(
                f"      Tile "
                f"{tile_number}/{total_tiles}",
                end="\r"
            )

            # ------------------------------------------------
            # AI deblurring
            # ------------------------------------------------

            restored = deblur_tile(
                tile,
                model
            )

            # ------------------------------------------------
            # Weighting
            # ------------------------------------------------

            top_overlap = (
                y1 > 0
            )

            bottom_overlap = (
                y2 < height
            )

            left_overlap = (
                x1 > 0
            )

            right_overlap = (
                x2 < width
            )

            weights_tile = create_blend_weights(
                tile_height,
                tile_width,
                TILE_OVERLAP,
                top_overlap,
                bottom_overlap,
                left_overlap,
                right_overlap
            )

            # ------------------------------------------------
            # Accumulate
            # ------------------------------------------------

            output[
                y1:y2,
                x1:x2
            ] += (
                restored.astype(
                    np.float32
                )
                * weights_tile[
                    :tile_height,
                    :tile_width,
                    None
                ]
            )

            weights[
                y1:y2,
                x1:x2
            ] += weights_tile

            # ------------------------------------------------
            # Free memory
            # ------------------------------------------------

            del restored

            if DEVICE.type == "cuda":

                torch.cuda.empty_cache()

    print()

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    output /= np.maximum(
        weights[:, :, None],
        1e-8
    )

    output = np.clip(
        output,
        0,
        255
    )

    return output.astype(
        np.uint8
    )


# ============================================================
# PROCESS ONE SEVERITY
# ============================================================

def process_severity(
    severity_name,
    kernel_length,
    model,
    image_files
):

    output_dir = os.path.join(
        TRANSFORMED_BASE_DIR,
        f"{TRANSFORMATION_NAME}_{severity_name}"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    metadata_path = os.path.join(
        output_dir,
        "metadata.csv"
    )

    metadata_exists = os.path.exists(
        metadata_path
    )

    with open(
        metadata_path,
        "a",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(
            csv_file
        )

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        if not metadata_exists:

            writer.writerow([
                "original",
                "transformed",
                "transformation",
                "severity",
                "blur_type",
                "kernel_length",
                "blur_angle",
                "seed",
                "original_width",
                "original_height",
                "device",
                "model",
                "tile_size",
                "tile_overlap",
                "original_sha256"
            ])

        # ----------------------------------------------------
        # Images
        # ----------------------------------------------------

        for index, filename in enumerate(
            image_files
        ):

            input_path = os.path.join(
                ORIGINAL_DIR,
                filename
            )

            name, extension = (
                os.path.splitext(
                    filename
                )
            )

            output_filename = (
                f"{name}"
                f"~{TRANSFORMATION_NAME}"
                f"~severity"
                f"~{severity_name}"
                f"{extension}"
            )

            output_path = os.path.join(
                output_dir,
                output_filename
            )

            # ------------------------------------------------
            # Skip existing
            # ------------------------------------------------

            if os.path.exists(
                output_path
            ):

                print(
                    f"[{index + 1}/{len(image_files)}] "
                    f"Already exists: "
                    f"{output_filename}"
                )

                continue

            print()
            print(
                f"[{index + 1}/{len(image_files)}] "
                f"Processing: {filename}"
            )

            # ------------------------------------------------
            # Read original
            # ------------------------------------------------

            image = cv2.imread(
                input_path,
                cv2.IMREAD_COLOR
            )

            if image is None:

                print(
                    f"ERROR reading: "
                    f"{filename}"
                )

                continue

            height, width = (
                image.shape[:2]
            )

            print(
                f"Original size: "
                f"{width} x {height}"
            )

            # ------------------------------------------------
            # Deterministic seed
            # ------------------------------------------------

            seed = (
                START_SEED
                + index
            )

            # ------------------------------------------------
            # Synthetic motion blur
            # ------------------------------------------------

            blurred_image, angle = (
                apply_motion_blur(
                    image,
                    kernel_length,
                    seed
                )
            )

            print(
                f"Blur severity: "
                f"{severity_name}"
            )

            print(
                f"Kernel length: "
                f"{kernel_length}"
            )

            print(
                f"Blur angle: "
                f"{angle:.2f} degrees"
            )

            # ------------------------------------------------
            # AI deblurring
            # ------------------------------------------------

            print(
                "Running Restormer..."
            )

            restored_image = (
                deblur_image_tiled(
                    blurred_image,
                    model
                )
            )

            # ------------------------------------------------
            # Exact original dimensions
            # ------------------------------------------------

            if restored_image.shape[:2] != (
                height,
                width
            ):

                restored_image = cv2.resize(
                    restored_image,
                    (
                        width,
                        height
                    ),
                    interpolation=cv2.INTER_CUBIC
                )

            # ------------------------------------------------
            # Save
            # ------------------------------------------------

            success = cv2.imwrite(
                output_path,
                restored_image
            )

            if not success:

                print(
                    f"ERROR saving: "
                    f"{output_filename}"
                )

                continue

            # ------------------------------------------------
            # Hash
            # ------------------------------------------------

            original_hash = file_hash(
                input_path
            )

            # ------------------------------------------------
            # Metadata
            # ------------------------------------------------

            writer.writerow([
                filename,
                output_filename,
                TRANSFORMATION_NAME,
                severity_name,
                "MotionBlur",
                kernel_length,
                round(
                    angle,
                    4
                ),
                seed,
                width,
                height,
                str(DEVICE),
                "Restormer",
                TILE_SIZE,
                TILE_OVERLAP,
                original_hash
            ])

            csv_file.flush()

            print(
                f"Saved: "
                f"{output_filename}"
            )

            print(
                f"Size preserved: "
                f"{width} x {height}"
            )

            # ------------------------------------------------
            # GPU cleanup
            # ------------------------------------------------

            del blurred_image
            del restored_image

            if DEVICE.type == "cuda":

                torch.cuda.empty_cache()

    return output_dir


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "AI DEBLURRING DATASET GENERATOR"
    )

    print("=" * 70)

    print()

    print(
        "Original directory:"
    )

    print(
        ORIGINAL_DIR
    )

    print()

    print(
        "Output directory:"
    )

    print(
        TRANSFORMED_BASE_DIR
    )

    print()

    print(
        "Transformation:"
    )

    print(
        TRANSFORMATION_NAME
    )

    print()

    print(
        "Severity levels:"
    )

    for name, kernel in SEVERITIES.items():

        print(
            f"  {name}: "
            f"kernel={kernel}"
        )

    print()

    print(
        "Tile size:"
    )

    print(
        f"{TILE_SIZE} x {TILE_SIZE}"
    )

    print()

    print(
        "Tile overlap:"
    )

    print(
        TILE_OVERLAP
    )

    print()

    print(
        "Device:"
    )

    print(
        DEVICE
    )

    print()

    # --------------------------------------------------------
    # Directories
    # --------------------------------------------------------

    os.makedirs(
        TRANSFORMED_BASE_DIR,
        exist_ok=True
    )

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Images
    # --------------------------------------------------------

    image_files = get_image_files()

    print(
        f"Found {len(image_files)} images."
    )

    if len(image_files) == 0:

        print(
            "No images found."
        )

        return

    # --------------------------------------------------------
    # Load Restormer
    # --------------------------------------------------------

    print()
    print("=" * 70)

    print(
        "LOADING RESTORMER"
    )

    print("=" * 70)

    model = load_model()

    print()

    print(
        "RESTORMER LOADED SUCCESSFULLY"
    )

    # --------------------------------------------------------
    # Process all severities
    # --------------------------------------------------------

    output_directories = []

    for severity_name, kernel_length in (
        SEVERITIES.items()
    ):

        print()
        print("=" * 70)

        print(
            f"PROCESSING SEVERITY: "
            f"{severity_name.upper()}"
        )

        print(
            f"Motion blur kernel: "
            f"{kernel_length}"
        )

        print("=" * 70)

        output_dir = process_severity(
            severity_name,
            kernel_length,
            model,
            image_files
        )

        output_directories.append(
            output_dir
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print()
    print("=" * 70)

    print(
        "AI DEBLURRING COMPLETED"
    )

    print("=" * 70)

    print()

    print(
        f"Original images: "
        f"{len(image_files)}"
    )

    print(
        f"Severity levels: "
        f"{len(SEVERITIES)}"
    )

    print(
        f"Expected outputs: "
        f"{len(image_files) * len(SEVERITIES)}"
    )

    print()

    print(
        "Output directories:"
    )

    for directory in output_directories:

        print(
            directory
        )

    print()

    print(
        "All output images preserve "
        "their original dimensions."
    )

    print()

    print(
        "Metadata files generated "
        "for every severity."
    )

    print()

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()
