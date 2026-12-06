
import os
import csv
import hashlib
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_DIR = r"C:\Users\prade\ai_robust\Dataset\Original"

TRANSFORMED_BASE_DIR = (
    r"C:\Users\prade\ai_robust\Dataset\Transformed"
)

TRANSFORMATION_NAME = "AIDenoising"

# Denoising levels
SIGMAS = [15, 25, 50]

# Random seed
START_SEED = 20001

# ------------------------------------------------------------
# TILE SETTINGS
# ------------------------------------------------------------
#
# Large images are processed tile-by-tile so that the
# GTX 1650 4 GB GPU does not run out of memory.
#
# The final image keeps exactly the original dimensions.
#

TILE_SIZE = 512
TILE_OVERLAP = 32

# ------------------------------------------------------------
# MODEL SETTINGS
# ------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    SCRIPT_DIR,
    "models"
)

MODEL_BASE_URL = (
    "https://github.com/cszn/KAIR/releases/download/v1.0/"
)

MODEL_FILES = {
    15: "dncnn_15.pth",
    25: "dncnn_25.pth",
    50: "dncnn_50.pth"
}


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
# DnCNN MODEL
# ============================================================

class DnCNN(nn.Module):

    def __init__(
        self,
        in_nc=1,
        out_nc=1,
        nc=64,
        nb=17
    ):

        super().__init__()

        layers = []

        # First layer
        layers.append(
            nn.Conv2d(
                in_nc,
                nc,
                kernel_size=3,
                padding=1,
                bias=True
            )
        )

        layers.append(
            nn.ReLU(inplace=True)
        )

        # Middle layers
        for _ in range(nb - 2):

            layers.append(
                nn.Conv2d(
                    nc,
                    nc,
                    kernel_size=3,
                    padding=1,
                    bias=True
                )
            )

            layers.append(
                nn.ReLU(inplace=True)
            )

        # Final layer
        layers.append(
            nn.Conv2d(
                nc,
                out_nc,
                kernel_size=3,
                padding=1,
                bias=True
            )
        )

        self.model = nn.Sequential(
            *layers
        )

    def forward(self, x):

        predicted_noise = self.model(x)

        clean = x - predicted_noise

        return clean


# ============================================================
# DOWNLOAD MODEL
# ============================================================

def download_model(sigma):

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    filename = MODEL_FILES[sigma]

    model_path = os.path.join(
        MODEL_DIR,
        filename
    )

    if os.path.exists(model_path):

        print(
            f"Model already exists: {filename}"
        )

        return model_path

    url = (
        MODEL_BASE_URL
        + filename
    )

    print()
    print(
        "Downloading model:"
    )

    print(filename)

    print(
        "From:"
    )

    print(url)

    try:

        urllib.request.urlretrieve(
            url,
            model_path
        )

        print(
            f"Downloaded successfully: "
            f"{filename}"
        )

    except Exception as e:

        if os.path.exists(model_path):

            os.remove(
                model_path
            )

        raise e

    return model_path


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(sigma):

    model_path = download_model(
        sigma
    )

    print()

    print(
        f"Loading model: "
        f"{MODEL_FILES[sigma]}"
    )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE
    )

    # --------------------------------------------------------
    # Extract state dictionary
    # --------------------------------------------------------

    if isinstance(
        checkpoint,
        dict
    ):

        if "state_dict" in checkpoint:

            state_dict = checkpoint[
                "state_dict"
            ]

        elif "params" in checkpoint:

            state_dict = checkpoint[
                "params"
            ]

        elif "params_ema" in checkpoint:

            state_dict = checkpoint[
                "params_ema"
            ]

        elif "model" in checkpoint:

            state_dict = checkpoint[
                "model"
            ]

        else:

            state_dict = checkpoint

    else:

        state_dict = checkpoint

    # --------------------------------------------------------
    # Remove module. prefix if present
    # --------------------------------------------------------

    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith(
            "module."
        ):

            key = key[7:]

        cleaned_state_dict[
            key
        ] = value

    # --------------------------------------------------------
    # Create exact KAIR-compatible model
    # --------------------------------------------------------

    model = DnCNN(
        in_nc=1,
        out_nc=1,
        nc=64,
        nb=17
    )

    model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    model.to(
        DEVICE
    )

    model.eval()

    print(
        f"Model loaded successfully: "
        f"{MODEL_FILES[sigma]}"
    )

    return model


# ============================================================
# IMAGE FILES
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
# GAUSSIAN NOISE
# ============================================================

def add_gaussian_noise(
    image,
    sigma,
    seed
):

    rng = np.random.default_rng(
        seed
    )

    noise = rng.normal(
        0.0,
        float(sigma),
        image.shape
    )

    noisy = (
        image.astype(
            np.float32
        )
        + noise
    )

    noisy = np.clip(
        noisy,
        0,
        255
    )

    return noisy.astype(
        np.uint8
    )


# ============================================================
# DENOISE ONE TILE
# ============================================================

@torch.no_grad()
def denoise_tile(
    tile,
    model
):

    # --------------------------------------------------------
    # Convert uint8 -> float32 [0,1]
    # --------------------------------------------------------

    tile_float = (
        tile.astype(
            np.float32
        )
        / 255.0
    )

    tensor = torch.from_numpy(
        tile_float
    )

    tensor = tensor.unsqueeze(
        0
    )

    tensor = tensor.unsqueeze(
        0
    )

    tensor = tensor.to(
        DEVICE
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    output = model(
        tensor
    )

    # --------------------------------------------------------
    # CPU
    # --------------------------------------------------------

    output = output.squeeze(
        0,
        1
    )

    output = output.cpu().numpy()

    # --------------------------------------------------------
    # Back to uint8
    # --------------------------------------------------------

    output = np.clip(
        output * 255.0,
        0,
        255
    )

    return output.astype(
        np.uint8
    )


# ============================================================
# DENOISE LARGE CHANNEL USING TILES
# ============================================================

def denoise_channel_tiled(
    channel,
    model
):

    height, width = channel.shape

    # --------------------------------------------------------
    # Small images can be processed directly
    # --------------------------------------------------------

    if (
        height <= TILE_SIZE
        and width <= TILE_SIZE
    ):

        return denoise_tile(
            channel,
            model
        )

    # --------------------------------------------------------
    # Output and weight arrays
    # --------------------------------------------------------

    output = np.zeros(
        (
            height,
            width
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

    # --------------------------------------------------------
    # Step between tiles
    # --------------------------------------------------------

    step = (
        TILE_SIZE
        - TILE_OVERLAP
    )

    # --------------------------------------------------------
    # Process tiles
    # --------------------------------------------------------

    y_positions = list(
        range(
            0,
            height,
            step
        )
    )

    x_positions = list(
        range(
            0,
            width,
            step
        )
    )

    # Make sure last tile reaches image boundary
    if y_positions[-1] + TILE_SIZE < height:

        y_positions.append(
            height - TILE_SIZE
        )

    if x_positions[-1] + TILE_SIZE < width:

        x_positions.append(
            width - TILE_SIZE
        )

    # Remove duplicates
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

    for y in y_positions:

        for x in x_positions:

            tile_number += 1

            # ------------------------------------------------
            # Tile boundaries
            # ------------------------------------------------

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

            tile = channel[
                y1:y2,
                x1:x2
            ]

            # ------------------------------------------------
            # Pad tile if necessary
            # ------------------------------------------------

            tile_h, tile_w = tile.shape

            pad_bottom = (
                TILE_SIZE
                - tile_h
            )

            pad_right = (
                TILE_SIZE
                - tile_w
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

            # ------------------------------------------------
            # Denoise
            # ------------------------------------------------

            denoised = denoise_tile(
                tile_padded,
                model
            )

            # ------------------------------------------------
            # Remove padding
            # ------------------------------------------------

            denoised = denoised[
                :tile_h,
                :tile_w
            ]

            # ------------------------------------------------
            # Blending weight
            # ------------------------------------------------
            #
            # Smooth weighting reduces visible seams between
            # neighboring tiles.
            #

            weight_y = np.ones(
                tile_h,
                dtype=np.float32
            )

            weight_x = np.ones(
                tile_w,
                dtype=np.float32
            )

            overlap = min(
                TILE_OVERLAP,
                tile_h // 2,
                tile_w // 2
            )

            if overlap > 0:

                ramp = np.linspace(
                    0.1,
                    1.0,
                    overlap,
                    dtype=np.float32
                )

                if y1 > 0:

                    weight_y[
                        :overlap
                    ] = ramp

                if y2 < height:

                    weight_y[
                        -overlap:
                    ] = ramp[::-1]

                if x1 > 0:

                    weight_x[
                        :overlap
                    ] = ramp

                if x2 < width:

                    weight_x[
                        -overlap:
                    ] = ramp[::-1]

            weight = (
                weight_y[:, None]
                * weight_x[None, :]
            )

            # ------------------------------------------------
            # Accumulate
            # ------------------------------------------------

            output[
                y1:y2,
                x1:x2
            ] += (
                denoised.astype(
                    np.float32
                )
                * weight
            )

            weights[
                y1:y2,
                x1:x2
            ] += weight

            print(
                f"      Tile "
                f"{tile_number}/{total_tiles}",
                end="\r"
            )

            # ------------------------------------------------
            # Free GPU memory
            # ------------------------------------------------

            if DEVICE.type == "cuda":

                torch.cuda.empty_cache()

    print()

    # --------------------------------------------------------
    # Normalize overlapping regions
    # --------------------------------------------------------

    output /= np.maximum(
        weights,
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
# DENOISE RGB IMAGE
# ============================================================

def denoise_image(
    noisy_image,
    model
):

    # OpenCV image is BGR
    channels = cv2.split(
        noisy_image
    )

    denoised_channels = []

    for channel in channels:

        denoised = denoise_channel_tiled(
            channel,
            model
        )

        denoised_channels.append(
            denoised
        )

    result = cv2.merge(
        denoised_channels
    )

    return result


# ============================================================
# SHA256
# ============================================================

def file_hash(
    filepath
):

    hash_object = hashlib.sha256()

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

            hash_object.update(
                data
            )

    return hash_object.hexdigest()


# ============================================================
# PROCESS ONE SIGMA
# ============================================================

def process_sigma(
    sigma,
    model,
    image_files
):

    output_dir = os.path.join(
        TRANSFORMED_BASE_DIR,
        f"{TRANSFORMATION_NAME}_sigma{sigma}"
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
        # Metadata header
        # ----------------------------------------------------

        if not metadata_exists:

            writer.writerow([
                "original",
                "transformed",
                "transformation",
                "noise_type",
                "sigma",
                "seed",
                "original_width",
                "original_height",
                "device",
                "original_sha256"
            ])

        # ----------------------------------------------------
        # Process images
        # ----------------------------------------------------

        for index, filename in enumerate(
            image_files
        ):

            input_path = os.path.join(
                ORIGINAL_DIR,
                filename
            )

            name, extension = os.path.splitext(
                filename
            )

            output_filename = (
                f"{name}"
                f"~{TRANSFORMATION_NAME}"
                f"~sigma"
                f"~{sigma}"
                f"{extension}"
            )

            output_path = os.path.join(
                output_dir,
                output_filename
            )

            # ------------------------------------------------
            # Skip already completed images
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
                    f"ERROR: Could not read "
                    f"{filename}"
                )

                continue

            height, width = image.shape[:2]

            print(
                f"Original size: "
                f"{width} x {height}"
            )

            # ------------------------------------------------
            # Seed
            # ------------------------------------------------

            seed = (
                START_SEED
                + index
            )

            # ------------------------------------------------
            # Add Gaussian noise
            # ------------------------------------------------

            noisy_image = add_gaussian_noise(
                image,
                sigma,
                seed
            )

            # ------------------------------------------------
            # Denoise
            # ------------------------------------------------

            print(
                f"Denoising with sigma={sigma}..."
            )

            if (
                width > TILE_SIZE
                or height > TILE_SIZE
            ):

                print(
                    f"Large image detected."
                )

                print(
                    f"Using "
                    f"{TILE_SIZE}x{TILE_SIZE} "
                    f"overlapping tiles."
                )

            denoised_image = denoise_image(
                noisy_image,
                model
            )

            # ------------------------------------------------
            # Exact dimension check
            # ------------------------------------------------

            if denoised_image.shape[:2] != (
                height,
                width
            ):

                denoised_image = cv2.resize(
                    denoised_image,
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
                denoised_image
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
                "Gaussian",
                sigma,
                seed,
                width,
                height,
                str(DEVICE),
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
            # Clear GPU cache
            # ------------------------------------------------

            if DEVICE.type == "cuda":

                torch.cuda.empty_cache()

    return output_dir


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "AI DENOISING DATASET GENERATOR"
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
        "Noise levels:"
    )

    print(
        SIGMAS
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

    print()

    print(
        f"Found {len(image_files)} images."
    )

    if len(image_files) == 0:

        print(
            "No images found."
        )

        return

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    models = {}

    print()
    print("=" * 70)
    print(
        "LOADING DnCNN MODELS"
    )
    print("=" * 70)

    for sigma in SIGMAS:

        models[sigma] = load_model(
            sigma
        )

    print()
    print(
        "ALL DnCNN MODELS LOADED SUCCESSFULLY"
    )

    # --------------------------------------------------------
    # Process every sigma
    # --------------------------------------------------------

    output_directories = []

    for sigma in SIGMAS:

        print()
        print("=" * 70)
        print(
            f"PROCESSING SIGMA = {sigma}"
        )
        print("=" * 70)

        output_dir = process_sigma(
            sigma,
            models[sigma],
            image_files
        )

        output_directories.append(
            output_dir
        )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "AI DENOISING COMPLETED"
    )
    print("=" * 70)

    print()

    print(
        f"Original images: "
        f"{len(image_files)}"
    )

    print(
        f"Sigma levels: "
        f"{SIGMAS}"
    )

    print(
        f"Expected outputs: "
        f"{len(image_files) * len(SIGMAS)}"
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
    print("=" * 70)


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()
