"""
21_compute_hashes.py

Compute 64-bit traditional perceptual hashes for every image in the
pair_verification image manifest.

Algorithms:
    pHash: DCT-based perceptual hash
    dHash: horizontal difference hash
    mHash: mean/average hash

The script reads the existing manifest and does not modify any existing
DINOv2, Residual Adapter, pair, or split files.

Dependencies:
    pip install pillow numpy scipy pandas tqdm
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fftpack import dct
from tqdm import tqdm


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

# This script is intended to live at:
# ai_robust/pair_verification/traditional_hashing/21_compute_hashes.py
PROJECT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT / "pair_verification" / "data"
MANIFEST_PATH = DATA_DIR / "image_manifest.csv"

MODULE_DIR = Path(__file__).resolve().parent
RESULT_DIR = MODULE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

HASH_SIZE = 8                  # 8 x 8 = 64 bits for all algorithms
PHASH_HIGHFREQ_FACTOR = 4      # 8 x 4 = 32; pHash DCT input is 32 x 32

OUTPUT_PATH = RESULT_DIR / "image_hashes.csv"
CACHE_INFO_PATH = RESULT_DIR / "hash_cache_info.json"

REQUIRED_COLUMNS = {"relative_path"}


# ============================================================
# HASH IMPLEMENTATIONS
# ============================================================

def bits_to_hex(bits: np.ndarray) -> str:
    """Convert a flat boolean array to a fixed-width hexadecimal string."""
    value = 0
    for bit in bits.astype(bool).ravel():
        value = (value << 1) | int(bit)
    width = (bits.size + 3) // 4
    return f"{value:0{width}x}"


def compute_phash(image: Image.Image, hash_size: int = HASH_SIZE) -> str:
    """
    DCT-based perceptual hash.

    Convert to grayscale, resize to (hash_size * 4)^2, apply a 2-D DCT,
    retain the top-left low-frequency hash_size x hash_size block, and
    threshold coefficients by the block median.
    """
    highfreq_size = hash_size * PHASH_HIGHFREQ_FACTOR

    gray = image.convert("L").resize(
        (highfreq_size, highfreq_size),
        Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.float32)

    dct_rows = dct(pixels, axis=0, norm="ortho")
    dct_2d = dct(dct_rows, axis=1, norm="ortho")

    low_freq = dct_2d[:hash_size, :hash_size]
    median = np.median(low_freq)

    # The conventional median-threshold version includes the DC coefficient.
    return bits_to_hex(low_freq > median)


def compute_dhash(image: Image.Image, hash_size: int = HASH_SIZE) -> str:
    """
    Horizontal difference hash.

    Resize grayscale image to (hash_size + 1) x hash_size. Each bit is 1
    when a pixel is brighter than its immediate right-hand neighbor.
    """
    gray = image.convert("L").resize(
        (hash_size + 1, hash_size),
        Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.int16)

    differences = pixels[:, 1:] > pixels[:, :-1]
    return bits_to_hex(differences)


def compute_mhash(image: Image.Image, hash_size: int = HASH_SIZE) -> str:
    """
    Mean/average hash.

    Resize grayscale image to hash_size x hash_size and set each bit to 1
    when its pixel intensity is greater than or equal to the mean intensity.
    """
    gray = image.convert("L").resize(
        (hash_size, hash_size),
        Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.float32)

    mean_value = float(pixels.mean())
    bits = pixels >= mean_value
    return bits_to_hex(bits)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("========== TRADITIONAL HASH EXTRACTION ==========")
    print("Project:", PROJECT)
    print("Manifest:", MANIFEST_PATH)
    print("Output:", OUTPUT_PATH)

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}\n"
            "Check that this script is located inside "
            "pair_verification/traditional_hashing/."
        )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype={"source_id": str}
    )

    missing_columns = REQUIRED_COLUMNS - set(manifest.columns)
    if missing_columns:
        raise ValueError(
            f"Manifest is missing required columns: {sorted(missing_columns)}"
        )

    if manifest["relative_path"].isna().any():
        raise ValueError("Manifest contains empty relative_path values.")

    # Keep one row per manifest record, but avoid hashing duplicate file paths
    # more than once. The final CSV remains one row per unique image path.
    paths = manifest["relative_path"].astype(str).drop_duplicates().tolist()

    hash_rows = []
    missing_files = []
    failed_files = []

    for relative_path in tqdm(paths, desc="Computing pHash/dHash/mHash"):
        image_path = PROJECT / relative_path

        if not image_path.is_file():
            missing_files.append(relative_path)
            continue

        try:
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")

            hash_rows.append({
                "relative_path": relative_path,
                "phash": compute_phash(image),
                "dhash": compute_dhash(image),
                "mhash": compute_mhash(image),
            })

        except Exception as exc:
            failed_files.append((relative_path, str(exc)))

    if missing_files or failed_files:
        print("\n========== FILE ISSUES ==========")
        if missing_files:
            print("Missing files:", len(missing_files))
            for item in missing_files[:10]:
                print("  MISSING:", item)
        if failed_files:
            print("Unreadable/failed files:", len(failed_files))
            for path, error in failed_files[:10]:
                print(f"  FAILED: {path} -> {error}")

    if not hash_rows:
        raise RuntimeError("No image hashes were generated.")

    hashes_df = pd.DataFrame(hash_rows)
    hashes_df.to_csv(OUTPUT_PATH, index=False)

    cache_info = {
        "hash_size": HASH_SIZE,
        "hash_bits": HASH_SIZE * HASH_SIZE,
        "phash_dct_input_size": HASH_SIZE * PHASH_HIGHFREQ_FACTOR,
        "algorithms": ["phash", "dhash", "mhash"],
        "manifest_path": str(MANIFEST_PATH),
        "unique_manifest_paths": len(paths),
        "successfully_hashed": len(hashes_df),
        "missing_files": len(missing_files),
        "failed_files": len(failed_files),
        "pHash_definition": (
            "2D DCT; top-left 8x8 coefficients; threshold by block median"
        ),
        "dHash_definition": (
            "8x9 grayscale resize; horizontal adjacent-pixel differences"
        ),
        "mHash_definition": (
            "8x8 grayscale resize; threshold pixels by image mean"
        ),
    }

    CACHE_INFO_PATH.write_text(
        json.dumps(cache_info, indent=2),
        encoding="utf-8"
    )

    print("\n========== EXTRACTION SUMMARY ==========")
    print("Unique manifest image paths:", len(paths))
    print("Successfully hashed:", len(hashes_df))
    print("Missing files:", len(missing_files))
    print("Failed files:", len(failed_files))
    print("Hash size: 64 bits per algorithm")
    print("Saved hashes:", OUTPUT_PATH)
    print("Saved configuration:", CACHE_INFO_PATH)

    # Basic integrity checks.
    assert hashes_df["relative_path"].is_unique
    for column in ("phash", "dhash", "mhash"):
        assert hashes_df[column].notna().all()
        assert hashes_df[column].str.len().eq(16).all()

    print("\nHASH EXTRACTION AND VALIDATION COMPLETED.")


if __name__ == "__main__":
    main()
