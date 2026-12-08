"""Core DINOv2 semantic similarity, identity verification, and visual diff map computation."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAIR_RESULTS_DIR = PROJECT_ROOT / "pair_verification" / "results"

MODEL_NAME = "facebook/dinov2-base"
BASELINE_THRESHOLD = 0.107962
RESIDUAL_THRESHOLD = 0.326407
BLOCK12_THRESHOLD = 0.434322


class ResidualAdapter(nn.Module):
    """Residual bottleneck adapter trained on DINOv2 Layer-12 CLS features."""

    def __init__(self, dim: int = 768, bottleneck: int = 128, dropout: float = 0.10):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.norm = nn.LayerNorm(bottleneck)
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.up(self.dropout(F.gelu(self.norm(self.down(x)))))
        return F.normalize(x + delta, p=2, dim=1)


class Block12ProjectionHead(nn.Module):
    """Projection head paired with partially fine-tuned DINOv2 Block-12."""

    def __init__(self, dim: int = 768, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=1)


def _safe_torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


@dataclass
class LoadedModels:
    device: torch.device
    processor: Any
    dinov2: nn.Module
    residual_adapter: ResidualAdapter | None = None
    residual_threshold: float = RESIDUAL_THRESHOLD
    block12_backbone: nn.Module | None = None
    block12_head: Block12ProjectionHead | None = None
    block12_threshold: float = BLOCK12_THRESHOLD


class ModelRegistry:
    """Lazy-loads DINOv2, Residual Adapter, and Block-12 Partially Fine-tuned models."""

    def __init__(self, load_block12: bool = True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models: LoadedModels | None = None
        self._load_block12_requested = load_block12

    @property
    def available_checkpoints(self) -> dict[str, bool]:
        return {
            "dinov2_base": True,
            "residual_adapter": (PAIR_RESULTS_DIR / "residual_adapter_diffusion" / "best_residual_adapter.pt").exists(),
            "block12_finetuned": (PAIR_RESULTS_DIR / "partial_finetune_dinov2_block12" / "best_checkpoint.pt").exists(),
        }

    def get(self, include_block12: bool = True) -> LoadedModels:
        if self._models is None:
            self._models = self._load_base_models()
        if (include_block12 or self._load_block12_requested) and self._models.block12_backbone is None:
            self._load_block12(self._models)
        return self._models

    def _load_dinov2_pair(self) -> tuple[Any, nn.Module]:
        try:
            processor = AutoImageProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
            model = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
        except Exception:
            processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
            model = AutoModel.from_pretrained(MODEL_NAME)
        return processor, model.to(self.device).eval()

    def _load_base_models(self) -> LoadedModels:
        processor, dinov2 = self._load_dinov2_pair()
        bundle = LoadedModels(device=self.device, processor=processor, dinov2=dinov2)

        res_path = PAIR_RESULTS_DIR / "residual_adapter_diffusion" / "best_residual_adapter.pt"
        if res_path.exists():
            ckpt = _safe_torch_load(res_path)
            adapter = ResidualAdapter(
                dim=int(ckpt.get("input_dim", 768)),
                bottleneck=int(ckpt.get("bottleneck", 128)),
                dropout=0.10,
            ).to(self.device)
            adapter.load_state_dict(ckpt["model_state_dict"])
            bundle.residual_adapter = adapter.eval()
            if "validation_threshold" in ckpt:
                bundle.residual_threshold = float(ckpt["validation_threshold"])

        if self._load_block12_requested:
            self._load_block12(bundle)
        return bundle

    def _load_block12(self, bundle: LoadedModels) -> None:
        b12_path = PAIR_RESULTS_DIR / "partial_finetune_dinov2_block12" / "best_checkpoint.pt"
        if not b12_path.exists():
            return
        ckpt = _safe_torch_load(b12_path)
        try:
            backbone = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
        except Exception:
            backbone = AutoModel.from_pretrained(MODEL_NAME)
        backbone.load_state_dict(ckpt["backbone_state_dict"])
        head = Block12ProjectionHead().to(self.device)
        head.load_state_dict(ckpt["head_state_dict"])
        bundle.block12_backbone = backbone.to(self.device).eval()
        bundle.block12_head = head.eval()
        if "validation_threshold" in ckpt:
            bundle.block12_threshold = float(ckpt["validation_threshold"])


def _pil_to_base64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _array_to_colormap_png(norm_grid: np.ndarray, cmap_name: str = "inferno") -> str:
    clipped = np.clip(norm_grid, 0.0, 1.0)
    rgba = cm.get_cmap(cmap_name)(clipped)
    rgb = (rgba[:, :, :3] * 255.0).astype(np.uint8)
    return _pil_to_base64_png(Image.fromarray(rgb, mode="RGB"))


def _prepare_comparison_pair(
    img_a: Image.Image, img_b: Image.Image, max_side: int = 512
) -> tuple[Image.Image, Image.Image, bool]:
    """Align Image B to Image A's aspect/size (capped at max_side for fast visual/pixel metrics)."""
    size_mismatch = img_a.size != img_b.size
    w_a, h_a = img_a.size
    scale = min(1.0, max_side / max(w_a, h_a))
    target_w = max(16, int(round(w_a * scale)))
    target_h = max(16, int(round(h_a * scale)))

    aligned_a = img_a.resize((target_w, target_h), Image.Resampling.LANCZOS) if (target_w, target_h) != img_a.size else img_a.copy()
    aligned_b = img_b.resize((target_w, target_h), Image.Resampling.LANCZOS) if (target_w, target_h) != img_b.size else img_b.copy()
    return aligned_a, aligned_b, size_mismatch


def _verdict(score: float, threshold: float) -> dict[str, Any]:
    same = score >= threshold
    return {
        "score": round(score, 6),
        "threshold": round(threshold, 6),
        "margin": round(score - threshold, 6),
        "same_identity": bool(same),
        "label": "SAME IDENTITY" if same else "DIFFERENT IDENTITY",
    }


def compare_images(
    image_a_bytes: bytes,
    image_b_bytes: bytes,
    registry: ModelRegistry,
    include_block12: bool = True,
) -> dict[str, Any]:
    """Compute visual alignment maps and deep DINOv2 identity verification measures."""
    raw_a = ImageOps.exif_transpose(Image.open(io.BytesIO(image_a_bytes))).convert("RGB")
    raw_b = ImageOps.exif_transpose(Image.open(io.BytesIO(image_b_bytes))).convert("RGB")

    aligned_a, aligned_b, size_mismatch = _prepare_comparison_pair(raw_a, raw_b, max_side=512)
    arr_a = np.asarray(aligned_a, dtype=np.float64)
    arr_b = np.asarray(aligned_b, dtype=np.float64)

    # Difference heatmap (amplified up to p99.5 or min threshold so subtle edits remain visible)
    diff_gray = np.mean(np.abs(arr_a - arr_b), axis=2)
    scale_max = max(25.0, float(np.percentile(diff_gray, 99.5)))
    diff_heatmap_png = _array_to_colormap_png(diff_gray / scale_max, cmap_name="inferno")

    # Deep Semantic & Identity Verification (Frozen DINOv2, Residual Adapter, Block-12)
    bundle = registry.get(include_block12=include_block12)
    inputs = bundle.processor(images=[raw_a, raw_b], return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(bundle.device)

    with torch.inference_mode():
        outputs = bundle.dinov2(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        cls_last = F.normalize(outputs.last_hidden_state[:, 0, :], p=2, dim=1)
        l4 = F.normalize(outputs.hidden_states[4][:, 0, :], p=2, dim=1)
        l8 = F.normalize(outputs.hidden_states[8][:, 0, :], p=2, dim=1)
        l12 = F.normalize(outputs.hidden_states[12][:, 0, :], p=2, dim=1)
        concat_4_8_12 = F.normalize(torch.cat([l4, l8, l12], dim=1), p=2, dim=1)

        # Patch-level spatial similarity map
        patches = F.normalize(outputs.last_hidden_state[:, 1:, :], p=2, dim=2)
        patch_sim = (patches[0] * patches[1]).sum(dim=1).cpu().numpy()
        patch_mean_sim = float(np.mean(patch_sim))
        patch_min_sim = float(np.min(patch_sim))

        grid_side = int(math.isqrt(patch_sim.shape[0]))
        if grid_side * grid_side == patch_sim.shape[0]:
            patch_grid = patch_sim.reshape(grid_side, grid_side)
            patch_img = Image.fromarray(
                (np.clip((patch_grid + 1.0) * 0.5, 0.0, 1.0) * 255.0).astype(np.uint8),
                mode="L",
            ).resize(aligned_a.size, Image.Resampling.BILINEAR)
            patch_norm = np.asarray(patch_img, dtype=np.float32) / 255.0
            patch_heatmap_png = _array_to_colormap_png(patch_norm, cmap_name="plasma")
        else:
            patch_heatmap_png = diff_heatmap_png

        dinov2_baseline_score = float((cls_last[0] * cls_last[1]).sum().item())
        dinov2_l2_dist = float(torch.linalg.norm(cls_last[0] - cls_last[1]).item())
        dinov2_angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, dinov2_baseline_score)))))

        layer_scores = {
            "layer_4": float((l4[0] * l4[1]).sum().item()),
            "layer_8": float((l8[0] * l8[1]).sum().item()),
            "layer_12": float((l12[0] * l12[1]).sum().item()),
            "concat_4_8_12": float((concat_4_8_12[0] * concat_4_8_12[1]).sum().item()),
        }

        models_output: dict[str, Any] = {
            "dinov2_baseline": _verdict(dinov2_baseline_score, BASELINE_THRESHOLD),
        }

        if bundle.residual_adapter is not None:
            res_vecs = bundle.residual_adapter(l12)
            res_score = float((res_vecs[0] * res_vecs[1]).sum().item())
            models_output["residual_adapter"] = _verdict(res_score, bundle.residual_threshold)

        if bundle.block12_backbone is not None and bundle.block12_head is not None:
            b12_out = bundle.block12_backbone(pixel_values=pixel_values, return_dict=True)
            b12_vecs = bundle.block12_head(b12_out.last_hidden_state[:, 0, :])
            b12_score = float((b12_vecs[0] * b12_vecs[1]).sum().item())
            models_output["block12_finetuned"] = _verdict(b12_score, bundle.block12_threshold)

    return {
        "metadata": {
            "image_a": {"width": raw_a.width, "height": raw_a.height, "bytes": len(image_a_bytes)},
            "image_b": {"width": raw_b.width, "height": raw_b.height, "bytes": len(image_b_bytes)},
            "aligned_size": {"width": aligned_a.width, "height": aligned_a.height},
            "size_mismatch": size_mismatch,
            "device": str(bundle.device),
        },
        "semantic_metrics": {
            "dinov2_l2_distance": dinov2_l2_dist,
            "dinov2_angular_distance_deg": dinov2_angle_deg,
            "patch_mean_cosine": patch_mean_sim,
            "patch_min_cosine": patch_min_sim,
            "layers": layer_scores,
            "models": models_output,
        },
        "visuals": {
            "aligned_a_png": _pil_to_base64_png(aligned_a),
            "aligned_b_png": _pil_to_base64_png(aligned_b),
            "diff_heatmap_png": diff_heatmap_png,
            "patch_heatmap_png": patch_heatmap_png,
            "diff_scale_max": round(scale_max, 2),
        },
    }
