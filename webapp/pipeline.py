"""
Model loading, input validation and inference.

The inference itself is the pipeline app.py has always run, unchanged:

    model, weights_loaded = load_model(checkpoint_path, device)      # src/model.py
    data = inference_transforms()({"image": path})                    # src/dataset.py
    output = sliding_window_inference(input, ROI_SIZE, 1, model, overlap=0.5)
    output = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])(output)

What this module adds around it:
  * strict validation of uploaded NIfTI files (one 4D MSD-layout volume, or
    four co-registered 3D volumes that are stacked in the MSD channel order
    FLAIR, T1w, T1gd, T2w -- the stacking src/predict.py's docstring asks for);
  * per-stage timings and a sliding-window progress counter;
  * a process-wide lock so two requests never share the GPU at once.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dataset import inference_transforms, REGION_NAMES, MODALITIES  # noqa: E402
from model import load_model  # noqa: E402
from monai.inferers import sliding_window_inference  # noqa: E402
from monai.transforms import Activations, AsDiscrete, Compose  # noqa: E402

# BTS_CHECKPOINT lets you point at another checkpoint (or a missing one, to see demo mode).
CHECKPOINT_PATH = Path(os.environ.get("BTS_CHECKPOINT") or ROOT / "checkpoints" / "best_model.pth")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Same ROI rule as the original app.py: 128^3 on GPU, 64^3 on CPU.
ROI_SIZE = (128, 128, 128) if torch.cuda.is_available() else (64, 64, 64)
SW_OVERLAP = 0.5
SW_BATCH = 1

# Upload slot keys, in the channel order the network was trained on.
SLOT_KEYS = ["flair", "t1", "t1gd", "t2"]
SLOT_LABELS = dict(zip(SLOT_KEYS, MODALITIES))

MAX_SPATIAL_DIM = 512
MIN_SPATIAL_DIM = 16


class InputValidationError(ValueError):
    """Raised for uploads the pipeline cannot process. The message is shown to the user."""


# ── model ─────────────────────────────────────────────────────────────────────

_model = None
_weights_loaded = False
_model_lock = threading.Lock()
_gpu_lock = threading.Lock()
_checkpoint_meta: dict = {}


def get_model():
    """Load the network once per process (shared by the Gradio UI and the web API)."""
    global _model, _weights_loaded, _checkpoint_meta
    with _model_lock:
        if _model is None:
            _model, _weights_loaded = load_model(checkpoint_path=str(CHECKPOINT_PATH), device=DEVICE)
            _checkpoint_meta = _read_checkpoint_meta() if _weights_loaded else {}
        return _model, _weights_loaded


def _read_checkpoint_meta() -> dict:
    """Training metadata stored alongside the weights (epoch, recorded validation Dice)."""
    try:
        ckpt = torch.load(str(CHECKPOINT_PATH), map_location="cpu", weights_only=False)
    except Exception:
        return {}
    if not isinstance(ckpt, dict):
        return {}
    meta = {}
    if "epoch" in ckpt:
        meta["epoch"] = int(ckpt["epoch"])
    if "val_dice_mean" in ckpt:
        meta["val_dice_mean"] = float(ckpt["val_dice_mean"])
    if isinstance(ckpt.get("val_dice_per_region"), dict):
        meta["val_dice_per_region"] = {k: float(v) for k, v in ckpt["val_dice_per_region"].items()}
    return meta


def _display_path(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


def is_busy() -> bool:
    return _gpu_lock.locked()


def model_status() -> dict:
    model, loaded = get_model()
    status = {
        "weights_loaded": bool(loaded),
        "mode": "trained" if loaded else "demo",
        "checkpoint": _display_path(CHECKPOINT_PATH),
        "checkpoint_present": CHECKPOINT_PATH.exists(),
        "checkpoint_size_mb": round(CHECKPOINT_PATH.stat().st_size / 1e6, 1) if CHECKPOINT_PATH.exists() else None,
        "architecture": "3D Attention U-Net (MONAI AttentionUnet)",
        "channels": [32, 64, 128, 256, 512],
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "in_channels": 4,
        "out_channels": 3,
        "modalities": MODALITIES,
        "regions": REGION_NAMES,
        "device": DEVICE,
        "device_name": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
        "roi_size": list(ROI_SIZE),
        "overlap": SW_OVERLAP,
        "torch": torch.__version__.split("+")[0],
        "busy": is_busy(),
        "training_record": _checkpoint_meta or None,
    }
    try:
        import monai
        status["monai"] = monai.__version__
    except Exception:
        pass
    return status


# ── validation ────────────────────────────────────────────────────────────────

def has_nifti_extension(name: str) -> bool:
    lower = name.lower()
    return lower.endswith(".nii") or lower.endswith(".nii.gz")


def inspect_nifti(path: str, display_name: str) -> nib.Nifti1Image:
    try:
        img = nib.load(path)
    except Exception as exc:  # nibabel raises several types for corrupt files
        raise InputValidationError(f"“{display_name}” could not be read as NIfTI ({exc.__class__.__name__}).") from exc
    if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)):
        raise InputValidationError(f"“{display_name}” is not a NIfTI-1/NIfTI-2 image.")
    shape = img.shape
    spatial = shape[:3]
    if len(shape) < 3:
        raise InputValidationError(f"“{display_name}” has {len(shape)} dimensions; a 3D or 4D MRI volume is required.")
    if any(s < MIN_SPATIAL_DIM for s in spatial):
        raise InputValidationError(f"“{display_name}” is too small for a brain MRI volume (shape {tuple(shape)}).")
    if any(s > MAX_SPATIAL_DIM for s in spatial):
        raise InputValidationError(
            f"“{display_name}” is larger than {MAX_SPATIAL_DIM} voxels along an axis (shape {tuple(shape)})."
        )
    zooms = img.header.get_zooms()[:3]
    if any((not np.isfinite(z)) or z <= 0 for z in zooms):
        raise InputValidationError(f"“{display_name}” has an invalid voxel spacing in its header ({zooms}).")
    return img


def _describe(img: nib.Nifti1Image) -> dict:
    return {
        "shape": [int(s) for s in img.shape],
        "spacing_mm": [round(float(z), 4) for z in img.header.get_zooms()[:3]],
        "orientation": "".join(nib.aff2axcodes(img.affine)),
        "dtype": str(img.get_data_dtype()),
    }


def prepare_input(files: list[dict], workdir: Path) -> tuple[str, dict]:
    """
    files: [{"path": str, "name": str, "slot": Optional[str]}].

    Returns (path of the 4D NIfTI to feed the pipeline, description of the input).
    Accepts exactly one 4D volume with 4 channels (MSD Task01 layout), or four
    3D volumes assigned to the FLAIR / T1w / T1gd / T2w slots on one voxel grid.
    Anything else is rejected with an explanation, never silently coerced.
    """
    if not files:
        raise InputValidationError("No files were uploaded.")
    for f in files:
        if not has_nifti_extension(f["name"]):
            raise InputValidationError(f"“{f['name']}” is not a .nii or .nii.gz file.")

    if len(files) == 1:
        f = files[0]
        img = inspect_nifti(f["path"], f["name"])
        shape = img.shape
        if len(shape) == 3 or (len(shape) == 4 and shape[3] == 1):
            raise InputValidationError(
                f"“{f['name']}” is a single 3D volume. The model needs all four modalities: upload one 4D "
                "volume with FLAIR, T1w, T1gd and T2w stacked, or four separate 3D files."
            )
        if len(shape) != 4 or shape[3] != 4:
            raise InputValidationError(
                f"“{f['name']}” has shape {tuple(shape)}. A 4D volume must have exactly 4 channels in its last "
                "dimension (FLAIR, T1w, T1gd, T2w — the Medical Segmentation Decathlon layout)."
            )
        info = {"layout": "4d", "files": [{"name": f["name"], **_describe(img)}]}
        return f["path"], info

    if len(files) != 4:
        raise InputValidationError(
            f"{len(files)} files were uploaded. Upload one 4D volume, or exactly four 3D volumes (one per modality)."
        )

    slots = [f.get("slot") for f in files]
    if sorted(s for s in slots if s) != sorted(SLOT_KEYS):
        raise InputValidationError("Each of the four files must be assigned to a different modality: FLAIR, T1w, T1gd and T2w.")

    by_slot = {f["slot"]: f for f in files}
    images, described = [], []
    for key in SLOT_KEYS:
        f = by_slot[key]
        img = inspect_nifti(f["path"], f["name"])
        if len(img.shape) == 4 and img.shape[3] == 1:
            img = nib.Nifti1Image(np.asarray(img.dataobj)[..., 0], img.affine, img.header)
        if len(img.shape) != 3:
            raise InputValidationError(
                f"“{f['name']}” (assigned to {SLOT_LABELS[key]}) has shape {tuple(img.shape)}; each separate "
                "modality must be a 3D volume."
            )
        images.append(img)
        described.append({"name": f["name"], "modality": SLOT_LABELS[key], **_describe(img)})

    ref = images[0]
    for img, d in zip(images[1:], described[1:]):
        if img.shape != ref.shape:
            raise InputValidationError(
                f"“{d['name']}” has shape {tuple(img.shape)} but the FLAIR volume has {tuple(ref.shape)}. "
                "All four modalities must be co-registered on the same voxel grid."
            )
        if not np.allclose(img.affine, ref.affine, atol=1e-2):
            raise InputValidationError(
                f"“{d['name']}” has a different spatial orientation/position (affine) from the FLAIR volume. "
                "Co-register the modalities before uploading."
            )

    stacked = np.stack([np.asarray(img.dataobj, dtype=np.float32) for img in images], axis=-1)
    header = ref.header.copy()
    header.set_data_dtype(np.float32)
    out = workdir / "stacked_input.nii.gz"
    nib.save(nib.Nifti1Image(stacked, ref.affine, header), str(out))
    return str(out), {"layout": "4x3d", "files": described}


# ── inference ─────────────────────────────────────────────────────────────────

@dataclass
class InferenceResult:
    image: np.ndarray            # (4, H, W, D) float32, preprocessed network input
    seg: np.ndarray              # (3, H, W, D) uint8, binary TC / WT / ET
    affine: np.ndarray           # 4x4 affine of the preprocessed (RAS, 1 mm) grid
    spacing: tuple               # voxel spacing (mm) of the preprocessed grid
    timings: dict = field(default_factory=dict)
    windows: int = 0
    weights_loaded: bool = False


def _count_windows(spatial_shape) -> Optional[int]:
    try:
        from monai.data.utils import dense_patch_slices
        from monai.inferers.utils import _get_scan_interval
        padded = [max(int(s), int(r)) for s, r in zip(spatial_shape, ROI_SIZE)]
        interval = _get_scan_interval(padded, ROI_SIZE, len(ROI_SIZE), (SW_OVERLAP,) * len(ROI_SIZE))
        return len(dense_patch_slices(padded, ROI_SIZE, interval))
    except Exception:
        return None


def run_inference(input_path: str, progress: Optional[Callable[[str, float, str], None]] = None) -> InferenceResult:
    """Run the original preprocessing + sliding-window inference on one 4D NIfTI."""
    def report(stage, frac, msg=""):
        if progress:
            progress(stage, frac, msg)

    model, weights_loaded = get_model()
    timings = {}

    with _gpu_lock:
        report("preprocess", 0.0, "Loading volume, reorienting to RAS, resampling to 1 mm")
        t0 = time.perf_counter()
        data = inference_transforms()({"image": input_path})
        image = data["image"]
        timings["preprocess_s"] = time.perf_counter() - t0

        image_np = image.numpy() if hasattr(image, "numpy") else np.asarray(image)
        if not np.any(image_np):
            raise InputValidationError("The volume contains only zeros after preprocessing.")
        if not np.all(np.isfinite(image_np)):
            raise InputValidationError("The volume contains NaN or infinite intensities.")

        affine = image.meta.get("affine", np.eye(4)) if hasattr(image, "meta") else np.eye(4)
        affine = np.asarray(affine.cpu().numpy() if hasattr(affine, "cpu") else affine, dtype=np.float64)
        spacing = tuple(float(v) for v in np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))

        total = _count_windows(image_np.shape[1:])
        done = {"n": 0}

        def counting_predictor(x):
            out = model(x)
            done["n"] += x.shape[0]
            if total:
                report("inference", min(done["n"] / total, 1.0), f"Sliding window {done['n']} / {total}")
            return out

        report("inference", 0.0, "Sliding-window inference over the full volume")
        input_tensor = image.unsqueeze(0).to(DEVICE)
        post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                output = sliding_window_inference(input_tensor, roi_size=ROI_SIZE, sw_batch_size=SW_BATCH,
                                                  predictor=counting_predictor, overlap=SW_OVERLAP)
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                timings["inference_s"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                output = post_pred(output.squeeze(0)).cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise RuntimeError("The GPU ran out of memory during inference. Close other GPU applications and retry.") from exc
        finally:
            del input_tensor
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        timings["threshold_s"] = time.perf_counter() - t0

    return InferenceResult(
        image=image_np.astype(np.float32, copy=False),
        seg=output.astype(np.uint8),
        affine=affine,
        spacing=spacing,
        timings=timings,
        windows=done["n"],
        weights_loaded=bool(weights_loaded),
    )
