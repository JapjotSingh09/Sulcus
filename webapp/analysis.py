"""
Quantities derived from the model output -- nothing here is estimated or
invented. Everything is a count or geometric measurement of the predicted
binary masks on the preprocessed (RAS, resampled) voxel grid.
"""

from __future__ import annotations

import numpy as np

# Disjoint classes of the collapsed label map, using the BraTS label values
# that src/predict.py writes to its segmentation NIfTI.
CLASSES = [
    {"value": 2, "key": "edema", "name": "Peritumoral edema", "short": "ED", "note": "Whole tumor minus tumor core"},
    {"value": 1, "key": "core", "name": "Necrotic / non-enhancing core", "short": "NCR", "note": "Tumor core minus enhancing tumor"},
    {"value": 4, "key": "enhancing", "name": "Enhancing tumor", "short": "ET", "note": "Enhancing tumor"},
]

REGIONS = [
    {"key": "WT", "name": "Whole tumor", "labels": "ED + NCR + ET"},
    {"key": "TC", "name": "Tumor core", "labels": "NCR + ET"},
    {"key": "ET", "name": "Enhancing tumor", "labels": "ET"},
]


def label_map_from_regions(seg: np.ndarray) -> np.ndarray:
    """Collapse nested (TC, WT, ET) masks to one BraTS label map -- identical to src/predict.py."""
    tc, wt, et = seg[0], seg[1], seg[2]
    label_map = np.zeros_like(tc, dtype=np.uint8)
    label_map[(wt > 0) & (tc == 0)] = 2       # edema (whole tumor minus core)
    label_map[(tc > 0) & (et == 0)] = 1       # necrotic / non-enhancing core
    label_map[et > 0] = 4                      # enhancing tumor
    return label_map


def compute_stats(image: np.ndarray, seg: np.ndarray, label_map: np.ndarray, spacing) -> dict:
    voxel_mm3 = float(np.prod(spacing))
    to_ml = voxel_mm3 / 1000.0
    tc, wt, et = (seg[i] > 0 for i in range(3))

    imaged = np.any(image != 0, axis=0)
    imaged_vox = int(imaged.sum())
    wt_vox = int(wt.sum())

    regions = {}
    for key, mask in (("TC", tc), ("WT", wt), ("ET", et)):
        n = int(mask.sum())
        regions[key] = {"voxels": n, "volume_ml": round(n * to_ml, 3)}

    # The three sigmoid channels are independent, so the network can predict TC/ET
    # voxels outside its own WT mask. The collapsed label map (src/predict.py logic)
    # then holds more voxels than WT; shares are taken over that labelled union.
    labelled_vox = int((label_map > 0).sum())
    classes = []
    for c in CLASSES:
        n = int((label_map == c["value"]).sum())
        classes.append({**c, "voxels": n, "volume_ml": round(n * to_ml, 3),
                        "share_of_labelled": round(n / labelled_vox, 4) if labelled_vox else 0.0})

    stats = {
        "voxel_volume_mm3": round(voxel_mm3, 4),
        "grid_shape": [int(s) for s in label_map.shape],
        "spacing_mm": [round(float(s), 4) for s in spacing],
        "regions": regions,
        "classes": classes,
        "labelled_voxels": labelled_vox,
        "labelled_volume_ml": round(labelled_vox * to_ml, 3),
        "nesting": {
            "tc_outside_wt_voxels": int((tc & ~wt).sum()),
            "et_outside_tc_voxels": int((et & ~tc).sum()),
        },
        "imaged_voxels": imaged_vox,
        "imaged_volume_ml": round(imaged_vox * to_ml, 1),
        "wt_fraction_of_imaged": round(wt_vox / imaged_vox, 5) if imaged_vox else 0.0,
        "empty": wt_vox == 0,
    }

    # Slice positions for the viewer: centre of the imaged volume, and the slice
    # with the largest predicted whole-tumor area along each axis.
    centre = [int(round(np.mean(np.nonzero(imaged.any(axis=tuple(a for a in range(3) if a != ax)))))) if imaged_vox
              else s // 2 for ax, s in enumerate(label_map.shape)]
    stats["imaged_centre"] = centre

    if wt_vox:
        idx = np.nonzero(wt)
        lo = [int(i.min()) for i in idx]
        hi = [int(i.max()) for i in idx]
        stats["wt_bbox"] = {"min": lo, "max": hi,
                            "extent_mm": [round((h - l + 1) * float(s), 1) for l, h, s in zip(lo, hi, spacing)]}
        stats["wt_centroid"] = [int(round(float(i.mean()))) for i in idx]
        peak = []
        for ax in range(3):
            other = tuple(a for a in range(3) if a != ax)
            peak.append(int(np.argmax(wt.sum(axis=other))))
        stats["peak_slices"] = peak
    else:
        stats["wt_bbox"] = None
        stats["wt_centroid"] = None
        stats["peak_slices"] = centre

    # Per-slice voxel counts along the axial (superior-inferior) axis, per class.
    stats["axial_profile"] = {
        c["key"]: (label_map == c["value"]).sum(axis=(0, 1)).astype(int).tolist() for c in CLASSES
    }
    return stats


def display_volumes(image: np.ndarray) -> list[np.ndarray]:
    """
    8-bit copies of each modality for the browser viewer. The network input is
    z-score normalised over non-zero voxels; for display each channel is
    windowed to its 0.5–99.5th percentile of non-zero voxels. Display only:
    the model never sees these.
    """
    out = []
    for ch in image:
        nz = ch[ch != 0]
        if nz.size == 0:
            out.append(np.zeros(ch.shape, dtype=np.uint8))
            continue
        lo, hi = np.percentile(nz, [0.5, 99.5])
        scaled = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1) * 254 + 1
        scaled[ch == 0] = 0
        out.append(scaled.astype(np.uint8))
    return out


def _surface(mask: np.ndarray, spacing, centre_mm, sigma: float, step: int = 1):
    """Marching-cubes surface of a binary mask, in mm relative to the volume centre."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    if mask.sum() < 8:
        return None
    padded = np.pad(mask.astype(np.float32), 1)
    field_ = gaussian_filter(padded, sigma=sigma) if sigma > 0 else padded
    if field_.max() < 0.5:
        return None
    verts, faces, _, _ = marching_cubes(field_, level=0.5, spacing=tuple(float(s) for s in spacing), step_size=step)
    verts -= np.asarray(spacing, dtype=np.float32)  # undo the 1-voxel pad
    verts -= np.asarray(centre_mm, dtype=np.float32)
    return {
        "positions": np.round(verts.astype(np.float32), 2).ravel().tolist(),
        "indices": faces.astype(np.int32).ravel().tolist(),
        "vertices": int(len(verts)),
        "triangles": int(len(faces)),
    }


def build_meshes(image: np.ndarray, seg: np.ndarray, spacing) -> dict:
    """Surfaces of the imaged volume and of each predicted region, for the 3D viewer."""
    spacing = np.asarray(spacing, dtype=np.float32)
    shape = np.asarray(seg.shape[1:], dtype=np.float32)
    centre_mm = shape * spacing / 2.0

    imaged = np.any(image != 0, axis=0)
    # The outer surface is context only: build it on a 2x-decimated grid.
    brain = _surface(imaged[::2, ::2, ::2], spacing * 2, centre_mm, sigma=1.2)

    regions = {}
    for key, ch in (("WT", 1), ("TC", 0), ("ET", 2)):
        regions[key] = _surface(seg[ch] > 0, spacing, centre_mm, sigma=0.8)

    return {
        "coordinate_frame": "RAS millimetres, origin at the volume centre",
        "extent_mm": (shape * spacing).round(1).tolist(),
        "brain": brain,
        "regions": regions,
    }
