"""
On-disk history of analyses (outputs/web_runs/<run_id>/).

Each run keeps:
  meta.json              inputs, timings, statistics, model mode
  segmentation.nii.gz    BraTS label map (0/1/2/4) on the preprocessed grid
  mod{0..3}.u8.gz        8-bit display copies of the four modalities
  labels.u8.gz           label map as raw uint8 (C order) for the browser
  meshes.json.gz         marching-cubes surfaces for the 3D viewer
Only the most recent MAX_RUNS runs are kept.
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

from .pipeline import ROOT

RUNS_DIR = ROOT / "outputs" / "web_runs"
MAX_RUNS = 12
_RUN_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def valid_run_id(run_id: str) -> bool:
    return bool(_RUN_ID.match(run_id or ""))


def run_dir(run_id: str) -> Path:
    if not valid_run_id(run_id):
        raise KeyError(run_id)
    return RUNS_DIR / run_id


def _write_gz(path: Path, payload: bytes):
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(payload)


def save_run(run_id: str, meta: dict, display: list[np.ndarray], label_map: np.ndarray,
             affine: np.ndarray, meshes: dict) -> Path:
    d = run_dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    for i, vol in enumerate(display):
        _write_gz(d / f"mod{i}.u8.gz", np.ascontiguousarray(vol, dtype=np.uint8).tobytes())
    _write_gz(d / "labels.u8.gz", np.ascontiguousarray(label_map, dtype=np.uint8).tobytes())
    _write_gz(d / "meshes.json.gz", json.dumps(meshes, separators=(",", ":")).encode())
    nib.save(nib.Nifti1Image(label_map.astype(np.uint8), affine), str(d / "segmentation.nii.gz"))
    meta = {**meta, "id": run_id, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    prune()
    return d


def load_meta(run_id: str) -> dict:
    path = run_dir(run_id) / "meta.json"
    if not path.exists():
        raise KeyError(run_id)
    return json.loads(path.read_text(encoding="utf-8"))


def list_runs() -> list[dict]:
    if not RUNS_DIR.exists():
        return []
    runs = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not (d.is_dir() and valid_run_id(d.name) and (d / "meta.json").exists()):
            continue
        try:
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        runs.append({
            "id": m["id"],
            "created": m.get("created"),
            "label": m.get("label"),
            "mode": m.get("mode"),
            "wt_volume_ml": m.get("stats", {}).get("regions", {}).get("WT", {}).get("volume_ml"),
            "total_s": m.get("timings", {}).get("total_s"),
            "layout": m.get("input", {}).get("layout"),
        })
    return runs


def delete_run(run_id: str):
    d = run_dir(run_id)
    if d.exists():
        shutil.rmtree(d)


def prune():
    if not RUNS_DIR.exists():
        return
    dirs = sorted((d for d in RUNS_DIR.iterdir() if d.is_dir() and valid_run_id(d.name)), reverse=True)
    for d in dirs[MAX_RUNS:]:
        shutil.rmtree(d, ignore_errors=True)
