"""
HTTP host for the web application.

  /                 custom frontend (webapp/static)
  /api/...          JSON API around webapp.pipeline (real inference only)
  /gradio           the original Gradio interface, mounted unchanged

Gradio stays the model-serving framework of the project; FastAPI (already a
Gradio dependency) hosts it so a custom WebGL frontend can sit alongside.
"""

from __future__ import annotations

import platform
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import List, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException
from fastapi import UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import analysis, pipeline, store

STATIC = Path(__file__).resolve().parent / "static"
UPLOAD_TMP = pipeline.ROOT / "outputs" / "tmp"

app = FastAPI(title="Brain Tumor Segmentation 3D", docs_url="/api/docs", redoc_url=None)

# ── jobs ──────────────────────────────────────────────────────────────────────

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()

STAGES = [
    ("queued", "Waiting for the GPU"),
    ("preprocess", "Loading and resampling"),
    ("inference", "Sliding-window inference"),
    ("analysis", "Measuring regions and building surfaces"),
    ("done", "Complete"),
]


def _set(job_id: str, **kw):
    with _jobs_lock:
        _jobs[job_id].update(kw, updated=time.time())


def _case_label(files: list[dict]) -> str:
    name = files[0]["name"]
    name = re.sub(r"\.nii(\.gz)?$", "", name, flags=re.I)
    if len(files) > 1:
        name = re.sub(r"[_\-\.]?(flair|t1ce|t1gd|t1c|t1w?|t2w?)$", "", name, flags=re.I) or name
    return name[:80]


def _worker(job_id: str, run_id: str, input_path: str, input_info: dict, files: list[dict], tmpdir: Path):
    t_start = time.perf_counter()
    try:
        def progress(stage, frac, msg):
            _set(job_id, stage=stage, progress=round(frac, 4), message=msg)

        result = pipeline.run_inference(input_path, progress=progress)

        _set(job_id, stage="analysis", progress=0.0, message="Measuring predicted regions")
        t0 = time.perf_counter()
        label_map = analysis.label_map_from_regions(result.seg)
        stats = analysis.compute_stats(result.image, result.seg, label_map, result.spacing)
        display = analysis.display_volumes(result.image)
        _set(job_id, progress=0.4, message="Reconstructing 3D surfaces (marching cubes)")
        meshes = analysis.build_meshes(result.image, result.seg, result.spacing)
        t_analysis = time.perf_counter() - t0

        timings = {k: round(v, 3) for k, v in result.timings.items()}
        timings["analysis_s"] = round(t_analysis, 3)
        timings["total_s"] = round(time.perf_counter() - t_start, 3)

        status = pipeline.model_status()
        meta = {
            "label": _case_label(files),
            "mode": "trained" if result.weights_loaded else "demo",
            "input": {**input_info, "preprocessed_shape": [int(s) for s in label_map.shape],
                      "preprocessed_spacing_mm": [round(s, 4) for s in result.spacing],
                      "preprocessed_orientation": "RAS"},
            "modalities": pipeline.MODALITIES,
            "timings": timings,
            "model": {
                "architecture": status["architecture"],
                "parameters": status["parameters"],
                "device": status["device"],
                "device_name": status["device_name"],
                "roi_size": status["roi_size"],
                "overlap": status["overlap"],
                "windows": result.windows,
                "threshold": 0.5,
                "training_record": status["training_record"],
            },
            "stats": stats,
        }
        store.save_run(run_id, meta, display, label_map, result.affine, {**meshes})
        _set(job_id, stage="done", progress=1.0, message="Complete", run_id=run_id)
    except pipeline.InputValidationError as exc:
        _set(job_id, stage="error", error=str(exc))
    except Exception as exc:  # surfaced to the UI, logged to the console
        traceback.print_exc()
        _set(job_id, stage="error", error=f"{exc.__class__.__name__}: {exc}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ── API ───────────────────────────────────────────────────────────────────────

@app.get("/api/status")
def api_status():
    s = pipeline.model_status()
    sysinfo = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}",
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        sysinfo["gpu_memory_free_gb"] = round(free / 1e9, 2)
        sysinfo["gpu_memory_total_gb"] = round(total / 1e9, 2)
    with _jobs_lock:
        active = sum(1 for j in _jobs.values() if j["stage"] not in ("done", "error"))
    return {"model": s, "system": sysinfo, "active_jobs": active, "runs_stored": len(store.list_runs())}


@app.post("/api/analyze")
def api_analyze(files: List[UploadFile] = File(...), slots: Optional[List[str]] = Form(None)):
    UPLOAD_TMP.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(dir=UPLOAD_TMP))
    try:
        slots = slots or []
        saved = []
        for i, f in enumerate(files):
            name = Path(f.filename or f"upload_{i}").name
            if not pipeline.has_nifti_extension(name):
                raise pipeline.InputValidationError(f"“{name}” is not a .nii or .nii.gz file.")
            dest = tmpdir / f"{i}_{re.sub(r'[^A-Za-z0-9._-]', '_', name)}"
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out, length=4 * 1024 * 1024)
            slot = slots[i] if i < len(slots) and slots[i] in pipeline.SLOT_KEYS else None
            saved.append({"path": str(dest), "name": name, "slot": slot})
        input_path, info = pipeline.prepare_input(saved, tmpdir)
    except pipeline.InputValidationError as exc:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise

    job_id = uuid.uuid4().hex[:12]
    run_id = store.new_run_id()
    with _jobs_lock:
        _jobs[job_id] = {"id": job_id, "stage": "queued", "progress": 0.0, "message": "Waiting for the GPU",
                         "run_id": None, "error": None, "input": info, "created": time.time(), "updated": time.time()}
    threading.Thread(target=_worker, args=(job_id, run_id, input_path, info, saved, tmpdir), daemon=True).start()
    return {"job_id": job_id, "input": info}


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job")
        return dict(job)


@app.get("/api/runs")
def api_runs():
    return store.list_runs()


def _meta_or_404(run_id: str) -> dict:
    try:
        return store.load_meta(run_id)
    except KeyError:
        raise HTTPException(404, "Analysis not found")


@app.get("/api/runs/{run_id}")
def api_run(run_id: str):
    return _meta_or_404(run_id)


@app.delete("/api/runs/{run_id}")
def api_run_delete(run_id: str):
    _meta_or_404(run_id)
    store.delete_run(run_id)
    return {"deleted": run_id}


_VOLUMES = {"mod0", "mod1", "mod2", "mod3", "labels"}


@app.get("/api/runs/{run_id}/volume/{name}")
def api_volume(run_id: str, name: str):
    _meta_or_404(run_id)
    if name not in _VOLUMES:
        raise HTTPException(404, "Unknown volume")
    path = store.run_dir(run_id) / f"{name}.u8.gz"
    return FileResponse(path, media_type="application/octet-stream",
                        headers={"Content-Encoding": "gzip", "Cache-Control": "private, max-age=86400"})


@app.get("/api/runs/{run_id}/meshes")
def api_meshes(run_id: str):
    _meta_or_404(run_id)
    path = store.run_dir(run_id) / "meshes.json.gz"
    return FileResponse(path, media_type="application/json",
                        headers={"Content-Encoding": "gzip", "Cache-Control": "private, max-age=86400"})


@app.get("/api/runs/{run_id}/segmentation.nii.gz")
def api_download(run_id: str):
    meta = _meta_or_404(run_id)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", meta.get("label") or run_id)
    return FileResponse(store.run_dir(run_id) / "segmentation.nii.gz", media_type="application/gzip",
                        filename=f"{safe}_segmentation.nii.gz")


# ── frontend + Gradio ─────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def mount_gradio(fastapi_app: FastAPI) -> FastAPI:
    import gradio as gr
    from .gradio_ui import CSS, THEME, build_demo
    return gr.mount_gradio_app(fastapi_app, build_demo(), path="/gradio", theme=THEME, css=CSS)


app = mount_gradio(app)
