"""
The original Gradio interface from app.py, kept as a lightweight "classic"
view (mounted at /gradio by webapp.server). The segment() / overlay logic is
the same as before; only the model is now shared with the web API through
webapp.pipeline so it is loaded once per process.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import gradio as gr  # noqa: E402

from .pipeline import (  # noqa: E402
    REGION_NAMES, InputValidationError, get_model, has_nifti_extension, prepare_input, run_inference,
)

_, WEIGHTS_LOADED = get_model()

MODE_BANNER = (
    "**Trained model loaded** — this segmentation reflects a model fine-tuned on real BraTS-format volumes."
    if WEIGHTS_LOADED else
    "**Demo mode — no trained checkpoint found.** The full 3D pipeline (NIfTI "
    "loading, resampling, sliding-window inference over the entire volume) runs "
    "for real, but the network is untrained, so the segmentation below isn't "
    "meaningful. Train with `src/train.py` (see README) and the app will "
    "switch to real predictions once `checkpoints/best_model.pth` exists."
)

OVERLAY_COLOURS = {"WT": (0.89, 0.71, 0.28, 0.30), "TC": (0.83, 0.42, 0.23, 0.45), "ET": (0.70, 0.15, 0.23, 0.65)}


def render_slice_overlay(image_vol, seg_masks, slice_frac=0.5):
    """image_vol: (4,H,W,D) input; seg_masks: (3,H,W,D) binary TC/WT/ET masks."""
    depth = image_vol.shape[-1]
    z = min(int(depth * slice_frac), depth - 1)

    base = image_vol[1, :, :, z]  # T1w channel for the background slice
    base = (base - base.min()) / (base.max() - base.min() + 1e-8)

    fig, ax = plt.subplots(figsize=(5, 5), facecolor="#F7F7F2")
    ax.imshow(base.T, cmap="gray", origin="lower")

    for name, mask in zip(REGION_NAMES, seg_masks):
        region_slice = mask[:, :, z]
        overlay = np.zeros((*region_slice.shape, 4))
        overlay[region_slice > 0] = OVERLAY_COLOURS[name]
        ax.imshow(overlay.transpose(1, 0, 2), origin="lower")

    ax.axis("off")
    ax.set_title(f"Axial slice {z}/{depth} — gold = WT, terracotta = TC, crimson = ET", color="#26332F", fontsize=9)
    fig.tight_layout()

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return buf


def segment(nifti_file, slice_position):
    if nifti_file is None:
        return None, MODE_BANNER
    path = nifti_file if isinstance(nifti_file, str) else getattr(nifti_file, "name", None)
    if not path or not has_nifti_extension(path):
        raise gr.Error("Upload a .nii or .nii.gz file.")
    try:
        input_path, _ = prepare_input([{"path": path, "name": path.replace("\\", "/").split("/")[-1], "slot": None}], None)
        result = run_inference(input_path)
    except InputValidationError as exc:
        raise gr.Error(str(exc))
    overlay_img = render_slice_overlay(result.image, result.seg, slice_frac=slice_position)
    return overlay_img, MODE_BANNER


THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#EEF4F2", c100="#DCE9E5", c200="#BFD7D0", c300="#9CC3B9", c400="#76AFA5",
                                c500="#4F8A7F", c600="#36695F", c700="#244C43", c800="#1C3C35", c900="#142B26",
                                c950="#0D1D19"),
    neutral_hue=gr.themes.Color(c50="#F7F7F2", c100="#F0F1EB", c200="#E5E7DF", c300="#D3D6CC", c400="#A9AEA3",
                                c500="#7D847B", c600="#5B635D", c700="#3F4944", c800="#26332F", c900="#1B2522",
                                c950="#111816"),
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_sm,
).set(body_background_fill="#F7F7F2", block_background_fill="#FFFFFF", block_border_color="#E5E7DF")

CSS = """
.gradio-container {max-width: 1080px !important}
h1, h2 {font-family: Manrope, Inter, sans-serif; font-weight: 500; letter-spacing: -0.02em; color: #244C43}
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Brain Tumor Segmentation 3D — classic interface") as demo:
        gr.Markdown("# Brain Tumor Segmentation — classic interface")
        gr.Markdown(
            "Upload a 4-modality NIfTI volume (MSD Task01_BrainTumour layout: "
            "FLAIR, T1w, T1gd, T2w stacked as a single 4D `.nii.gz`). Inference "
            "runs on the **full 3D volume** via sliding-window prediction, not a "
            "2D slice classifier. The full workspace is at [the main site](/)."
        )
        status = gr.Markdown(MODE_BANNER)

        with gr.Row():
            with gr.Column():
                file_input = gr.File(label="4-modality NIfTI volume (.nii.gz)", file_types=[".gz", ".nii"])
                slice_slider = gr.Slider(0.1, 0.9, value=0.5, label="Axial slice position (fraction through volume)")
                submit_btn = gr.Button("Segment", variant="primary")
            with gr.Column():
                output_image = gr.Image(label="Segmentation overlay (axial slice)")

        submit_btn.click(fn=segment, inputs=[file_input, slice_slider], outputs=[output_image, status])

        gr.Markdown(
            "---\n"
            "**This is a research and portfolio tool, not a medical device.** Not "
            "validated for clinical use. Any actual diagnosis requires a "
            "radiologist and the full clinical picture.\n\n"
            "Dataset: Medical Segmentation Decathlon Task01_BrainTumour "
            "([medicaldecathlon.com](http://medicaldecathlon.com/)), sourced from "
            "the BraTS 2016/2017 challenge."
        )
    return demo
