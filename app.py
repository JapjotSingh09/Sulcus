"""
Entry point for the brain-tumor-segmentation-3d web application.

    python app.py                 # http://127.0.0.1:7860
    python app.py --port 8000 --host 0.0.0.0

Real 3D volumetric input/output: upload a 4-modality NIfTI volume (or four
co-registered 3D volumes), get a full 3D segmentation back, explored in a
slice viewer (axial / coronal / sagittal) and a 3D surface view built from the
predicted masks. Inference is genuinely volumetric -- sliding-window
inference over the entire 3D volume, not a 2D slice classifier.

Layout:
  webapp/pipeline.py   model loading + the original inference pipeline
                       (src/dataset.py transforms, src/model.py network,
                       MONAI sliding-window inference, sigmoid + 0.5 threshold)
  webapp/server.py     FastAPI host: custom frontend at /, JSON API at /api,
                       the original Gradio interface at /gradio
  webapp/static/       frontend (HTML/CSS/JS, Three.js for 3D)

If checkpoints/best_model.pth is absent, the app runs in a clearly-labeled
DEMO MODE everywhere: the full pipeline runs for real, but the network is
untrained, so the segmentation shown is not meaningful.

`demo` (the Gradio Blocks) is still exported for tools that expect it.
"""

import argparse
import os

from webapp.gradio_ui import MODE_BANNER, WEIGHTS_LOADED, build_demo, render_slice_overlay, segment  # noqa: F401

demo = build_demo()


def main():
    parser = argparse.ArgumentParser(description="Brain Tumor Segmentation 3D — web application")
    parser.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
    args = parser.parse_args()

    import uvicorn
    from webapp.server import app

    mode = "trained checkpoint loaded" if WEIGHTS_LOADED else "DEMO MODE (no checkpoint, untrained network)"
    print(f"\n  Brain Tumor Segmentation 3D — {mode}")
    print(f"  Web application:    http://{args.host}:{args.port}/")
    print(f"  Classic Gradio UI:  http://{args.host}:{args.port}/gradio\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
