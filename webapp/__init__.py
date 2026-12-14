"""
Web application layer for the 3D brain tumor segmentation pipeline.

Nothing in this package re-implements the model or the preprocessing: it
imports `inference_transforms` from src/dataset.py and `load_model` from
src/model.py, and runs MONAI's `sliding_window_inference` with exactly the
settings app.py has always used. The package only adds input validation,
result analysis (volumes, surfaces, slice data for the browser), run history,
and an HTTP API for the custom frontend in webapp/static/.
"""
