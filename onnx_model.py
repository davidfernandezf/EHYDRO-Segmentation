# =============================================================================
# ONNX MODEL LOADING (NVIDIA GPU IF AVAILABLE; OTHERWISE CPU)
# =============================================================================

import importlib.util
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from constants import MODEL_PATH, MODEL_URL


def _cuda_paths():
    """Add the CUDA and cuDNN folders installed with pip (onnxruntime-gpu[cuda,cudnn])
    to the library search path. cuDNN loads some of its libraries by name and
    cannot find them otherwise."""
    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations if spec else []):
        for folder in [*Path(root).glob("*/bin"), *Path(root).glob("*/lib")]:
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ.get('PATH', '')}"
            if hasattr(os, "add_dll_directory"):      # Windows
                os.add_dll_directory(str(folder))
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass


def load_model():
    """Return the ONNX session and the name of its input. The model is tested on a
    small image: if the GPU fails, a warning is printed and the CPU is used."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}\n"
                                f"Download it from {MODEL_URL} and save it in the model/ folder.")
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                 if p in ort.get_available_providers()]
    if "CUDAExecutionProvider" in providers:
        _cuda_paths()

    ort.set_default_logger_severity(4)          # no internal messages during the test
    session = ort.InferenceSession(str(MODEL_PATH), providers=providers)
    input_name = session.get_inputs()[0].name
    if hasattr(session, "disable_fallback"):    # a GPU failure raises here, not halfway through the run
        session.disable_fallback()
    try:
        session.run(None, {input_name: np.zeros((1, 3, 256, 256), np.float32)})
    except Exception:
        session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    ort.set_default_logger_severity(3)

    if "CUDAExecutionProvider" in session.get_providers():
        print("Model loaded on the GPU.")
    elif "CUDAExecutionProvider" in providers:
        print("WARNING: the GPU did not work (CUDA/cuDNN); the model runs on the CPU.")
    else:
        print("Model loaded on the CPU (onnxruntime-gpu is not installed).")
    return session, input_name
