"""Export a trained PyTorch generator to ONNX format.

Loads a trained ResnetGenerator checkpoint, traces it with a dummy input,
and exports a static-shape ONNX model optimized for TensorRT conversion.
"""

import os
import sys
import torch
import torch.onnx

sys.path.append(os.path.abspath("../training"))
from models import ResnetGenerator

# --- CONFIGURATION ---
MODEL_PATH = "../models/checkpoints/generator_epoch_10.pth"
EXPORT_DIR = "../models/onnx"
ONNX_FILENAME = "gta_enhancer_v1.onnx"

HEIGHT = 1080
WIDTH = 1920


def export_to_onnx():
    """Export the trained generator model to ONNX format."""
    print("Starting ONNX export process...")
    os.makedirs(EXPORT_DIR, exist_ok=True)
    onnx_path = os.path.join(EXPORT_DIR, ONNX_FILENAME)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = ResnetGenerator().to(device)

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file {MODEL_PATH} does not exist.")
        return

    generator.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    generator.eval()
    print("PyTorch model loaded and set to eval mode.")

    # Dummy input for ONNX tracing: (batch, channels, height, width)
    dummy_input = torch.randn(1, 3, HEIGHT, WIDTH, device=device)
    print(f"Tracing tensor generated: 1 RGB image at {WIDTH}x{HEIGHT}.")

    print("Translating model to ONNX... (this may take a few seconds)")
    torch.onnx.export(
        generator,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input_image'],
        output_names=['output_image'],
    )

    print(f"ONNX model exported successfully to: {onnx_path}")


if __name__ == "__main__":
    export_to_onnx()