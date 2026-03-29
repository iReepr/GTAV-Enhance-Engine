"""Single-image inference using a TensorRT engine.

Loads a compiled TensorRT engine, runs inference on a single input image,
and saves the enhanced result.

Note: Originally, this project aimed for real-time upscaling via a script 
during gameplay, but due to the requirement for a very powerful GPU 
(hardware constraints), it was adapted to process single images instead.
"""

import argparse
import cv2
import numpy as np
import tensorrt as trt
import torch

# --- DEFAULT CONFIGURATION ---
DEFAULT_ENGINE = "./models/onnx/gta_enhancer_v1.engine"
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Upscale a GTA V image using a TensorRT engine.")
    parser.add_argument("input", help="Path to the input image.")
    parser.add_argument("output", help="Path to save the enhanced output image.")
    parser.add_argument("--engine", default=DEFAULT_ENGINE, help=f"Path to the TensorRT engine (default: {DEFAULT_ENGINE}).")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help=f"Inference width (default: {DEFAULT_WIDTH}).")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help=f"Inference height (default: {DEFAULT_HEIGHT}).")
    parser.add_argument("--brightness", type=float, default=1.0, help="Brightness boost factor (default: 1.0).")
    return parser.parse_args()


def run_inference(input_path, output_path, engine_path, width, height, brightness):
    """Run TensorRT inference on a single image and save the result.

    Args:
        input_path: Path to the input image.
        output_path: Path to save the enhanced output.
        engine_path: Path to the compiled TensorRT engine.
        width: Inference width in pixels.
        height: Inference height in pixels.
        brightness: Brightness multiplier applied to the output.
    """
    print("Starting TensorRT inference...")

    img_bgr = cv2.imread(input_path)
    if img_bgr is None:
        print(f"Error: Cannot read {input_path}. Does the file exist?")
        return

    # Initialize the TensorRT engine
    logger = trt.Logger(trt.Logger.WARNING)
    print(f"Loading engine: {engine_path}...")
    with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()

    # Allocate VRAM via PyTorch
    device = torch.device("cuda")
    input_tensor = torch.empty((1, 3, height, width), dtype=torch.float32, device=device)
    output_tensor = torch.empty((1, 3, height, width), dtype=torch.float32, device=device)

    bindings = [0] * engine.num_io_tensors
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            bindings[i] = int(input_tensor.data_ptr())
        else:
            bindings[i] = int(output_tensor.data_ptr())

    print("Engine loaded. Processing image...")

    # Preprocessing
    img_resized = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    img_normalized = (img_rgb.astype(np.float32) / 127.5) - 1.0
    input_np = np.expand_dims(np.transpose(img_normalized, (2, 0, 1)), axis=0)
    input_np = np.ascontiguousarray(input_np)

    # Inference
    input_tensor.copy_(torch.from_numpy(input_np))
    context.execute_v2(bindings=bindings)
    output_np = output_tensor.cpu().numpy()[0]

    # Post-processing
    output_float = (output_np * 0.5) + 0.5
    output_float = output_float * 255.0 * brightness
    output_rgb = np.clip(output_float, 0, 255).astype(np.uint8)

    output_rgb = np.transpose(output_rgb, (1, 2, 0))
    output_rgb = np.ascontiguousarray(output_rgb)

    output_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)

    cv2.imwrite(output_path, output_bgr)
    print(f"Inference complete! Result saved to: {output_path}")


if __name__ == "__main__":
    args = parse_args()
    run_inference(args.input, args.output, args.engine, args.width, args.height, args.brightness)