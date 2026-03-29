"""Build a TensorRT engine from an ONNX model.

Parses the exported ONNX file and compiles it into a TensorRT engine
optimized for the target GPU.
"""

import os
import tensorrt as trt

# --- CONFIGURATION ---
ONNX_FILE_PATH = "../models/onnx/gta_enhancer_v1.onnx"
ENGINE_FILE_PATH = "../models/onnx/gta_enhancer_v1.engine"


def build_engine():
    """Compile an ONNX model into a TensorRT engine."""
    print("Starting TensorRT compilation...")

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)

    # Explicit batch mode (required for ONNX)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    print(f"Reading ONNX file: {ONNX_FILE_PATH}...")
    success = parser.parse_from_file(ONNX_FILE_PATH)
    if not success:
        print("Error parsing ONNX file:")
        for idx in range(parser.num_errors):
            print(parser.get_error(idx))
        return

    print("ONNX file parsed successfully. Configuring optimization...")
    config = builder.create_builder_config()

    # Allow 4 GB of VRAM for TensorRT optimization workspace
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024 * 1024 * 1024)

    # FP16 mode (uncomment to enable half-precision for faster inference)
    # if builder.platform_has_fast_fp16:
    #     config.set_flag(trt.BuilderFlag.FP16)
    #     print("FP16 mode enabled.")

    print("Building TensorRT engine... (this may take 2-5 minutes)")
    serialized_engine = builder.build_serialized_network(network, config)

    if serialized_engine is None:
        print("TensorRT compilation failed.")
        return

    with open(ENGINE_FILE_PATH, "wb") as f:
        f.write(serialized_engine)

    print(f"TensorRT engine saved to: {ENGINE_FILE_PATH}")


if __name__ == "__main__":
    build_engine()