# GTAV Enhance Engine — AI-Powered Visual Upscaling

A computer vision project implementing an end-to-end deep learning pipeline for real-time graphics enhancement. A Generative Adversarial Network (GAN) transforms legacy GTA V visuals into enhanced, high-fidelity graphics using image-to-image translation. The model is trained in PyTorch, exported via ONNX, and compiled into an NVIDIA TensorRT engine for real-time inference.

[![Demo](https://img.shields.io/badge/View-Demo-blue?style=for-the-badge&logo=github)](https://ireepr.github.io/GTAV-Enhance-Engine/)


## System Architecture

```mermaid
flowchart LR
    subgraph PyTorch Training
    A["ResNet Generator\n+ PatchGAN Disc.\n+ VGG16 Loss"] 
    end
    subgraph Optimization
    B["ONNX Export\n(Static Comp. Graph)"]
    end
    subgraph Real-Time Engine
    C["TensorRT Engine\n(GPU Accelerated)"]
    end

    A -->|Weights .pth| B
    B -->|Graph .onnx| C

    style A fill:#1e1e1e,stroke:#00a67d,stroke-width:2px,color:#fff
    style B fill:#1e1e1e,stroke:#f3aa3a,stroke-width:2px,color:#fff
    style C fill:#1e1e1e,stroke:#76b900,stroke-width:2px,color:#fff
```

- **Generator**: 9-block ResNet with instance normalization for image-to-image translation
- **Discriminator**: PatchGAN classifier
- **Losses**: LSGAN adversarial loss + VGG16 perceptual loss (ReLU3_3 feature extraction)
- **Training**: Automatic Mixed Precision (AMP) with crash-recovery checkpointing
- **Inference**: ONNX export with static graph → TensorRT compilation (FP16 ready)

## Project Structure

```
.
├── training/
│   ├── models.py          # ResNet generator & PatchGAN discriminator
│   ├── loss.py            # Adversarial and VGG perceptual loss
│   ├── dataset.py         # Synchronized paired dataset loader
│   └── train.py           # AMP-enabled training loop
├── optimization/
│   ├── export_onnx.py     # Graph tracing and ONNX serialization
│   └── build_engine.py    # TensorRT engine compilation
├── upscale_image.py       # TensorRT inference script
├── index.html             # Interactive before/after comparison
└── requirements.txt
```

## Prerequisites

- **NVIDIA GPU** (Compute Capability 6.0+)
- **CUDA Toolkit 11.x / 12.x** and **cuDNN**
- **Python 3.10+**
- **NVIDIA TensorRT**
- **PyTorch** with CUDA support (`torch.cuda.is_available()` must return `True`)

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/your-username/gtav_enhance_engine.git
cd gtav_enhance_engine
pip install -r requirements.txt
```

#### CUDA Setup on WSL (Windows)

If running on WSL, you need to install the CUDA toolkit manually:

```bash
# Install the CUDA keyring (included in the repo)
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# Install CUDA toolkit and cuDNN
sudo apt-get install -y cuda-toolkit
sudo apt-get install -y libcudnn8 libcudnn8-dev
```

Verify your setup:

```bash
nvidia-smi          # Should display your GPU
nvcc --version      # Should show CUDA version
python -c "import torch; print(torch.cuda.is_available())"  # Should print True
```

### 2. Dataset Preparation

Download the paired datasets from Kaggle:

- [GTAV Enhanced Dataset](https://www.kaggle.com/datasets/reiper/gtav-enhanced-dataset-for-visual-place-recognition)
- [GTAV Legacy Dataset](https://www.kaggle.com/datasets/aniss7/gtav-legacy-dataset-for-visual-place-recognition)

Organize them into the following structure:

```
data/
├── enhanced/images/Area/Condition/image.jpg
└── legacy/images/Area/Condition/image.jpg
```

### 3. Pipeline Execution

**Step 1: Train the GAN Model**

```bash
cd training
python train.py
```

**Step 2: Export Computational Graph to ONNX**

```bash
cd ../optimization
python export_onnx.py
```

**Step 3: Compile TensorRT Engine**

```bash
python build_engine.py
```

**Step 4: Run Inference**

```bash
cd ..
python upscale_image.py ./images/input.jpg ./images/output.jpg
```

## Known Limitations

- **Hardware Constraints (Real-time Upscaling)**: Originally intended as a real-time post-processing injection script operating during active gameplay, doing so required a top-tier GPU to avoid framerate drops. Due to lack of such a highly powerful graphics card during development, the pipeline focuses on processing single images instead.
- The training data covers **urban environments** under **day and night** conditions only. The model may not generalize well to out-of-distribution scenarios such as:
- Rural or wilderness areas (forests, mountains, deserts)
- Extreme lighting conditions (sunsets, sunrises)
