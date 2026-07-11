#!/usr/bin/env bash
# SplatCraft dependency installer
# Run: bash scripts/install_deps.sh

set -e

echo "=== SplatCraft Dependency Installer ==="

# Check CUDA
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ nvidia-smi not found. Install NVIDIA drivers first."
    exit 1
fi
echo "✅ NVIDIA GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# COLMAP is a system package, not a pip one -- we can only check for it.
echo ""
echo "=== Checking COLMAP ==="
if command -v colmap &> /dev/null; then
    echo "✅ COLMAP found: $(command -v colmap)"
else
    echo "⚠ COLMAP not on PATH. Install it from https://colmap.github.io"
    echo "  On Windows, put <colmap>/bin on PATH -- SplatCraft adds the sibling"
    echo "  <colmap>/lib itself, which is where the DLLs live."
fi

# Install SplatCraft + its Python deps (numpy, plyfile, trimesh, open3d, coacd)
echo ""
echo "=== Installing SplatCraft ==="
pip install -e ".[gui]"

# PyTorch, needed by nerfstudio
echo ""
echo "=== Checking PyTorch ==="
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.cuda.is_available()}')" 2>/dev/null || {
    echo "Installing PyTorch with CUDA..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
}

# nerfstudio provides ns-train / ns-export, which Stage 2 shells out to
echo ""
echo "=== Installing nerfstudio ==="
pip install -e ".[train]" 2>/dev/null || {
    echo "⚠ pip install failed, trying from source..."
    pip install git+https://github.com/nerfstudio-project/nerfstudio.git
}

echo ""
echo "=== Verification ==="
splatcraft check

echo ""
echo "=== Done! ==="
echo "Run: splatcraft build <photo_dir>"
echo "  or: splatcraft gui"
