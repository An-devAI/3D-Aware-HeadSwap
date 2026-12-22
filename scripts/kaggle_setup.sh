#!/usr/bin/env bash
# ==============================================================================
# Fast Kaggle Dual-T4 Setup Script for 3D-Aware Video Head Swapping
# - Locks Kaggle's pre-installed PyTorch/TorchVision ABI via pip constraints.
# - Compiles diff_gaussian_rasterization_32d exclusively for Turing sm_75 (~45s).
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5}"
export FORCE_CUDA="1"
export MAX_JOBS="${MAX_JOBS:-4}"

if [[ -d "/kaggle/working" ]]; then
    WHEEL_DIR="${WHEEL_DIR:-/kaggle/working/wheels}"
    BUILD_TMP="${BUILD_TMP:-/tmp/headswap_build}"
else
    WHEEL_DIR="${WHEEL_DIR:-${PROJECT_ROOT}/.wheels}"
    BUILD_TMP="${BUILD_TMP:-/tmp/headswap_build}"
fi
mkdir -p "${WHEEL_DIR}" "${BUILD_TMP}" "${PROJECT_ROOT}/third_party" "${PROJECT_ROOT}/assets" "${PROJECT_ROOT}/ckpts"

echo "============================================================"
echo "[1/5] Inspecting GPU, CUDA, and PyTorch Environment"
echo "============================================================"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
fi

CONSTRAINT_FILE="${BUILD_TMP}/torch_constraints.txt"
read -r PY_TAG CU_TAG PT_VER < <(python3 - "${CONSTRAINT_FILE}" <<'PY'
import pathlib, sys, torch, torchvision
cfile = pathlib.Path(sys.argv[1])
pt_full = torch.__version__
tv_full = torchvision.__version__
lines = [f"torch=={pt_full}", f"torchvision=={tv_full}"]
try:
    import torchaudio
    lines.append(f"torchaudio=={torchaudio.__version__}")
except Exception:
    pass
cfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
cu_tag = "cu" + (torch.version.cuda or "121").replace(".", "")
pt_ver = pt_full.split("+")[0]
print(py_tag, cu_tag, pt_ver)
PY
)
echo "Detected Python=${PY_TAG}, CUDA=${CU_TAG}, PyTorch=${PT_VER}, TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"

echo "============================================================"
echo "[2/5] Ensuring OMG-Avatar Reference Source Is Available"
echo "============================================================"
if [[ -d "${PROJECT_ROOT}/../OMG-Avatar/core" ]]; then
    echo "Found sibling OMG-Avatar at ${PROJECT_ROOT}/../OMG-Avatar"
elif [[ -d "${PROJECT_ROOT}/third_party/OMG-Avatar/core" ]]; then
    echo "Found bundled third_party/OMG-Avatar"
elif [[ -d "/kaggle/input/omg-avatar/OMG-Avatar/core" ]]; then
    ln -sfn "/kaggle/input/omg-avatar/OMG-Avatar" "${PROJECT_ROOT}/third_party/OMG-Avatar"
    echo "Linked OMG-Avatar from /kaggle/input/omg-avatar/OMG-Avatar"
else
    echo "Cloning JianqiangRen/OMG-Avatar into third_party/OMG-Avatar..."
    git clone --depth 1 https://github.com/JianqiangRen/OMG-Avatar.git "${PROJECT_ROOT}/third_party/OMG-Avatar"
fi

echo "============================================================"
echo "[3/5] Installing Python Dependencies (Preserving Torch ABI)"
echo "============================================================"
python3 -m pip install -q -c "${CONSTRAINT_FILE}" --only-binary=onnx,lmdb -r "${PROJECT_ROOT}/requirements.txt"
python3 -m pip install -q -c "${CONSTRAINT_FILE}" bitsandbytes 2>/dev/null || true

echo "============================================================"
echo "[4/5] Installing PyTorch3D (Prebuilt Wheel or Cached Build)"
echo "============================================================"
if python3 -c "import pytorch3d; print('PyTorch3D already installed:', pytorch3d.__version__)" 2>/dev/null; then
    true
elif compgen -G "${WHEEL_DIR}/pytorch3d-*.whl" >/dev/null; then
    echo "Installing PyTorch3D from cached wheel..."
    python3 -m pip install -q --no-deps "${WHEEL_DIR}"/pytorch3d-*.whl
else
    P3D_URL="https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/${PY_TAG}_${CU_TAG}_pyt${PT_VER//./}/download.html"
    echo "Attempting prebuilt PyTorch3D install..."
    if ! python3 -m pip install -q --no-index --no-cache-dir pytorch3d -f "${P3D_URL}" 2>/dev/null; then
        if ! python3 -m pip install -q -c "${CONSTRAINT_FILE}" --extra-index-url https://miropsota.github.io/torch_packages_builder "pytorch3d" 2>/dev/null; then
            echo "Building PyTorch3D (@main) wheel for sm_${TORCH_CUDA_ARCH_LIST} (cached to ${WHEEL_DIR})..."
            python3 -m pip wheel --no-build-isolation --no-deps \
                "git+https://github.com/facebookresearch/pytorch3d.git@main" \
                -w "${WHEEL_DIR}"
            python3 -m pip install -q --no-deps "${WHEEL_DIR}"/pytorch3d-*.whl
        fi
    fi
fi

echo "============================================================"
echo "[5/5] Building/Installing diff_gaussian_rasterization_32d"
echo "============================================================"
if python3 -c "import diff_gaussian_rasterization_32d; print('diff_gaussian_rasterization_32d already installed')" 2>/dev/null; then
    true
elif compgen -G "${PROJECT_ROOT}/prebuilt_wheels/diff_gaussian_rasterization_32d-*-${PY_TAG}-*.whl" >/dev/null && \
     python3 -m pip install -q --no-deps "${PROJECT_ROOT}"/prebuilt_wheels/diff_gaussian_rasterization_32d-*-"${PY_TAG}"-*.whl && \
     python3 -c "import diff_gaussian_rasterization_32d" 2>/dev/null; then
    echo "Installed diff_gaussian_rasterization_32d from bundled prebuilt wheel (${PY_TAG})!"
elif compgen -G "${WHEEL_DIR}/diff_gaussian_rasterization_32d-*.whl" >/dev/null; then
    echo "Installing diff_gaussian_rasterization_32d from cached wheel..."
    python3 -m pip install -q --no-deps "${WHEEL_DIR}"/diff_gaussian_rasterization_32d-*.whl
else
    if [[ -f "${PROJECT_ROOT}/third_party/diff-gaussian-rasterization/setup.py" ]]; then
        RAST_SRC="${PROJECT_ROOT}/third_party/diff-gaussian-rasterization"
        echo "Using bundled 32D rasterizer source at ${RAST_SRC}"
    else
        RAST_SRC="${BUILD_TMP}/diff-gaussian-rasterization"
        rm -rf "${RAST_SRC}"
        echo "Cloning xg-chu/diff-gaussian-rasterization (32-channel 3DGS)..."
        git clone --depth 1 --recurse-submodules https://github.com/xg-chu/diff-gaussian-rasterization.git "${RAST_SRC}"
    fi

    # Copy to writable tmp dir before patching headers and compiling
    RAST_BUILD="${BUILD_TMP}/rast_compile"
    rm -rf "${RAST_BUILD}"
    cp -r "${RAST_SRC}" "${RAST_BUILD}"

    python3 - "${RAST_BUILD}" <<'PY'
import pathlib, sys
rast = pathlib.Path(sys.argv[1])
for header in rast.rglob("*.h"):
    txt = header.read_text(encoding="utf-8", errors="ignore")
    if ("uintptr_t" in txt or "uint32_t" in txt or "uint64_t" in txt) and "<cstdint>" not in txt:
        header.write_text("#include <cstdint>\n" + txt, encoding="utf-8")
        print(f"Patched #include <cstdint> into {header}")
PY

    echo "Compiling diff_gaussian_rasterization_32d for TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}..."
    python3 -m pip wheel --no-build-isolation --no-deps "${RAST_BUILD}" -w "${WHEEL_DIR}"
    python3 -m pip install -q --no-deps "${WHEEL_DIR}"/diff_gaussian_rasterization_32d-*.whl
fi

echo "============================================================"
echo "Environment Verification Summary"
echo "============================================================"
python3 - <<'PY'
import torch
import pytorch3d
import diffusers
import diff_gaussian_rasterization_32d
print(f"PyTorch:   {torch.__version__} (CUDA available={torch.cuda.is_available()}, GPUs={torch.cuda.device_count()})")
for idx in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(idx)
    print(f"  cuda:{idx} -> {props.name} ({props.total_memory / (1024**3):.2f} GB, sm_{props.major}{props.minor})")
print(f"PyTorch3D: {pytorch3d.__version__}")
print(f"Diffusers: {diffusers.__version__}")
print("32D 3DGS:  OK (diff_gaussian_rasterization_32d imported)")
PY
echo "Setup complete!"
