bash <<'BASH'
set -Eeuo pipefail

COMFY=/workspace/ComfyUI
PY=/venv/main/bin/python
MODELS="$COMFY/models"
EDITOR="$COMFY/custom_nodes/comfyui-h3-editor"

COMFY_TAG=v0.44.0
EDITOR_REV=171ded843bb2a0fa56d89707c7a6d3a109cd69c2

RESERVE=6000000000
START_TIME=$(date +%s)

trap 'echo "INSTALLATION STOPPED at line $LINENO. Existing downloads retained. ComfyUI may still be stopped."' ERR

echo "=============================================="
echo " H3 EDITOR - REF2VA + SINGULARITY V1.3"
echo "=============================================="

test -d "$COMFY"
test -x "$PY"

echo "===== INITIAL ENVIRONMENT ====="

df -h /workspace
"$PY" --version
nvidia-smi

# Protect any existing tracked source modifications.

if [ -n "$(git -C "$COMFY" status --porcelain --untracked-files=no)" ]; then
    echo "ComfyUI contains tracked modifications."
    echo "Stopping to avoid overwriting existing work."
    exit 1
fi

if [ -d "$EDITOR/.git" ]; then
    if [ -n "$(git -C "$EDITOR" status --porcelain --untracked-files=no)" ]; then
        echo "H3 Editor contains tracked modifications."
        exit 1
    fi

    case "$(git -C "$EDITOR" remote get-url origin)" in
        *igorls/comfyui-h3-editor*) ;;
        *)
            echo "Existing H3 Editor is not the official repository."
            echo "Stopping to protect the existing installation."
            exit 1
            ;;
    esac
fi

echo "===== STOPPING COMFYUI ====="

supervisorctl stop comfyui

# ==============================================
# 1. INSTALL COMFYUI
# ==============================================

echo "===== COMFYUI $COMFY_TAG ====="

cd "$COMFY"

git fetch origin --tags
git rev-parse "$COMFY_TAG" >/dev/null
git checkout --detach "$COMFY_TAG"

# Preserve existing GPU package versions.

CONSTRAINTS=/tmp/h3-editor-constraints.txt

"$PY" -m pip freeze | \
    grep -Ei '^(torch|torchvision|torchaudio|numpy)==' \
    > "$CONSTRAINTS" || true

echo "Preserved package versions:"
cat "$CONSTRAINTS"

"$PY" -m pip install \
    --no-cache-dir \
    -c "$CONSTRAINTS" \
    -r requirements.txt

# ==============================================
# 2. OFFICIAL H3 EDITOR
# ==============================================

echo "===== INSTALLING H3 EDITOR v0.18.1 ====="

mkdir -p "$COMFY/custom_nodes"

if [ ! -d "$EDITOR/.git" ]; then
    git clone \
        https://github.com/igorls/comfyui-h3-editor.git \
        "$EDITOR"
fi

cd "$EDITOR"

git fetch origin "$EDITOR_REV"
git checkout --detach "$EDITOR_REV"

"$PY" -m pip install \
    --no-cache-dir \
    -c "$CONSTRAINTS" \
    -r requirements.txt

# ==============================================
# 3. MODEL DIRECTORIES
# ==============================================

mkdir -p \
    "$MODELS/diffusion_models" \
    "$MODELS/text_encoders" \
    "$MODELS/vae" \
    "$MODELS/loras" \
    "$MODELS/latent_upscale_models" \
    "$MODELS/vae_approx" \
    "$COMFY/user/default/workflows"

# ==============================================
# DOWNLOAD AND VALIDATION FUNCTIONS
# ==============================================

free_bytes() {
    df -B1 --output=avail "$MODELS" | tail -1 | tr -d ' '
}

validate_model() {
    "$PY" - "$1" <<'PY'
import sys
from safetensors import safe_open

try:
    with safe_open(sys.argv[1], framework="pt", device="cpu") as f:
        if not list(f.keys()):
            raise ValueError("No tensors found")
except Exception as e:
    print(f"Invalid safetensors: {e}")
    sys.exit(1)
PY
}

download() {
    local URL="$1"
    local OUT="$2"
    local EXPECTED="$3"
    local PART="${OUT}.part"
    local EXISTING=0
    local NEEDED
    local FREE

    mkdir -p "$(dirname "$OUT")"

    if [ -f "$OUT" ]; then
        if validate_model "$OUT"; then
            echo "Already present: $(basename "$OUT")"
            return 0
        else
            echo "Invalid existing file: $OUT"
            echo "Inspect before deleting or replacing."
            return 1
        fi
    fi

    if [ -f "$PART" ]; then
        if validate_model "$PART"; then
            mv "$PART" "$OUT"
            echo "Recovered: $(basename "$OUT")"
            return 0
        fi

        EXISTING=$(stat -c%s "$PART")
    fi

    NEEDED=$((EXPECTED - EXISTING))
    [ "$NEEDED" -ge 0 ] || NEEDED=0

    FREE=$(free_bytes)

    if [ "$FREE" -lt "$((NEEDED + RESERVE))" ]; then
        echo "Insufficient safe disk space for:"
        echo "$OUT"
        df -h "$MODELS"
        return 1
    fi

    echo
    echo "===== DOWNLOADING: $(basename "$OUT") ====="

    wget -c \
        --tries=5 \
        --timeout=60 \
        --progress=bar:force:noscroll \
        "$URL" \
        -O "$PART"

    validate_model "$PART"
    mv "$PART" "$OUT"

    echo "Verified: $(basename "$OUT")"
    df -h "$MODELS"
}

HF=https://huggingface.co
H3="$HF/Comfy-Org/MiniMax-H3/resolve/main"
PIKA="$HF/Pika-Labs/Pika-H3-Flex-Turbo-LoRA/resolve/main"

# ==============================================
# 4. ORIGINAL MINIMAX H3 REF2VA
# ==============================================

download \
    "$H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" \
    "$MODELS/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" \
    21200000000

# ==============================================
# 5. SINGULARITY V1.3 PRUNED INT8
# ==============================================

download \
    "$HF/WarmBloodAban/Minimax-h3_Singularity/resolve/main/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors" \
    "$MODELS/diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors" \
    21200000000

# ==============================================
# 6. SHARED TEXT ENCODER AND VAEs
# ==============================================

download \
    "$H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
    "$MODELS/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
    15800000000

download \
    "$H3/vae/minimax_h3_video_vae_fp16.safetensors" \
    "$MODELS/vae/minimax_h3_video_vae_fp16.safetensors" \
    5300000000

download \
    "$H3/vae/minimax_h3_audio_vae_fp32.safetensors" \
    "$MODELS/vae/minimax_h3_audio_vae_fp32.safetensors" \
    650000000

# ==============================================
# 7. PIKA TURBO 4-STEP
# ==============================================

download \
    "$PIKA/pika_h3_flex_turbo_4step_ref2va.safetensors" \
    "$MODELS/loras/pika_h3_flex_turbo_4step_ref2va.safetensors" \
    3950000000

# ==============================================
# 8. PIKA TURBO HD 8-STEP
# ==============================================

download \
    "$PIKA/pika_h3_flex_turbo_8step_hd_ref2va.safetensors" \
    "$MODELS/loras/pika_h3_flex_turbo_8step_hd_ref2va.safetensors" \
    3950000000

# ==============================================
# 9. LATENT UPSCALER
# ==============================================

download \
    "$HF/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors" \
    "$MODELS/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors" \
    750000000

# ==============================================
# 10. LIVE PREVIEW VAE
# ==============================================

download \
    "$HF/OzzyGT/taeh3/resolve/main/taeh3.safetensors" \
    "$MODELS/vae_approx/taeh3.safetensors" \
    40000000

# ==============================================
# 11. PIKA FLEX 6-STEP
# Lower priority - download if space permits.
# ==============================================

if [ "$(free_bytes)" -ge "$((2100000000 + RESERVE))" ] || \
   [ -f "$MODELS/loras/pika_h3_flex_ref2va_v1_bf16.safetensors" ]; then

    download \
        "$H3/loras/pika_h3_flex_ref2va_v1_bf16.safetensors" \
        "$MODELS/loras/pika_h3_flex_ref2va_v1_bf16.safetensors" \
        2100000000

else
    echo "Skipping Pika 6-step to preserve disk space."
fi

# ==============================================
# 12. OFFICIAL PIKA SIX-STEP WORKFLOW
# ==============================================

echo "===== DOWNLOADING PIKA FLEX WORKFLOW ====="

WORKFLOW="$COMFY/user/default/workflows/Pika_H3_Flex_Ref2VA_6step.json"

if wget --tries=3 --timeout=30 \
    "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/video_pika_h3_flex_ref2va.json" \
    -O "${WORKFLOW}.part"; then

    if "$PY" -m json.tool "${WORKFLOW}.part" >/dev/null; then
        mv "${WORKFLOW}.part" "$WORKFLOW"
        echo "Official Pika workflow installed."
    else
        echo "Workflow validation failed."
    fi
else
    echo "Optional workflow download failed."
fi

# ==============================================
# 13. RECORD INSTALLED VERSIONS
# ==============================================

echo "===== RECORDING SOFTWARE VERSIONS ====="

{
    echo "ComfyUI:"
    git -C "$COMFY" rev-parse HEAD
    git -C "$COMFY" describe --tags --always

    echo
    echo "H3 Editor:"
    git -C "$EDITOR" rev-parse HEAD
    git -C "$EDITOR" describe --tags --always

    echo
    "$PY" --version

    "$PY" -c \
        'import torch; print("PyTorch:", torch.__version__); print("CUDA:", torch.version.cuda)'

    echo
    nvidia-smi

} | tee /workspace/h3-install-versions.txt

# ==============================================
# 14. RESTART COMFYUI
# ==============================================

echo "===== STARTING COMFYUI ====="

supervisorctl start comfyui

sleep 8

supervisorctl status comfyui

# ==============================================
# 15. FINAL REPORT
# ==============================================

echo
echo "===== INSTALLED DIFFUSION MODELS ====="
ls -lh "$MODELS/diffusion_models"

echo
echo "===== INSTALLED LORAS ====="
ls -lh "$MODELS/loras"

echo
echo "===== TOTAL MODEL STORAGE ====="
du -sh "$MODELS"

echo
echo "===== REMAINING DISK SPACE ====="
df -h /workspace

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo
echo "=============================================="
echo " INSTALLATION FINISHED"
echo " Time: $((ELAPSED / 60))m $((ELAPSED % 60))s"
echo " Versions: /workspace/h3-install-versions.txt"
echo "=============================================="

BASH
