#!/usr/bin/env bash
# H3 Editor on a Vast.ai ComfyUI instance: sets everything up, and switches editor versions.
#
#   bash /workspace/h3.sh            set up the instance with your version of H3 Editor
#   bash /workspace/h3.sh lean       the same, with only the models for PRISM + HyperFlow (about 59 GB),
#                                    and the Video Helper Suite (VHS) nodes
#   bash /workspace/h3.sh original   use the original H3 Editor instead
#   bash /workspace/h3.sh previous   use your version as it was before the last update
#   bash /workspace/h3.sh mine       go back to your current version
#   bash /workspace/h3.sh status     show which version is installed
#
# On an instance this script has already set up, "original", "previous" and "mine" only swap
# the editor and restart ComfyUI. On a new one they run the whole setup first.
# Running it again is safe: files already downloaded are kept.
set -Eeuo pipefail

# --------------------------------------------------------------------------
# Versions. Change these lines when there is something new.
# --------------------------------------------------------------------------
COMFY_TAG=v0.44.0

# Your version: reference videos, Pika H3 Flex, render times, camera controls, reference size, the @Name warning, the PRISM + HyperFlow finish, the HyperFlow memory guard, the block swap with a HyperFlow finish and its depth slider, and several takes of one clip in the queue.
MINE_REV=e71488f9c7b966d8d72a4a21bf5e065151c5eab0
# Your version before the last update, to go back to: the HyperFlow memory guard build, without the block swap finish or the take queue.
PREVIOUS_REV=065243fd7340f67223f7a5b909577d7277d4618b
MINE_URL=${H3_MINE_URL:-https://github.com/TheEnlightened1/comfyui-h3-editor.git}

# The original H3 Editor 0.18.1.
ORIGINAL_REV=171ded843bb2a0fa56d89707c7a6d3a109cd69c2
ORIGINAL_URL=${H3_ORIGINAL_URL:-https://github.com/igorls/comfyui-h3-editor.git}

# ComfyUI-VideoHelperSuite 1.7.10 (video upload and load nodes, combine, and more), installed by "lean".
VHS_REV=775ae691ecbab6a6d09a2c186f95d130cf8a10d3
VHS_URL=${H3_VHS_URL:-https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git}

# ComfyUI-Frame-Interpolation (MIT), for the editor's 48 fps export copy with RIFE 4.26. Installed by "lean" and by
# "rife". Only its RIFE node is used, which needs nothing beyond ComfyUI's own packages, so its requirements
# (OpenCV, CuPy) are not installed.
RIFE_REV=1dc610da0a3785753c8746eea1ffda77db1b2665
RIFE_URL=${H3_RIFE_URL:-https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git}
RIFE_CKPT_URL=https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/rife426.pth

# --------------------------------------------------------------------------
# Models. One line each: folder under models/, size in bytes, address.
# --------------------------------------------------------------------------
download_models() {
    local HF=https://huggingface.co
    local H3="$HF/Comfy-Org/MiniMax-H3/resolve/main"
    local PIKA="$HF/Pika-Labs/Pika-H3-Flex-Turbo-LoRA/resolve/main"

    # MiniMax H3 Ref2VA, and HyperFlow H3 Flash Ref2VA (the editor looks for it in a hyperflow folder)
    model diffusion_models 21200000000 "$H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    model diffusion_models/hyperflow 16433000936 "$HF/VideoRebirthAI/hyperflow-h3-flash/resolve/main/ref2va_int8_convrot_comfyui/minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors"

    # Text encoder and VAEs
    model text_encoders 15800000000 "$H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    model vae 5300000000 "$H3/vae/minimax_h3_video_vae_fp16.safetensors"
    model vae 650000000 "$H3/vae/minimax_h3_audio_vae_fp32.safetensors"

    # Pika Turbo, 4-step and HD 8-step
    model loras 3950000000 "$PIKA/pika_h3_flex_turbo_4step_ref2va.safetensors"
    model loras 3950000000 "$PIKA/pika_h3_flex_turbo_8step_hd_ref2va.safetensors"

    # Latent upscaler and live preview
    model latent_upscale_models 750000000 "$HF/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
    model vae_approx 40000000 "$HF/OzzyGT/taeh3/resolve/main/taeh3.safetensors"

    # Pika Flex 6-step: last, and skipped if the disk is nearly full
    optional_model loras 2100000000 "$H3/loras/pika_h3_flex_ref2va_v1_bf16.safetensors"
}

# The lean set: PRISM for single shots and HyperFlow H3 Flash for extensions.
# Left out: the base MiniMax H3 file and the Pika LoRAs (about 31 GB), which neither model above uses.
download_models_lean() {
    local HF=https://huggingface.co
    local H3="$HF/Comfy-Org/MiniMax-H3/resolve/main"

    # HyperFlow H3 Flash Ref2VA, for extensions (the editor looks for it in a hyperflow folder)
    model diffusion_models/hyperflow 16433000936 "$HF/VideoRebirthAI/hyperflow-h3-flash/resolve/main/ref2va_int8_convrot_comfyui/minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors"
    # PRISM (Singularity x 10Eros Max), for single shots with complex movement
    model diffusion_models 20284678584 "$HF/OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM/resolve/main/PRISM_DMAD_PDMD_int8.safetensors"

    # Text encoder and VAEs, which both models read
    model text_encoders 15687142551 "$H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    model vae 5207808496 "$H3/vae/minimax_h3_video_vae_fp16.safetensors"
    model vae 605254808 "$H3/vae/minimax_h3_audio_vae_fp32.safetensors"

    # Latent upscaler (Full finals) and live preview
    model latent_upscale_models 690592992 "$HF/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
    model vae_approx 22709752 "$HF/OzzyGT/taeh3/resolve/main/taeh3.safetensors"
}

WORKFLOW_URL=https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/video_pika_h3_flex_ref2va.json

# --------------------------------------------------------------------------
# Everything below does the work.
# --------------------------------------------------------------------------
WORKSPACE=${H3_WORKSPACE:-/workspace}
PY=${H3_PYTHON:-/venv/main/bin/python}
COMFY="$WORKSPACE/ComfyUI"
MODELS="$COMFY/models"
EDITOR_DIR="$COMFY/custom_nodes/comfyui-h3-editor"
SELF="$WORKSPACE/h3.sh"
DONE="$WORKSPACE/.h3-setup-done"
VERSIONS="$WORKSPACE/h3-install-versions.txt"
CONSTRAINTS=/tmp/h3-editor-constraints.txt
RESERVE=6000000000 # bytes always left free on the disk
CHOICE=mine
SET=full
COMFY_STOPPED=0

say() {
    echo
    echo "===== $* ====="
}

advice() {
    [ "$COMFY_STOPPED" = 1 ] || return 0
    echo "ComfyUI is stopped. To start it as things are: supervisorctl start comfyui"
    if [ "$CHOICE" = mine ]; then
        echo "If the last update is the problem, go back: bash $SELF previous"
        echo "If your version is the problem, use the original: bash $SELF original"
    fi
}

die() {
    echo
    echo "STOPPED: $*"
    advice
    exit 1
}

on_error() {
    echo
    echo "STOPPED at line $1. Nothing downloaded is lost: running the same command again carries on."
    advice
}
trap 'on_error $LINENO' ERR

label() {
    case "$CHOICE" in
        mine) echo "your version" ;;
        previous) echo "your previous version" ;;
        *) echo "the original H3 Editor" ;;
    esac
}

wanted_rev() {
    case "$CHOICE" in
        mine) echo "$MINE_REV" ;;
        previous) echo "$PREVIOUS_REV" ;;
        *) echo "$ORIGINAL_REV" ;;
    esac
}

wanted_url() {
    if [ "$CHOICE" = original ]; then echo "$ORIGINAL_URL"; else echo "$MINE_URL"; fi
}

preflight() {
    [ -d "$COMFY" ] || die "ComfyUI was not found at $COMFY. Use a Vast.ai ComfyUI template."
    [ -x "$PY" ] || die "Python was not found at $PY."
    command -v supervisorctl >/dev/null || die "supervisorctl was not found."
}

check_comfy_unchanged() {
    if [ -n "$(git -C "$COMFY" status --porcelain --untracked-files=no)" ]; then
        die "ComfyUI has local changes. Stopping so they are not overwritten."
    fi
}

check_editor_unchanged() {
    [ -d "$EDITOR_DIR/.git" ] || return 0
    if [ -n "$(git -C "$EDITOR_DIR" status --porcelain --untracked-files=no)" ]; then
        git -C "$EDITOR_DIR" status --short --untracked-files=no
        die "H3 Editor has local changes. Stopping so they are not overwritten."
    fi
    case "$(git -C "$EDITOR_DIR" remote get-url origin)" in
        *igorls/comfyui-h3-editor* | *TheEnlightened1/comfyui-h3-editor*) ;;
        *) die "The installed H3 Editor comes from somewhere unexpected. Stopping to protect it." ;;
    esac
}

# Makes sure the editor folder holds the wanted version. Does not change what is checked out.
get_editor() {
    local rev
    rev=$(wanted_rev)
    if [ ! -d "$EDITOR_DIR/.git" ]; then
        mkdir -p "$(dirname "$EDITOR_DIR")"
        git clone "$ORIGINAL_URL" "$EDITOR_DIR"
    fi
    if ! git -C "$EDITOR_DIR" cat-file -e "$rev^{commit}" 2>/dev/null; then
        git -C "$EDITOR_DIR" fetch "$(wanted_url)" "$rev"
    fi
}

# The instance's PyTorch and NumPy builds must not be replaced.
keep_gpu_packages() {
    "$PY" -m pip freeze | grep -Ei '^(torch|torchvision|torchaudio|numpy)==' >"$CONSTRAINTS" || true
    echo "Preserved package versions:"
    cat "$CONSTRAINTS"
}

pip_install() {
    cd "$1"
    "$PY" -m pip install --no-cache-dir -c "$CONSTRAINTS" -r requirements.txt
}

stop_comfy() {
    say "STOPPING COMFYUI"
    COMFY_STOPPED=1
    supervisorctl stop comfyui || echo "(it may not have been running)"
}

start_comfy() {
    say "STARTING COMFYUI"
    supervisorctl start comfyui
    COMFY_STOPPED=0
    sleep 8
    supervisorctl status comfyui || echo "ComfyUI is not reporting RUNNING yet. Check again in a minute."
}

free_bytes() {
    df -B1 --output=avail "$MODELS" | tail -1 | tr -d ' '
}

valid_model() {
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

model() {
    local url=$3 expected=$2
    local out="$MODELS/$1/${3##*/}"
    local part="$out.part" existing=0 needed

    mkdir -p "$MODELS/$1"

    if [ -f "$out" ]; then
        valid_model "$out" || die "$out is damaged. Delete it, then run this again."
        echo "Already present: ${out##*/}"
        return 0
    fi

    if [ -f "$part" ]; then
        if valid_model "$part"; then
            mv "$part" "$out"
            echo "Recovered: ${out##*/}"
            return 0
        fi
        existing=$(stat -c%s "$part")
    fi

    needed=$((expected - existing))
    [ "$needed" -ge 0 ] || needed=0

    if [ "$(free_bytes)" -lt $((needed + RESERVE)) ]; then
        df -h "$MODELS"
        die "Not enough disk space for ${out##*/}. Use an instance with a bigger disk."
    fi

    say "DOWNLOADING ${out##*/}"
    wget -c --tries=5 --timeout=60 --progress=bar:force:noscroll "$url" -O "$part"
    valid_model "$part"
    mv "$part" "$out"
    echo "Verified: ${out##*/}"
}

optional_model() {
    if [ -f "$MODELS/$1/${3##*/}" ] || [ "$(free_bytes)" -ge $(($2 + RESERVE)) ]; then
        model "$@"
    else
        echo "Skipping ${3##*/}: the disk is nearly full."
    fi
}

download_workflow() {
    local out="$COMFY/user/default/workflows/Pika_H3_Flex_Ref2VA_6step.json"
    say "PIKA FLEX WORKFLOW"
    mkdir -p "$(dirname "$out")"
    if wget --tries=3 --timeout=30 "$WORKFLOW_URL" -O "$out.part" && "$PY" -m json.tool "$out.part" >/dev/null; then
        mv "$out.part" "$out"
        echo "Official Pika workflow installed."
    else
        echo "The optional Pika workflow could not be downloaded. Nothing else is affected."
    fi
}

# The Video Helper Suite custom nodes, at the version named above. A problem here never stops the rest of the setup.
install_vhs() {
    local dir="$COMFY/custom_nodes/ComfyUI-VideoHelperSuite"
    say "VIDEO HELPER SUITE (VHS) $(echo "$VHS_REV" | cut -c1-7)"
    if [ ! -d "$dir/.git" ]; then
        mkdir -p "$COMFY/custom_nodes"
        git clone "$VHS_URL" "$dir" || { echo "VHS could not be downloaded. Nothing else is affected."; return 0; }
    fi
    if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
        echo "VHS has local changes, so it was left as it is."
        return 0
    fi
    if ! git -C "$dir" cat-file -e "$VHS_REV^{commit}" 2>/dev/null; then
        git -C "$dir" fetch "$VHS_URL" "$VHS_REV" || { echo "VHS $VHS_REV could not be fetched. Nothing else is affected."; return 0; }
    fi
    git -C "$dir" checkout --detach "$VHS_REV" || { echo "VHS could not be set to $VHS_REV. Nothing else is affected."; return 0; }
    pip_install "$dir" || echo "VHS's Python packages could not be installed. Nothing else is affected; VHS may not load until they are."
}

# The frame interpolation node and RIFE 4.26's weights. A problem here never stops the rest of the setup.
# As released, rife426.pth is a training checkpoint: the node's strict load refuses its teacher and time network,
# which inference does not use, so they are taken out (as Practical-RIFE's own non-strict load ignores them).
install_rife() {
    local dir="$COMFY/custom_nodes/ComfyUI-Frame-Interpolation"
    local ckpt="$dir/ckpts/rife/rife426.pth"
    say "FRAME INTERPOLATION (RIFE 4.26) $(echo "$RIFE_REV" | cut -c1-7)"
    if [ ! -d "$dir/.git" ]; then
        mkdir -p "$COMFY/custom_nodes"
        git clone "$RIFE_URL" "$dir" || { echo "Frame interpolation could not be downloaded. Nothing else is affected."; return 0; }
    fi
    if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
        echo "Frame interpolation has local changes, so it was left as it is."
    else
        if ! git -C "$dir" cat-file -e "$RIFE_REV^{commit}" 2>/dev/null; then
            git -C "$dir" fetch "$RIFE_URL" "$RIFE_REV" || { echo "Frame interpolation $RIFE_REV could not be fetched. Nothing else is affected."; return 0; }
        fi
        git -C "$dir" checkout --detach "$RIFE_REV" || { echo "Frame interpolation could not be set to $RIFE_REV. Nothing else is affected."; return 0; }
    fi
    if [ ! -f "$ckpt" ]; then
        mkdir -p "$(dirname "$ckpt")"
        if wget --tries=3 --timeout=30 "$RIFE_CKPT_URL" -O "$ckpt.part"; then
            mv "$ckpt.part" "$ckpt"
        else
            rm -f "$ckpt.part"
            echo "RIFE 4.26's weights could not be downloaded. The editor fetches them on first use."
            return 0
        fi
    fi
    "$PY" - "$ckpt" <<'EOF' || echo "rife426.pth could not be prepared. The editor prepares it on first use."
import os, sys
import torch
path = sys.argv[1]
state = torch.load(path, map_location="cpu", weights_only=False)
kept = {k: v for k, v in state.items() if not str(k).startswith(("teacher.", "caltime."))}
if len(kept) != len(state):
    torch.save(kept, path + ".part")
    os.replace(path + ".part", path)
print("rife426.pth ready: %d tensors" % len(kept))
EOF
}

# "rife": the frame interpolation node on an instance that is already set up, then ComfyUI restarted to load it.
add_rife() {
    preflight
    install_rife
    stop_comfy
    start_comfy
    echo
    echo "Done. Reopen the editor and press Ctrl+F5: Export offers a 48 fps copy."
}

# What the lean set has and what is still to do, in plain words.
lean_summary() {
    item() { if [ -f "$MODELS/$1" ]; then echo "  [x] $2"; else echo "  [ ] $2   <-- MISSING"; fi; }
    say "WHAT YOU HAVE"
    item diffusion_models/hyperflow/minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors "HyperFlow H3 Flash Ref2VA (extensions)"
    item diffusion_models/PRISM_DMAD_PDMD_int8.safetensors "PRISM (single shots with complex movement)"
    item text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors "H3 text encoder"
    item loras/MMH3-Realism-V2.safetensors "Realism Slider LoRA"
    if [ ! -f "$MODELS/loras/MMH3-Realism-V2.safetensors" ]; then
        echo
        echo "STILL TO DO: the Realism Slider is from Civitai, which needs a login, so upload it yourself:"
        echo "  the base-H3 file of Realism Slider V2 -> $MODELS/loras/MMH3-Realism-V2.safetensors"
        echo "  (the exact name; the editor then renumbers it for HyperFlow, and uses it on PRISM as it is)"
        echo "  then refresh the editor, and a Realism row appears under LoRAs in the Project tab."
    fi
    if [ -d "$COMFY/custom_nodes/ComfyUI-VideoHelperSuite/.git" ]; then
        echo "  [x] Video Helper Suite nodes"
    else
        echo "  [ ] Video Helper Suite nodes   <-- NOT INSTALLED"
    fi
    if [ -f "$COMFY/custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife/rife426.pth" ]; then
        echo "  [x] Frame interpolation, RIFE 4.26 (48 fps export copy)"
    else
        echo "  [ ] Frame interpolation, RIFE 4.26   <-- NOT INSTALLED (bash $SELF rife)"
    fi
}

record_versions() {
    say "RECORDING SOFTWARE VERSIONS"
    {
        date
        echo
        echo "ComfyUI:"
        git -C "$COMFY" rev-parse HEAD
        git -C "$COMFY" describe --tags --always
        echo
        echo "H3 Editor ($(label)):"
        git -C "$EDITOR_DIR" rev-parse HEAD
        git -C "$EDITOR_DIR" describe --tags --always
        echo
        "$PY" --version
        "$PY" -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA:", torch.version.cuda)'
        echo
        nvidia-smi
    } | tee "$VERSIONS"
}

original_note() {
    echo
    echo "NOTE: the original editor opens projects made with your version, but WITHOUT SAYING SO"
    echo "it ignores reference videos and renders Pika H3 Flex shots on a different model."
}

setup() {
    local started seconds
    started=$(date +%s)

    echo "=============================================="
    echo " H3 EDITOR SETUP: $(label)"
    echo "=============================================="
    preflight

    say "INITIAL ENVIRONMENT"
    df -h "$WORKSPACE"
    "$PY" --version
    nvidia-smi

    check_comfy_unchanged
    check_editor_unchanged
    stop_comfy

    say "COMFYUI $COMFY_TAG"
    git -C "$COMFY" fetch origin --tags
    git -C "$COMFY" rev-parse "$COMFY_TAG" >/dev/null
    git -C "$COMFY" checkout --detach "$COMFY_TAG"
    keep_gpu_packages
    pip_install "$COMFY"

    say "H3 EDITOR: $(label)"
    get_editor
    git -C "$EDITOR_DIR" checkout --detach "$(wanted_rev)"
    pip_install "$EDITOR_DIR"

    say "MODELS"
    mkdir -p "$MODELS"
    if [ "$SET" = lean ]; then
        mkdir -p "$MODELS/loras" # where the Realism Slider is uploaded
        download_models_lean
        install_vhs
        install_rife
    else
        download_models
        download_workflow
    fi

    record_versions
    start_comfy
    touch "$DONE"

    say "INSTALLED MODELS"
    ls -lh "$MODELS/diffusion_models" "$MODELS/loras" || true
    du -sh "$MODELS" || true
    df -h "$WORKSPACE" || true
    if [ "$SET" = lean ]; then lean_summary; fi

    seconds=$(($(date +%s) - started))
    echo
    echo "=============================================="
    echo " FINISHED in $((seconds / 60))m $((seconds % 60))s"
    echo " H3 Editor: $(label)"
    echo " Versions:  $VERSIONS"
    echo " Switch editor: bash $SELF original   (or: previous, mine)"
    echo "=============================================="
    if [ "$CHOICE" = original ]; then original_note; fi
}

switch_editor() {
    local before
    preflight
    check_editor_unchanged

    say "SWITCHING TO $(label)"
    get_editor # before stopping ComfyUI, so a network problem changes nothing
    before=$(git -C "$EDITOR_DIR" rev-parse HEAD)
    stop_comfy
    git -C "$EDITOR_DIR" checkout --detach "$(wanted_rev)"
    if ! git -C "$EDITOR_DIR" diff --quiet "$before" HEAD -- requirements.txt; then
        keep_gpu_packages
        pip_install "$EDITOR_DIR"
    fi
    echo "$(date): switched to $(label), $(git -C "$EDITOR_DIR" rev-parse HEAD)" >>"$VERSIONS"
    start_comfy

    echo
    echo "Done: H3 Editor is now $(label). Reopen it and press Ctrl+F5."
    if [ "$CHOICE" = original ]; then original_note; fi
}

show_status() {
    local head
    [ -d "$EDITOR_DIR/.git" ] || die "H3 Editor is not installed. Run: bash $SELF"
    head=$(git -C "$EDITOR_DIR" rev-parse HEAD)
    case "$head" in
        "$MINE_REV") echo "H3 Editor: your version ($head)" ;;
        "$PREVIOUS_REV") echo "H3 Editor: your previous version ($head). 'bash $SELF mine' installs the current one." ;;
        "$ORIGINAL_REV") echo "H3 Editor: the original ($head)" ;;
        *) echo "H3 Editor: a different version ($head). 'bash $SELF mine' installs the current one." ;;
    esac
    supervisorctl status comfyui || true
}

# Keeps a copy in the workspace for the switching commands, however the script was started.
keep_copy() {
    local from=${BASH_SOURCE[0]:-}
    if [ -d "$WORKSPACE" ] && [ -f "$from" ] && ! [ "$from" -ef "$SELF" ]; then
        cp "$from" "$SELF"
    fi
}

main() {
    case "${1:-}" in
        "")
            keep_copy
            setup
            ;;
        lean)
            SET=lean
            keep_copy
            setup
            ;;
        mine | previous | original)
            CHOICE=$1
            keep_copy
            if [ -f "$DONE" ]; then switch_editor; else setup; fi
            ;;
        status) show_status ;;
        rife)
            keep_copy
            add_rife
            ;;
        *)
            echo "Use: bash h3.sh [lean | original | previous | mine | status | rife]"
            exit 2
            ;;
    esac
}

main "$@"
