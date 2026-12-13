# H3 Editor setup for Vast.ai

Paste this into the Jupyter terminal of a ComfyUI instance:

```bash
curl -fsSL https://raw.githubusercontent.com/TheEnlightened1/comfyui-h3-editor/vast-setup/h3.sh -o /workspace/h3.sh && bash /workspace/h3.sh
```

It installs ComfyUI v0.44.0, this fork's version of H3 Editor and the models. Running it again is safe: files already downloaded are kept.

**The lean install** (about 59 GB): only the models for PRISM and HyperFlow H3 Flash, plus the Video Helper Suite (VHS) nodes. It leaves out the base MiniMax H3 file and the Pika LoRAs.

```bash
curl -fsSL https://raw.githubusercontent.com/TheEnlightened1/comfyui-h3-editor/vast-setup/h3.sh -o /workspace/h3.sh && bash /workspace/h3.sh lean
```

It ends with a list of what is installed, and what is still to do: the Realism Slider LoRA is from Civitai, which needs a login, so you upload it yourself as `models/loras/MMH3-Realism-V2.safetensors`. Run `lean` on an instance the full install set up, and it adds only what is missing.

**To update the editor on an instance already set up** (a minute or so, no reinstall):

```bash
curl -fsSL https://raw.githubusercontent.com/TheEnlightened1/comfyui-h3-editor/vast-setup/h3.sh -o /workspace/h3.sh && bash /workspace/h3.sh mine
```

## Switching editors

| Command | Result |
|---|---|
| `bash /workspace/h3.sh previous` | This fork as it was before the last update (without the PRISM + HyperFlow finish) |
| `bash /workspace/h3.sh original` | The original H3 Editor 0.18.1 |
| `bash /workspace/h3.sh mine` | Back to this fork's current version |
| `bash /workspace/h3.sh status` | Shows which one is installed |
| `bash /workspace/h3.sh rife` | Adds frame interpolation (RIFE 4.26) for the editor's 48 fps export copy, on an instance already set up, then restarts ComfyUI. `lean` does this itself |

On an instance already set up, switching only swaps the editor and restarts ComfyUI. Afterwards, reopen the editor and press Ctrl+F5. On a new instance, either command runs the whole setup with that editor.

**The original editor opens projects made with this fork, but without saying so it ignores reference videos and renders Pika H3 Flex shots on a different model.**

## What is installed

| Item | Detail |
|---|---|
| ComfyUI | v0.44.0. The instance's PyTorch and NumPy builds are kept |
| H3 Editor, this fork | `82b11e8`: independent reference videos, Pika H3 Flex, render time on takes, camera moves and camera check, reference size, the @Name warning, the PRISM + HyperFlow finish, the HyperFlow memory guard, the block swap with a HyperFlow finish and its overlay depth slider, several takes of one clip in the queue with seed modes, a 48 fps copy at export (RIFE 4.26), the run-time LoRA update in row chunks and its SwiGLU input made in place (fix CUDA out-of-memory errors on long renders with many references) |
| H3 Editor, this fork, previous | `970da4b`: the same without the in-place SwiGLU |
| H3 Editor, original | `171ded8` (0.18.1), by [igorls](https://github.com/igorls/comfyui-h3-editor), GPL-3.0 |
| Diffusion models | MiniMax H3 Ref2VA pruned INT8; HyperFlow H3 Flash Ref2VA INT8 ConvRot (in `diffusion_models/hyperflow`) |
| Text encoder and VAEs | Qwen3-VL 32B NVFP4; H3 video and audio VAEs |
| LoRAs | Pika Turbo 4-step and HD 8-step; Pika Flex 6-step |
| Other | Latent upscaler, TAEH3 preview, Pika's Flex workflow |

**Lean install** (`h3.sh lean`) instead installs:

| Item | Detail |
|---|---|
| Diffusion models | HyperFlow H3 Flash Ref2VA INT8 ConvRot (in `diffusion_models/hyperflow`, 16.4 GB); PRISM_DMAD_PDMD_int8 (20.3 GB) |
| Text encoders | Qwen3-VL 32B NVFP4 (15.7 GB) |
| VAEs and others | H3 video and audio VAEs; latent upscaler; TAEH3 preview |
| Custom nodes | ComfyUI-VideoHelperSuite 1.7.10 (`775ae69`), with its Python packages. A problem with VHS never stops the rest |
| Frame interpolation | ComfyUI-Frame-Interpolation (`1dc610d`, MIT), without its Python packages (its RIFE node needs only ComfyUI's), and `rife426.pth` (24.6 MB) with its training-only weights taken out, so the node can load it. A problem here never stops the rest |
| Not installed | The Realism Slider (upload it yourself), the base MiniMax H3 file, the Pika LoRAs and workflow |

## Changing it

Edit `h3.sh` on this branch (`vast-setup`).

- **A new editor version:** move the old `MINE_REV` to `PREVIOUS_REV`, and change `MINE_REV` to the full commit hash, after pushing that commit to the fork.
- **A new model:** add a line under `download_models` (full install) or `download_models_lean` (lean).
- **A new VHS version:** change `VHS_REV` to the full commit hash.

Then run the command at the top again on the instance. `mine` only switches the editor; it does not download new models.

## If h3.sh itself fails

`original-full-script.sh` is the earlier all-in-one script. It installs the original editor and the same models:

```bash
curl -fsSL https://raw.githubusercontent.com/TheEnlightened1/comfyui-h3-editor/vast-setup/original-full-script.sh -o /workspace/original-full-script.sh && bash /workspace/original-full-script.sh
```
