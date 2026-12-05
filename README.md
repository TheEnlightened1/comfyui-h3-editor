# H3 Editor setup for Vast.ai

Paste this into the Jupyter terminal of a ComfyUI instance:

```bash
curl -fsSL https://raw.githubusercontent.com/TheEnlightened1/comfyui-h3-editor/vast-setup/h3.sh -o /workspace/h3.sh && bash /workspace/h3.sh
```

It installs ComfyUI v0.44.0, this fork's version of H3 Editor and the models. Running it again is safe: files already downloaded are kept.

## Switching editors

| Command | Result |
|---|---|
| `bash /workspace/h3.sh original` | The original H3 Editor 0.18.1 |
| `bash /workspace/h3.sh mine` | Back to this fork's version |
| `bash /workspace/h3.sh status` | Shows which one is installed |

On an instance already set up, switching only swaps the editor and restarts ComfyUI. Afterwards, reopen the editor and press Ctrl+F5. On a new instance, either command runs the whole setup with that editor.

**The original editor opens projects made with this fork, but without saying so it ignores reference videos and renders Pika H3 Flex shots on a different model.**

## What is installed

| Item | Detail |
|---|---|
| ComfyUI | v0.44.0. The instance's PyTorch and NumPy builds are kept |
| H3 Editor, this fork | `97dd0ea`: independent reference videos, Pika H3 Flex, render time on takes |
| H3 Editor, original | `171ded8` (0.18.1), by [igorls](https://github.com/igorls/comfyui-h3-editor), GPL-3.0 |
| Diffusion models | MiniMax H3 Ref2VA pruned INT8; Singularity V1.3 pruned INT8 |
| Text encoder and VAEs | Qwen3-VL 32B NVFP4; H3 video and audio VAEs |
| LoRAs | Pika Turbo 4-step and HD 8-step; Pika Flex 6-step |
| Other | Latent upscaler, TAEH3 preview, Pika's Flex workflow |

## Changing it

Edit `h3.sh` on this branch (`vast-setup`).

- **A new editor version:** change `MINE_REV` to the full commit hash, after pushing that commit to the fork.
- **A new model:** add a line under `download_models`.

Then run the command at the top again on the instance. `mine` only switches the editor; it does not download new models.

## If h3.sh itself fails

`original-full-script.sh` is the earlier all-in-one script. It installs the original editor and the same models:

```bash
curl -fsSL https://raw.githubusercontent.com/TheEnlightened1/comfyui-h3-editor/vast-setup/original-full-script.sh -o /workspace/original-full-script.sh && bash /workspace/original-full-script.sh
```
