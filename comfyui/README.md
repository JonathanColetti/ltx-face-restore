# ComfyUI workflow, ready to use

[`ltx-2.5-face-restore.json`](ltx-2.5-face-restore.json) restores a face clip with the LoRA from this repo. Drag it into
ComfyUI, load a 512x512 face clip in **Load Video** and run.

You need [ComfyUI](https://github.com/comfyanonymous/ComfyUI),
[ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo), the models listed in the
**Model Links** note of the workflow (accept the terms for LTX-2.5 and for this LoRA on Hugging Face first), and
`ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors` in `ComfyUI/models/loras/`. Tested with ComfyUI `908b255` and
ComfyUI-LTXVideo `ced6bad` on an RTX 4090 24 GB and an A100 80 GB. See
[`results/comfyui-check`](../results/comfyui-check).

## Smaller versions

Two more files load smaller versions of LTX-2.5 and are otherwise the same. All three were tested on an RTX 4060 Ti
16 GB, with the same scores ([`results/lowmem-check`](../results/lowmem-check)):

| File | Transformer and text encoder | Peak RAM | Extra |
| --- | --- | --- | --- |
| [`ltx-2.5-face-restore.json`](ltx-2.5-face-restore.json) | bf16 | 72 GB | |
| [`ltx-2.5-face-restore-int8.json`](ltx-2.5-face-restore-int8.json) | official Lightricks int8 | 42 GB | |
| [`ltx-2.5-face-restore-gguf.json`](ltx-2.5-face-restore-gguf.json) | unsloth GGUF Q4_K_M and int8 text encoder | 25 GB | needs [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), and `--reserve-vram 2` on a 16 GB card |

In the GGUF file the transformer loads with **Unet Loader (GGUF)**, and the optional Lightricks API text encoders
are muted because they reject a `.gguf` model name. For Q5_K_M, run
`scripts/make_comfyui_workflow.py --variant gguf --gguf-quant Q5_K_M`.

## What changed from the Lightricks workflow

This file is a modified copy of the Lightricks workflow
[`LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json`](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/ced6bad92b82f90028e1e1fd5a37527302550fc5/example_workflows/2.5/LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json)
(ComfyUI-LTXVideo `ced6bad`), built by [`scripts/make_comfyui_workflow.py`](../scripts/make_comfyui_workflow.py).
Only these settings differ:

| Where | Lightricks | Here |
| --- | --- | --- |
| Load Models: IC-LoRA | Deblur | `ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors`, strength 1 |
| Input Parameters: use image input | on | off |
| Source Video: Resize Image/Mask, shorter side | 544 | 512 (the training size) |
| Prompt (positive) | empty | the training caption |
| Sampler: noise seed | 42 | 0 (the evaluation seed) |
| Start image node | Load Image (`example.png`) | a blank Empty Image: Load Image runs even when use image input is off, and fails without a real file |
| Notes | | Deblur references point to this LoRA, and a new note lists these changes and the license terms |
| Load Models: transformer and text encoder, Model Links | bf16 | int8 or GGUF files, in the int8 and GGUF versions only |

## License

This workflow is a Derivative of LTX-2 and is distributed under the LTX-2 Community License, a complete copy of
which is in [`LICENSE-LTX-2`](LICENSE-LTX-2) (the license of ComfyUI-LTXVideo). The LoRA it loads is a Derivative
of LTX-2.5, distributed under the LTX-2.x Community License with the weights on Hugging Face.

Both are subject to the use restrictions in paragraph 4 and Attachment A of those licenses, in their entirety,
including all use restrictions and acceptable use policies. Entities with annual revenue of $10M or more need a
paid license from Lightricks (licensing@ltx.io), unless they use it for noncommercial purposes as those licenses
define them. Copyright notices: Lightricks Ltd. for the original workflow, and the ltx-face-restore authors for the
changes.
