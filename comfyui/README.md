# Ready-made ComfyUI workflow

[`ltx-2.5-face-restore.json`](ltx-2.5-face-restore.json) restores a face clip with this repo's LoRA. Drag it into
ComfyUI, load a 512x512 face clip in **Load Video** and run.

You need [ComfyUI](https://github.com/comfyanonymous/ComfyUI),
[ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo), the models listed in the workflow's
**Model Links** note (accept the LTX-2.5 terms and this LoRA's terms on Hugging Face first), and
`ltx-2.5-22b-ic-lora-face-restore-0.1.safetensors` in `ComfyUI/models/loras/`. Tested with ComfyUI `908b255` and
ComfyUI-LTXVideo `ced6bad` on an RTX 4090 24 GB and an A100 80 GB; see
[`results/comfyui-check`](../results/comfyui-check).

## What changed from Lightricks' workflow

This file is a modified copy of Lightricks'
[`LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json`](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/ced6bad92b82f90028e1e1fd5a37527302550fc5/example_workflows/2.5/LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json)
(ComfyUI-LTXVideo `ced6bad`), built by [`scripts/make_comfyui_workflow.py`](../scripts/make_comfyui_workflow.py).
Only these settings differ:

| Where | Lightricks | Here |
| --- | --- | --- |
| Load Models: IC-LoRA | Deblur | `ltx-2.5-22b-ic-lora-face-restore-0.1.safetensors`, strength 1 |
| Input Parameters: use image input | on | off |
| Source Video: Resize Image/Mask, shorter side | 544 | 512 (the training size) |
| Prompt (positive) | empty | the training caption |
| Sampler: noise seed | 42 | 0 (the evaluation seed) |
| Start image node | Load Image (`example.png`) | a blank Empty Image: Load Image runs even when use image input is off, and fails without a real file |
| Notes | | Deblur references point to this LoRA; a note lists these changes and the license terms |

## License

This workflow is a Derivative of LTX-2 and is distributed under the LTX-2 Community License, a complete copy of
which is in [`LICENSE-LTX-2`](LICENSE-LTX-2) (the license of ComfyUI-LTXVideo). The LoRA it loads is a Derivative
of LTX-2.5, distributed under the LTX-2.x Community License with the weights on Hugging Face.

Both are subject to the use restrictions in paragraph 4 and Attachment A of those licenses, in their entirety,
including all use restrictions and acceptable use policies. Entities with annual revenue of $10M or more need a
paid license from Lightricks (licensing@ltx.io) for any use other than a Non-Commercial Purpose as those licenses
define it. Copyright notices: Lightricks Ltd. for the original workflow; changes by the ltx-face-restore authors.
