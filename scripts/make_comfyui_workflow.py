"""Build the ready-made ComfyUI workflow in comfyui/ from Lightricks' LTX-2.5 V2V IC-LoRA workflow.

The output is Lightricks' ``LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json`` with only the settings that the README's
ComfyUI section lists changed, plus a note that says so. It is a Derivative of LTX-2 and ships under the LTX-2
Community License (comfyui/LICENSE-LTX-2, the license of ComfyUI-LTXVideo). Every change is asserted, so a changed
upstream file fails loudly.

``--variant`` also swaps in smaller copies of the two big models, for GPUs and machines with less memory: ``int8``
uses Lightricks' own int8 files (ComfyUI core nodes only), ``gguf`` a GGUF transformer through ComfyUI-GGUF with the
int8 text encoder. The LoRA and every other setting stay the same.

    git clone https://github.com/Lightricks/ComfyUI-LTXVideo && git -C ComfyUI-LTXVideo checkout ced6bad
    for variant in bf16 int8 gguf; do
      uv run python scripts/make_comfyui_workflow.py --variant $variant \\
          ComfyUI-LTXVideo/example_workflows/2.5/LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json
    done
"""

from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ltx_face_restore.pairs import DEFAULT_CAPTION

UPSTREAM_COMMIT = "ced6bad92b82f90028e1e1fd5a37527302550fc5"
UPSTREAM_FILE = "example_workflows/2.5/LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json"
LORA = "ltx-2.5-22b-ic-lora-face-restore-0.2.safetensors"
LORA_URL = f"https://huggingface.co/JonathanColetti/ltx-face-restore-ic-lora/resolve/main/{LORA}"
DEBLUR = "ltx-2.3-22b-ic-lora-deblur-0.9.safetensors"
REPO = "https://github.com/JonathanColetti/ltx-face-restore"
COMFYUI_DIR = Path(__file__).resolve().parent.parent / "comfyui"
OUTPUT = COMFYUI_DIR / "ltx-2.5-face-restore.json"
LTX_FILES = "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/"
TRANSFORMER = "ltx-2.5-22b-distilled-transformer-bf16.safetensors"
TEXT_ENCODER = "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
GGUF_NODES = "https://github.com/city96/ComfyUI-GGUF"


@dataclass(frozen=True)
class Variant:
    """Which files the two big models come from. ``gguf`` loads the transformer with ComfyUI-GGUF."""

    name: str
    transformer: str
    transformer_url: str
    text_encoder: str
    text_encoder_url: str
    gguf: bool = False

    @property
    def output(self) -> Path:
        return OUTPUT if self.name == "bf16" else COMFYUI_DIR / f"ltx-2.5-face-restore-{self.name}.json"


INT8_TEXT_ENCODER = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
INT8_TEXT_ENCODER_URL = f"{LTX_FILES}text_encoders/{INT8_TEXT_ENCODER}"


def gguf_variant(quant: str) -> Variant:
    name = f"ltx-2.5-22b-distilled-{quant}.gguf"
    url = f"https://huggingface.co/unsloth/LTX-2.5-GGUF/resolve/main/distilled/{name}"
    return Variant("gguf", name, url, INT8_TEXT_ENCODER, INT8_TEXT_ENCODER_URL, gguf=True)


VARIANTS = {
    "bf16": Variant(
        "bf16", TRANSFORMER, f"{LTX_FILES}diffusion_models/{TRANSFORMER}", TEXT_ENCODER,
        f"{LTX_FILES}text_encoders/{TEXT_ENCODER}",
    ),
    "int8": Variant(
        "int8", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        f"{LTX_FILES}diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        INT8_TEXT_ENCODER, INT8_TEXT_ENCODER_URL,
    ),
    "gguf": gguf_variant("Q4_K_M"),
}  # fmt: skip

BASE_NOTICE = f"""## Face restore: modified workflow

**Changed by ltx-face-restore** from Lightricks' `LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json`
(ComfyUI-LTXVideo `{UPSTREAM_COMMIT[:7]}`). Only these settings differ:

- **Load Models**: IC-LoRA is `{LORA}` (was Deblur), strength 1
- **Input Parameters**: use image input **off** (was on)
- **Source Video**: frames resized to **512** px (was 544), the training size
- **Prompt (positive)**: the training caption
- **Sampler**: noise seed 0 (was 42), the evaluation seed
- **Load Image** replaced by a blank **Empty Image** (Load Image needs a real file even when unused); to open on a
  still, swap it back to Load Image and turn use image input on
{{extra}}- these notes

Load a **512x512 face clip** (49 frames) in **Load Video** and run. Keep the prompt as it is.

**License.** This workflow is a Derivative of LTX-2 (ComfyUI-LTXVideo) under the LTX-2 Community License; the
LoRA is a Derivative of LTX-2.5 under the LTX-2.x Community License. Both are subject to their use restrictions
(Attachment A) in full. Entities with annual revenue of $10M or more need a paid license from Lightricks
(licensing@ltx.io) for any use other than a Non-Commercial Purpose as those licenses define it.

Usage, results and issues: {REPO}
"""


def notice(variant: Variant) -> str:
    extra = ""
    if variant.name != "bf16":
        extra = (
            f"- **Load Models**: smaller {variant.name} copies of the two big models, for less memory: "
            f"`{variant.transformer}` and `{variant.text_encoder}`\n"
        )
    if variant.gguf:
        extra += f"- the transformer loads with **Unet Loader (GGUF)** from [ComfyUI-GGUF]({GGUF_NODES})\n"
        extra += "- **Input Parameters**: the Gemma API text encoders are muted (they reject .gguf files); local only\n"
        extra += (
            "- on a 16 GB card, start ComfyUI with `--reserve-vram 2`: without it the final video decode ran out of "
            "memory in testing\n"
        )
    return BASE_NOTICE.replace("{extra}", extra)


def subgraph(graph: dict[str, Any], name: str) -> dict[str, Any]:
    matches: list[dict[str, Any]] = [sg for sg in graph["definitions"]["subgraphs"] if sg["name"] == name]
    if len(matches) != 1:
        raise SystemExit(f"expected one subgraph named {name!r}")
    return matches[0]


def node(nodes: list[dict[str, Any]], node_id: int, node_type: str) -> dict[str, Any]:
    matches = [n for n in nodes if n["id"] == node_id]
    if len(matches) != 1 or matches[0]["type"] != node_type:
        raise SystemExit(f"node {node_id} is not a single {node_type}; the upstream workflow changed")
    return matches[0]


def set_widget(target: dict[str, Any], index: int, expected: object, value: object) -> None:
    """Change one widget value, and its copy in ``widgets_values_named`` (same order) when the node has one."""
    if target["widgets_values"][index] != expected:
        found = target["widgets_values"][index]
        raise SystemExit(f"node {target['id']} widget {index} is {found!r}, expected {expected!r}")
    target["widgets_values"][index] = value
    named = target.get("widgets_values_named")
    if named is not None:
        key = list(named)[index]
        if named[key] != expected:
            raise SystemExit(f"node {target['id']} named widget {key} is {named[key]!r}, expected {expected!r}")
        named[key] = value


def swap_model_download(target: dict[str, Any]) -> None:
    """Point the node's model download entry (what ComfyUI offers to fetch) at the face-restore LoRA."""
    entries = [m for m in target["properties"].get("models", []) if m["name"] == DEBLUR]
    if len(entries) != 1:
        raise SystemExit(f"node {target['id']} no longer lists the Deblur LoRA download")
    entries[0].update(name=LORA, url=LORA_URL, directory="loras")


def replace_text(target: dict[str, Any], old: str, new: str) -> None:
    text = target["widgets_values"][0]
    if text.count(old) < 1:
        raise SystemExit(f"note {target['id']} no longer contains {old!r}")
    target["widgets_values"][0] = text.replace(old, new)
    if "widgets_values_named" in target:
        target["widgets_values_named"]["text"] = target["widgets_values"][0]


def swap_download(target: dict[str, Any], old: str, name: str, url: str) -> None:
    entries = [m for m in target["properties"].get("models", []) if m["name"] == old]
    if len(entries) != 1:
        raise SystemExit(f"node {target['id']} no longer lists the {old} download")
    entries[0].update(name=name, url=url)


def use_variant(graph: dict[str, Any], variant: Variant) -> None:
    """Swap the transformer and text encoder files (and for GGUF, the transformer loader node)."""
    top = graph["nodes"]
    models = node(top, 5004, "b7c1e94a-3f52-4d08-9a61-2e7c5d4f8a13")
    inner = subgraph(graph, "Load Models")["nodes"]
    set_widget(models, 2, TRANSFORMER, variant.transformer)
    set_widget(models, 4, TEXT_ENCODER, variant.text_encoder)
    swap_download(models, TRANSFORMER, variant.transformer, variant.transformer_url)
    swap_download(models, TEXT_ENCODER, variant.text_encoder, variant.text_encoder_url)

    unet = node(inner, 5602, "UNETLoader")
    set_widget(unet, 0, TRANSFORMER, variant.transformer)
    swap_download(unet, TRANSFORMER, variant.transformer, variant.transformer_url)
    if variant.gguf:
        if [i["name"] for i in unet["inputs"]] != ["unet_name"]:
            raise SystemExit("the transformer loader is wired differently upstream; update the GGUF swap")
        unet.update(type="UnetLoaderGGUF", title="Unet Loader (GGUF) - ComfyUI-GGUF")
        unet["properties"].update({"Node name for S&R": "UnetLoaderGGUF", "cnr_id": "comfyui-gguf"})
        unet["widgets_values"] = [variant.transformer]
        unet["widgets_values_named"] = {"unet_name": variant.transformer}
        # The API text encoders (used only with a Lightricks API key) check the transformer name against the
        # .safetensors files ComfyUI knows, so a .gguf name fails validation even when they are unused. Mute them:
        # the switches that would pick them take that input as optional.
        api = subgraph(graph, "Input Parameters")["nodes"]
        for api_id in (5504, 5505):
            node(api, api_id, "GemmaAPITextEncode")["mode"] = 2
    clip = node(inner, 5605, "CLIPLoader")
    set_widget(clip, 0, TEXT_ENCODER, variant.text_encoder)
    swap_download(clip, TEXT_ENCODER, variant.text_encoder, variant.text_encoder_url)

    links = node(top, 5526, "MarkdownNote")
    for old, name, url in (
        (TRANSFORMER, variant.transformer, variant.transformer_url),
        (TEXT_ENCODER, variant.text_encoder, variant.text_encoder_url),
    ):
        old_url = next(u for n, u in ((TRANSFORMER, VARIANTS["bf16"].transformer_url),
                                      (TEXT_ENCODER, VARIANTS["bf16"].text_encoder_url)) if n == old)  # fmt: skip
        replace_text(links, old_url.replace("/resolve/", "/blob/"), url.replace("/resolve/", "/blob/"))
        replace_text(links, old, name)
    if variant.gguf:
        replace_text(
            links, "**Model Storage Location**",
            f"**Custom nodes:** this variant also needs [ComfyUI-GGUF]({GGUF_NODES}).\n\n**Model Storage Location**",
        )  # fmt: skip


def build(upstream: dict[str, Any], variant: Variant | None = None) -> dict[str, Any]:
    variant = variant or VARIANTS["bf16"]
    graph: dict[str, Any] = json.loads(json.dumps(upstream))
    top = graph["nodes"]
    graph["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{REPO}/comfyui/{variant.output.name}"))

    # Subgraph nodes keep their promoted widget values on the outer node; set the inner widget too so both agree.
    models = node(top, 5004, "b7c1e94a-3f52-4d08-9a61-2e7c5d4f8a13")
    set_widget(models, 5, DEBLUR, LORA)
    set_widget(models, 6, 1, 1)
    swap_model_download(models)
    loader = node(subgraph(graph, "Load Models")["nodes"], 5606, "LTXICLoRALoaderModelOnly")
    set_widget(loader, 0, DEBLUR, LORA)
    swap_model_download(loader)

    inputs = node(top, 5014, "c28230e9-b195-4ec2-9679-39e1e920f733")
    set_widget(inputs, 0, True, False)  # use image input
    set_widget(inputs, 2, False, False)  # enhance positive prompt stays off
    set_widget(node(subgraph(graph, "Input Parameters")["nodes"], 5506, "PrimitiveBoolean"), 0, False, False)

    sampler = node(top, 5516, "f9337bd7-ca7a-4a59-99f1-65b664bed7e7")
    set_widget(sampler, 0, 42, 0)
    set_widget(node(subgraph(graph, "Sampler - Distilled (8 steps)")["nodes"], 4832, "RandomNoise"), 0, 42, 0)

    resize = node(subgraph(graph, "Source Video")["nodes"], 5026, "ResizeImageMaskNode")
    set_widget(resize, 0, "scale shorter dimension", "scale shorter dimension")
    set_widget(resize, 1, 544, 512)

    set_widget(node(top, 5508, "PrimitiveStringMultiline"), 0, "", DEFAULT_CAPTION)

    # Load Image runs even with "use image input" off, and fails without a real file (the example.png it names is
    # not shipped with ComfyUI). A blank Empty Image needs no file and is ignored the same way.
    start = node(top, 2004, "LoadImage")
    if [o["name"] for o in start["outputs"]] != ["IMAGE", "MASK"] or start["outputs"][1]["links"]:
        raise SystemExit("Load Image is wired differently upstream; update the Empty Image swap")
    start.update(
        type="EmptyImage",
        title="Start image (unused: use image input is off)",
        outputs=[start["outputs"][0]],
        properties={"Node name for S&R": "EmptyImage", "cnr_id": "comfy-core"},
        widgets_values=[512, 512, 1, 0],
        widgets_values_named={"width": 512, "height": 512, "batch_size": 1, "color": 0},
        size=[343.59614112612917, 130],
    )

    links = node(top, 5526, "MarkdownNote")
    replace_text(
        links,
        f"[ IC-LoRA Deblur - {DEBLUR} ](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Deblur/blob/main/{DEBLUR})",
        f"[ IC-LoRA Face Restore - {LORA} ]({LORA_URL.replace('/resolve/', '/blob/')})",
    )
    replace_text(links, DEBLUR, LORA)
    issues = f"## Report Issues\n\nThe face-restore LoRA or these settings: {REPO}/issues\n\nThe workflow itself:"
    replace_text(links, "## Report Issues", issues)
    replace_text(node(top, 5529, "MarkdownNote"), "deblur IC-LoRA", "face-restore IC-LoRA")
    replace_text(node(top, 5527, "MarkdownNote"), "The deblur\n**IC-LoRA**", "The face-restore\n**IC-LoRA**")

    graph["last_node_id"] += 1
    top.append(
        {
            "id": graph["last_node_id"],
            "type": "MarkdownNote",
            "pos": [-4027.492001622839, 2050],
            "size": [600, 560],
            "flags": {},
            "order": 0,
            "mode": 0,
            "inputs": [],
            "outputs": [],
            "title": "Face restore: modified workflow",
            "properties": {},
            "widgets_values": [notice(variant)],
            "color": "#432",
            "bgcolor": "#653",
        }
    )
    if variant.name != "bf16":
        use_variant(graph, variant)
    return graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("upstream", type=Path, help=f"{UPSTREAM_FILE} at ComfyUI-LTXVideo {UPSTREAM_COMMIT[:7]}")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="bf16")
    parser.add_argument("--gguf-quant", help="another GGUF file for --variant gguf, e.g. Q5_K_M (default Q4_K_M)")
    parser.add_argument("--output", type=Path, help="default: comfyui/ltx-2.5-face-restore[-variant].json")
    args = parser.parse_args()
    variant = VARIANTS[args.variant]
    if args.gguf_quant:
        if not variant.gguf:
            parser.error("--gguf-quant needs --variant gguf")
        variant = gguf_variant(args.gguf_quant)
    graph = build(json.loads(args.upstream.read_text()), variant)
    output = args.output or variant.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(graph, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
