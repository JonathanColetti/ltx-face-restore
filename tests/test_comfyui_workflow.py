"""scripts/make_comfyui_workflow.py on a small stand-in for the Lightricks workflow, and the file it shipped."""

import copy
import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from ltx_face_restore.pairs import DEFAULT_CAPTION

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / "comfyui" / "ltx-2.5-face-restore.json"


@pytest.fixture
def make(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(ROOT / "scripts")
    return importlib.import_module("make_comfyui_workflow")


def upstream_graph(deblur: str) -> dict[str, Any]:
    """Only the nodes the generator changes, with the values the upstream workflow has."""
    download = {"name": deblur, "url": "https://example.com/deblur", "directory": "loras"}
    deblur_link = f"[ IC-LoRA Deblur - {deblur} ](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Deblur/blob/main/{deblur})"

    def n(node_id: int, node_type: str, widgets: list[Any], **extra: object) -> dict[str, Any]:
        return {"id": node_id, "type": node_type, "widgets_values": widgets, **extra}

    def subgraph(name: str, node: dict[str, Any]) -> dict[str, Any]:
        return {"name": name, "nodes": [node]}

    return {
        "id": "upstream",
        "last_node_id": 6000,
        "links": [],
        "nodes": [
            n(
                5004,
                "b7c1e94a-3f52-4d08-9a61-2e7c5d4f8a13",
                [0, 0, 0, 0, 0, deblur, 1],
                properties={"models": [dict(download)]},
            ),
            n(5014, "c28230e9-b195-4ec2-9679-39e1e920f733", [True, "x", False]),
            n(5516, "f9337bd7-ca7a-4a59-99f1-65b664bed7e7", [42]),
            n(5508, "PrimitiveStringMultiline", [""]),
            n(
                2004,
                "LoadImage",
                ["example.png"],
                outputs=[{"name": "IMAGE", "links": [1]}, {"name": "MASK", "links": None}],
            ),
            n(5526, "MarkdownNote", [f"Models\n\n- {deblur_link}\n\n{deblur}\n\n## Report Issues\n"]),
            n(5529, "MarkdownNote", ["Uses the deblur IC-LoRA."]),
            n(5527, "MarkdownNote", ["The deblur\n**IC-LoRA** cleans the video."]),
        ],
        "definitions": {
            "subgraphs": [
                subgraph(
                    "Load Models",
                    n(5606, "LTXICLoRALoaderModelOnly", [deblur], properties={"models": [dict(download)]}),
                ),
                subgraph("Input Parameters", n(5506, "PrimitiveBoolean", [False])),
                subgraph("Sampler - Distilled (8 steps)", n(4832, "RandomNoise", [42])),
                subgraph("Source Video", n(5026, "ResizeImageMaskNode", ["scale shorter dimension", 544])),
            ]
        },
    }


def find(nodes: list[dict[str, Any]], node_id: int) -> dict[str, Any]:
    found: dict[str, Any] = next(n for n in nodes if n["id"] == node_id)
    return found


def inner(graph: dict[str, Any], name: str, node_id: int) -> dict[str, Any]:
    return find(next(s for s in graph["definitions"]["subgraphs"] if s["name"] == name)["nodes"], node_id)


def test_build_applies_every_setting_the_readme_lists(make: ModuleType) -> None:
    upstream = upstream_graph(make.DEBLUR)
    before = copy.deepcopy(upstream)
    graph = make.build(upstream)

    assert upstream == before  # the input is not changed in place
    top = graph["nodes"]
    assert find(top, 5004)["widgets_values"][5:7] == [make.LORA, 1]
    assert inner(graph, "Load Models", 5606)["widgets_values"] == [make.LORA]
    assert find(top, 5004)["properties"]["models"][0]["url"] == make.LORA_URL
    assert find(top, 5014)["widgets_values"][0] is False  # use image input off
    assert find(top, 5508)["widgets_values"] == [DEFAULT_CAPTION]
    assert inner(graph, "Source Video", 5026)["widgets_values"] == ["scale shorter dimension", 512]
    assert find(top, 5516)["widgets_values"] == [0]
    assert inner(graph, "Sampler - Distilled (8 steps)", 4832)["widgets_values"] == [0]
    start = find(top, 2004)
    assert start["type"] == "EmptyImage"
    assert [o["name"] for o in start["outputs"]] == ["IMAGE"]
    assert make.DEBLUR not in json.dumps([*top[:-1], graph["definitions"]])
    notice = top[-1]
    assert notice["id"] == graph["last_node_id"] == 6001
    assert "Changed by ltx-face-restore" in notice["widgets_values"][0]


def test_build_stops_when_the_upstream_workflow_changed(make: ModuleType) -> None:
    upstream = upstream_graph(make.DEBLUR)
    inner(upstream, "Source Video", 5026)["widgets_values"][1] = 768
    with pytest.raises(SystemExit, match="expected 544"):
        make.build(upstream)


def test_shipped_workflow_matches_the_generator(make: ModuleType) -> None:
    text = WORKFLOW.read_text()
    assert make.LORA in text
    assert make.DEBLUR not in text


def test_notices() -> None:
    graph = json.loads(WORKFLOW.read_text())
    notice = find(graph["nodes"], graph["last_node_id"])
    others = [n for n in graph["nodes"] if n is not notice]
    assert "deblur" not in json.dumps([others, graph["definitions"]]).lower()  # the notice itself names what changed
    assert notice["type"] == "MarkdownNote"
    assert "Changed by ltx-face-restore" in notice["widgets_values"][0]
    assert "Attachment A" in notice["widgets_values"][0]
    assert (WORKFLOW.parent / "LICENSE-LTX-2").read_text().lstrip().startswith("LTX-2 Community License Agreement")


@pytest.mark.parametrize("name", ["int8", "gguf"])
def test_low_memory_workflows_change_only_the_two_big_models(make: ModuleType, name: str) -> None:
    variant = make.VARIANTS[name]
    shipped = json.loads(variant.output.read_text())
    expected = json.loads(WORKFLOW.read_text())
    make.use_variant(expected, variant)
    expected["id"] = shipped["id"]
    expected["nodes"][-1]["widgets_values"] = shipped["nodes"][-1]["widgets_values"]  # the notice names the variant
    assert expected == shipped
    notice = shipped["nodes"][-1]["widgets_values"][0]
    assert variant.transformer in notice
    assert variant.text_encoder in notice


def test_gguf_workflow_loads_the_transformer_with_comfyui_gguf(make: ModuleType) -> None:
    graph = json.loads(make.VARIANTS["gguf"].output.read_text())
    loader = inner(graph, "Load Models", 5602)
    assert loader["type"] == "UnetLoaderGGUF"
    assert loader["widgets_values"] == ["ltx-2.5-22b-distilled-Q4_K_M.gguf"]
    assert [i["name"] for i in loader["inputs"]] == ["unet_name"]
    assert "ComfyUI-GGUF" in find(graph["nodes"], 5526)["widgets_values"][0]
    for api_id in (5504, 5505):  # they would reject the .gguf name; muted, the switches skip them
        assert inner(graph, "Input Parameters", api_id)["mode"] == 2


def test_int8_workflow_uses_only_core_loaders(make: ModuleType) -> None:
    graph = json.loads(make.VARIANTS["int8"].output.read_text())
    assert inner(graph, "Load Models", 5602)["type"] == "UNETLoader"
    assert inner(graph, "Load Models", 5602)["widgets_values"][0].endswith("comfy-int8-convrot.safetensors")
    assert inner(graph, "Load Models", 5605)["widgets_values"][0].endswith("comfy-int8-convrot.safetensors")
