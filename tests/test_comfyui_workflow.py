"""The shipped ComfyUI workflow carries every setting the README's ComfyUI section lists."""

import json
from pathlib import Path
from typing import Any

import pytest

from ltx_face_restore.pairs import DEFAULT_CAPTION

WORKFLOW = Path(__file__).resolve().parent.parent / "comfyui" / "ltx-2.5-face-restore.json"
LORA = "ltx-2.5-22b-ic-lora-face-restore-0.1.safetensors"


@pytest.fixture(scope="module")
def graph() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(WORKFLOW.read_text())
    return loaded


def top(graph: dict[str, Any], node_id: int) -> dict[str, Any]:
    found: dict[str, Any] = next(n for n in graph["nodes"] if n["id"] == node_id)
    return found


def inner(graph: dict[str, Any], subgraph: str, node_id: int) -> dict[str, Any]:
    sg = next(s for s in graph["definitions"]["subgraphs"] if s["name"] == subgraph)
    found: dict[str, Any] = next(n for n in sg["nodes"] if n["id"] == node_id)
    return found


def test_lora(graph: dict[str, Any]) -> None:
    assert top(graph, 5004)["widgets_values"][5:7] == [LORA, 1]
    assert inner(graph, "Load Models", 5606)["widgets_values"][0] == LORA
    assert [m["name"] for m in top(graph, 5004)["properties"]["models"] if "lora" in m["name"]] == [LORA]


def test_inputs(graph: dict[str, Any]) -> None:
    use_image, _, enhance = top(graph, 5014)["widgets_values"][:3]
    assert (use_image, enhance) == (False, False)
    assert top(graph, 5508)["widgets_values"] == [DEFAULT_CAPTION]
    assert inner(graph, "Source Video", 5026)["widgets_values"][:2] == ["scale shorter dimension", 512]


def test_start_image_needs_no_file(graph: dict[str, Any]) -> None:
    start = top(graph, 2004)
    assert start["type"] == "EmptyImage"
    assert [o["name"] for o in start["outputs"]] == ["IMAGE"]
    assert [link for link in graph["links"] if link[1] == 2004] == [[13468, 2004, 0, 5014, 2, "IMAGE"]]


def test_seed(graph: dict[str, Any]) -> None:
    assert top(graph, 5516)["widgets_values"][0] == 0
    assert inner(graph, "Sampler - Distilled (8 steps)", 4832)["widgets_values"][0] == 0


def test_notices(graph: dict[str, Any]) -> None:
    notice = top(graph, graph["last_node_id"])
    others = [n for n in graph["nodes"] if n is not notice]
    assert "deblur" not in json.dumps([others, graph["definitions"]]).lower()  # the notice itself names what changed
    assert notice["type"] == "MarkdownNote"
    assert "Changed by ltx-face-restore" in notice["widgets_values"][0]
    assert "Attachment A" in notice["widgets_values"][0]
    assert (WORKFLOW.parent / "LICENSE-LTX-2").read_text().lstrip().startswith("LTX-2 Community License Agreement")
