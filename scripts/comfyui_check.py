"""Run the LoRA through Lightricks' ComfyUI workflow, the route the README's ComfyUI section describes.

``export`` opens the workflow in the ComfyUI frontend with a headless browser and saves the API-format prompt the
frontend would queue, so the graph is exactly what a user who loads the file gets. ``run`` patches that prompt for
each test clip (our LoRA, the clip as the source video, the clip's caption, no prompt enhancement), queues it on a
running ComfyUI server and copies each result to ``<output>/<clean clip stem>.mp4``, ready for
``scripts/evaluate.py --outputs``. ``scripts/run_comfyui_check.sh`` does the whole thing on a GPU machine.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger("comfyui_check")

JS_READY = """(types) => {
  const registered = window.LiteGraph?.registered_node_types ?? {};
  return types.filter((type) => !(type in registered));
}"""

JS_EXPORT = """async (workflow) => {
  const app = window.app ?? window.comfyAPI?.app?.app;
  await app.loadGraphData(workflow);
  const prompt = await app.graphToPrompt();
  return prompt.output;
}"""


def node_types(graph: dict[str, Any]) -> list[str]:
    """Node types the workflow uses, its subgraphs included; subgraph instances are typed by their own id."""
    subgraphs = graph.get("definitions", {}).get("subgraphs", [])
    local = {sg["id"] for sg in subgraphs}
    nodes = graph["nodes"] + [n for sg in subgraphs for n in sg["nodes"]]
    return sorted({n["type"] for n in nodes} - local)


def export(server: str, workflow: Path, output: Path) -> None:
    """Load ``workflow`` in the ComfyUI frontend and save the API-format prompt it builds."""
    from playwright.sync_api import sync_playwright  # noqa: PLC0415  (only needed for this subcommand)

    graph = json.loads(workflow.read_text())
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.goto(server)
        # The frontend registers node types from the server after the page loads; exporting earlier silently drops
        # every node it does not know yet. Wait for all of them, and stop if any is missing (e.g. a node pack failed).
        types = node_types(graph)
        missing: list[str] = types
        for _ in range(60):
            missing = page.evaluate(JS_READY, types)
            if not missing:
                break
            time.sleep(2)
        if missing:
            raise SystemExit(f"ComfyUI does not know these node types from the workflow: {missing}")
        prompt = page.evaluate(JS_EXPORT, graph)
        browser.close()
    output.write_text(json.dumps(prompt, indent=2))
    logger.info("saved %d API nodes to %s", len(prompt), output)


# Nodes of LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json (ComfyUI-LTXVideo ced6bad) that the check changes, as
# (API node id, class type, input name). check_prompt() stops if the exported prompt no longer matches.
NODES = {
    "lora": ("5004:5606", "LTXICLoRALoaderModelOnly", "lora_name"),
    "lora_strength": ("5004:5606", "LTXICLoRALoaderModelOnly", "strength_model"),
    "video": ("5001", "LoadVideo", "file"),
    "prompt": ("5508", "PrimitiveStringMultiline", "value"),  # "Prompt (positive)"
    "enhance": ("5014:5556", "ComfySwitchNode", "switch"),  # "enhance positive prompt", off by default
    "use_image": ("5014:5506", "PrimitiveBoolean", "value"),  # "use image input", ON by default
    "image": ("2004", "LoadImage", "image"),
    "size": ("5548:5026", "ResizeImageMaskNode", "resize_type.shorter_size"),  # 544 by default
    "seed": ("5516:4832", "RandomNoise", "noise_seed"),
}


def check_prompt(prompt: dict[str, Any], skip: frozenset[str] = frozenset()) -> None:
    for name, (key, class_type, field) in NODES.items():
        if name in skip:
            continue
        node = prompt.get(key)
        if node is None or node["class_type"] != class_type or field not in node["inputs"]:
            raise SystemExit(f"{name}: no {class_type}.{field} at node {key}; the workflow changed, update NODES")


def patch(prompt: dict[str, Any], settings: dict[str, object]) -> dict[str, Any]:
    """Return a copy of the prompt with ``settings`` (keys of NODES) applied."""
    patched: dict[str, Any] = json.loads(json.dumps(prompt))
    for name, value in settings.items():
        key, _, field = NODES[name]
        patched[key]["inputs"][field] = value
    return patched


def call(server: str, path: str, body: dict[str, Any] | None = None) -> Any:  # noqa: ANN401
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(server + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{path}: {error.code} {error.read().decode()[:4000]}") from error


def queue(server: str, prompt: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """Queue one prompt, wait for it and return its history entry and the seconds it took."""
    start = time.monotonic()
    prompt_id = call(server, "/prompt", {"prompt": prompt, "client_id": str(uuid.uuid4())})["prompt_id"]
    while True:
        history = call(server, f"/history/{prompt_id}")
        if prompt_id in history and history[prompt_id].get("status", {}).get("completed") is not None:
            entry: dict[str, Any] = history[prompt_id]
            if entry["status"].get("status_str") == "error":
                raise RuntimeError(json.dumps(entry["status"].get("messages"))[:2000])
            return entry, time.monotonic() - start
        time.sleep(2)


def saved_files(entry: dict[str, Any]) -> list[dict[str, str]]:
    files: list[dict[str, str]] = []
    for output in entry["outputs"].values():
        for key in ("images", "videos", "gifs"):
            files.extend(item for item in output.get(key, []) if item.get("type") == "output")
    return files


def run(args: argparse.Namespace) -> None:
    prompt = json.loads(args.prompt.read_text())
    # The ready-made workflow replaces Load Image with a blank Empty Image.
    check_prompt(prompt, frozenset({"image"}) if args.as_shipped else frozenset())
    pairs = [json.loads(line) for line in (args.pairs / "dataset.jsonl").read_text().splitlines()][: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.as_shipped:
        # Lightricks' workflow has "use image input" on; it is turned off, so Load Image only needs a valid file.
        placeholder = "check_placeholder.jpg"
        shutil.copy(
            Path(__file__).resolve().parent.parent / "docs" / "images" / "validation-progress.jpg",
            args.comfyui / "input" / placeholder,
        )
    for index, pair in enumerate(pairs):
        stem = Path(pair["video"]).stem
        if (args.output / f"{stem}.mp4").exists():
            continue
        name = f"check_{stem}.mp4"
        shutil.copy(args.pairs / pair["reference_video"], args.comfyui / "input" / name)
        settings: dict[str, object] = {
            "lora": args.lora,
            "lora_strength": 1.0,
            "prompt": pair["caption"],
            "enhance": False,
            "use_image": False,
            "size": args.size,
            "seed": args.seed,
        }
        if args.as_shipped:
            # The ready-made workflow must already carry every setting: only the video is changed.
            wrong = {k: v for k, v in settings.items() if prompt[NODES[k][0]]["inputs"][NODES[k][2]] != v}
            if wrong:
                raise SystemExit(f"the workflow does not have these settings: {wrong}")
            settings = {"video": name}
        else:
            settings |= {"video": name, "image": placeholder}
        entry, seconds = queue(args.server, patch(prompt, settings))
        files = [f for f in saved_files(entry) if f["filename"].endswith(".mp4")]
        if len(files) != 1:
            raise RuntimeError(f"expected one saved video for {stem}, got {files}")
        saved = args.comfyui / "output" / files[0].get("subfolder", "") / files[0]["filename"]
        shutil.copy(saved, args.output / f"{stem}.mp4")
        with (args.output / "timings.jsonl").open("a") as handle:
            handle.write(json.dumps({"clip": pair["video"], "seconds": round(seconds, 1)}) + "\n")
        logger.info("%d/%d %s %.1f s", index + 1, len(pairs), stem, seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export", help="save the workflow's API-format prompt")
    ex.add_argument("--workflow", type=Path, required=True)
    ex.add_argument("--output", type=Path, required=True)
    rn = sub.add_parser("run", help="restore test clips through the exported prompt")
    rn.add_argument("--prompt", type=Path, required=True, help="API-format prompt from export")
    rn.add_argument("--pairs", type=Path, required=True, help="pairs/test folder with dataset.jsonl")
    rn.add_argument("--comfyui", type=Path, required=True, help="ComfyUI folder (input/ and output/)")
    rn.add_argument("--lora", default="ltx-2.5-22b-ic-lora-face-restore-0.1.safetensors")
    rn.add_argument("--output", type=Path, required=True)
    rn.add_argument("--limit", type=int)
    rn.add_argument("--seed", type=int, default=0)
    rn.add_argument("--size", type=int, default=512, help="shorter side the source video is resized to")
    rn.add_argument("--as-shipped", action="store_true", help="change only the video; check the rest is already set")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "export":
        export(args.server, args.workflow, args.output)
    else:
        run(args)


if __name__ == "__main__":
    main()
