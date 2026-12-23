"""scripts/make_model_card.py builds the Hugging Face card from the README and the template."""

import importlib
import re
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def make(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(ROOT / "scripts")
    return importlib.import_module("make_model_card")


def test_card_from_the_real_readme_starts_with_its_yaml_and_has_every_section(make: ModuleType) -> None:
    card = make.build(make.TEMPLATE.read_text(), (ROOT / "README.md").read_text())
    assert card.startswith("---\nlicense: other\n")
    assert "<!-- README:" not in card
    for heading in ("## Highlights", "## Quick start: restore a video", "## Results", "## Versions", "## License"):
        assert f"\n{heading}\n" in card
    relative = [t for t in re.findall(r"\]\(([^)\s]+)\)", card) if not t.startswith(make.HUB_TARGETS)]
    assert relative == ["LICENSE"]  # the card's own license section links the LTX license in the model repo


def test_for_hub_points_links_and_pictures_where_they_live_on_hugging_face(make: ModuleType) -> None:
    section = (
        "## Results\n\n> [!NOTE]\n> Read [results/v0.2](results/v0.2) and [the FAQ](#faq).\n\n"
        "![chart](docs/images/results-chart.png) [code](LICENSE) [workflow](comfyui/x.json)\n"
    )
    hub = make.for_hub(section)
    assert "[!NOTE]" not in hub
    assert f"]({make.GITHUB}results/v0.2)" in hub
    assert "](#faq)" in hub
    assert "](assets/results-chart.png)" in hub
    assert f"]({make.GITHUB}LICENSE)" in hub  # the MIT code license, not the weights license on Hugging Face
    assert "](comfyui/x.json)" in hub


def test_build_stops_when_a_section_is_missing(make: ModuleType) -> None:
    with pytest.raises(SystemExit, match="no section named 'Gone'"):
        make.build("---\n---\n<!-- README: Gone -->\n", "## Here\ntext\n")
