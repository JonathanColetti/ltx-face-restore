"""Build the Hugging Face model card from docs/model-card/template.md and the GitHub README.

    uv run python scripts/make_model_card.py --output model-card.md
    hf upload JonathanColetti/ltx-face-restore-ic-lora model-card.md README.md

The template holds what only the Hugging Face page has: the YAML header with the license gate, the intro, the
training data and versions sections, and the license and citation in their Hugging Face form. Each
`<!-- README: <heading> -->` line in it is replaced by the README section with that `## ` heading, so usage,
results and the FAQ are written once, in README.md.

In those sections, pictures under docs/images/ point at assets/ in the model repo (upload docs/images there too)
and links to files of this repo point at GitHub. GitHub only note markers (`> [!NOTE]`) are dropped.
"""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "docs" / "model-card" / "template.md"
GITHUB = "https://github.com/JonathanColetti/ltx-face-restore/blob/main/"
PLACEHOLDER = re.compile(r"^<!-- README: (.+?) -->$", re.M)
# Relative links that resolve on Hugging Face as they are: anchors, and folders the model repo also has. LICENSE is
# not one of them: in the README it is the MIT code license, on Hugging Face the LTX license of the weights.
HUB_TARGETS = ("http://", "https://", "mailto:", "#", "assets/", "comfyui/")


def readme_sections(readme: str) -> dict[str, str]:
    """`## ` heading to its text, heading line included, up to the next `## ` heading."""
    parts = re.split(r"(?m)^## (.+)$", readme)
    return {parts[i]: f"## {parts[i]}{parts[i + 1]}" for i in range(1, len(parts), 2)}


def for_hub(section: str) -> str:
    """Point a README section at the places its links and pictures have on Hugging Face."""
    section = section.replace("docs/images/", "assets/")
    section = re.sub(r"^> \[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\n", "", section, flags=re.M)

    def link(match: re.Match[str]) -> str:
        target = match.group(1)
        return match.group(0) if target.startswith(HUB_TARGETS) else f"]({GITHUB}{target})"

    return re.sub(r"\]\(([^)\s]+)\)", link, section)


def build(template: str, readme: str) -> str:
    sections = readme_sections(readme)
    missing = [name for name in PLACEHOLDER.findall(template) if name not in sections]
    if missing:
        raise SystemExit(f"the README has no section named {missing[0]!r}")
    card = PLACEHOLDER.sub(lambda m: for_hub(sections[m.group(1)]).rstrip() + "\n", template)
    card = re.sub(r"\A<!--.*?-->\n", "", card, flags=re.S)  # the template's own note; the YAML header must come first
    return re.sub(r"\n{3,}", "\n\n", card)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(build(args.template.read_text(), args.readme.read_text()))


if __name__ == "__main__":
    main()
