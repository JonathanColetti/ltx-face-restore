"""Drop the optional natten extra from LTX-2, so `uv sync` works.

At the pinned LTX-2 commit, ltx-core lists an optional `natten` extra whose package index returns 404, and uv
stops resolving the whole project. Nothing here uses natten. Run it from an LTX-2 checkout before `uv sync`:

    python3 drop_natten.py packages/ltx-core/pyproject.toml

It only edits that file, and does nothing when the extra is already gone.
"""

import re
import sys
from pathlib import Path


def drop_natten(text: str) -> str:
    text = re.sub(r"\nnatten = \[\n.*?\n\]\n", "\n", text, flags=re.S)
    text = re.sub(r'natten = \{ index = "natten" \}\n', "", text)
    return re.sub(r'\n\[\[tool\.uv\.index\]\]\nname = "natten"\n.*?explicit = true\n', "\n", text, flags=re.S)


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "packages/ltx-core/pyproject.toml")
    path.write_text(drop_natten(path.read_text()))
