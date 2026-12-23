# Contributing

Issues and pull requests are welcome. For anything larger than a small fix, open an issue first so we can agree
on the approach.

## Setup

```bash
uv sync
uv run pre-commit install
```

`ffmpeg` must be on your `PATH` for the video tests.

## Checks

Pre-commit runs these on every commit, and CI runs them on every pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests scripts
uv run pytest
```

## Guidelines

- Keep pull requests focused on one change, and add or update tests with it.
- Use absolute imports (`from ltx_face_restore.video import ...`).
- Never commit dataset files, videos of real people, or model weights.
- Code shared by more than one script goes in the `ltx_face_restore` package, not in another script, so no script
  has to change `sys.path`.
- The Hugging Face model card is built from this README. After changing a section it uses, rebuild it with
  `uv run python scripts/make_model_card.py --output model-card.md` and upload that file as `README.md`.
