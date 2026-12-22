# KEEP (trained on VFHQ) on the same test clips, 2026-12-22

Scores from `scripts/run_keep_baseline.sh` at commit `e51e8b2`: KEEP ([jnjaby/KEEP](https://github.com/jnjaby/KEEP) at
`f382730`, its default VFHQ-trained `KEEP-b76feb75.pth`) restoring the first 40 clips of the test split in
in-the-wild mode (face detection and alignment, paste back, Real-ESRGAN background, `-s 1`), scored by
`scripts/evaluate.py --outputs`. The other methods come from `../first-run/results.jsonl` via `--include`; the
`degraded` row was recomputed and matches the first run.

Evaluation only, under KEEP's S-Lab License 1.0 (non-commercial). KEEP's outputs are not kept here, only scores.

| File | What |
| --- | --- |
| `summary.md`, `summary.json` | Mean metrics per method, KEEP alongside the first run |
| `results.jsonl` | Metrics for every clip and method |
| `gpu.txt`, `pip-freeze.txt`, `ltx_face_restore_commit.txt` | Environment of the KEEP run (RTX 4090) |
