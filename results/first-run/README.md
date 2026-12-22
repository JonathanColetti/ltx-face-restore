# First run, 2026-12-22

Evaluation outputs and the run environment of the first training run, copied from the private model repo
(`face_restore_ic_lora/eval/` and `logs/`), which also holds the checkpoints, validation videos, training log, offline
Weights & Biases run, `uv.lock` and `pip freeze`.

| File | What |
| --- | --- |
| `summary.md`, `summary.json` | Mean metrics per method over the 40 test clips |
| `results.jsonl` | Metrics for every clip and method |
| `config.yaml` | The resolved ltx-trainer config |
| `env.txt` | Commits, model and dataset revisions, GPU |

`env.txt` records `ltx_face_restore_commit: bbfcc60` because the working tree was synced before the next commit was
made. The code that ran matches `7e48c92`, which only adds installing the `hf` CLI to `train_on_gpu.sh`.

To repeat it: build the dataset at revision `bc0a953` of the dataset repo (or rebuild it with `docs/reproduce.md`),
then run `scripts/train_on_gpu.sh` at `7e48c92` with the same `LTX_COMMIT`. Seeds: training 42, degradations 0, 1
and 2 for train, val and test, evaluation 0.
