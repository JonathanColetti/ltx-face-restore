"""Download a section of each YouTube video in a list, curate face clips from it, and log every step.

Downloads run in a few threads (to stay polite to YouTube), curation in a process pool. The run can be
stopped and restarted: ids already in `status.jsonl` are skipped.

    uv run python scripts/build_dataset.py ids.txt data/build --download-workers 4 --curate-workers 24

Output, in the output folder:

    sources/<id>.mp4, <id>.info.json   downloaded sections and trimmed yt-dlp metadata
    curated/clips/*.mp4                 clean face clips
    curated/manifest.jsonl              one row per clip
    status.jsonl                        one row per video: outcome, clip count, timings (last row wins)
    runs/<time>-env.json, -args.json    what each (re)start ran, with which versions
    build.log
"""

import argparse
import json
import logging
import multiprocessing
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import cv2

from ltx_face_restore.curate import CurateConfig, curate_video
from ltx_face_restore.faces import YuNetDetector, ensure_yunet_model

logger = logging.getLogger("build_dataset")

FORMAT = "bv*[height>=1080]"
SORT = "res:2160"
ATTEMPTS = 3
BLOCKED_RETRIES = 6
MAX_BACKOFF = 1800.0
INFO_KEYS = (
    "id",
    "title",
    "uploader",
    "uploader_id",
    "channel",
    "channel_id",
    "webpage_url",
    "license",
    "duration",
    "upload_date",
    "format_id",
    "width",
    "height",
    "fps",
    "vcodec",
    "tbr",
)

_detector: YuNetDetector | None = None


def _init_worker(model: Path) -> None:
    global _detector  # noqa: PLW0603
    cv2.setNumThreads(1)
    _detector = YuNetDetector(model)


def _curate(
    video: Path, output_dir: Path, config: CurateConfig
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
    if _detector is None:
        raise RuntimeError("worker not initialised")
    source, rows = curate_video(video, output_dir, _detector, config)
    return (asdict(source) if source else None), rows


def download(video_id: str, sources_dir: Path, section: str) -> tuple[str, Path | None, str]:
    """Fetch one section with yt-dlp. Returns (outcome, path, detail)."""
    command = [
        "yt-dlp",
        "--quiet",
        "--no-warnings",
        "--no-progress",
        "--format",
        FORMAT,
        "--format-sort",
        SORT,
        "--download-sections",
        f"*{section}",
        "--match-filters",
        "license~='Creative Commons Attribution'",
        "--write-info-json",
        "--retries",
        "5",
        "--sleep-requests",
        "1",
        "--sleep-interval",
        "3",
        "--max-sleep-interval",
        "8",
        "--output",
        str(sources_dir / "%(id)s.%(ext)s"),
        "--",
        video_id,
    ]
    for attempt in range(ATTEMPTS):
        result = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
        if result.returncode == 0 or "ffmpeg exited" not in result.stderr:
            break
        for part in sources_dir.glob(f"{glob_escape(video_id)}.*.part"):
            part.unlink()
        time.sleep(10 * (attempt + 1))
    videos = [p for p in sources_dir.glob(f"{glob_escape(video_id)}.*") if p.suffix in {".mp4", ".webm", ".mkv"}]
    info = sources_dir / f"{video_id}.info.json"
    if info.exists():
        full = json.loads(info.read_text())
        info.write_text(json.dumps({k: full.get(k) for k in INFO_KEYS}, indent=1))
    if videos:
        return "downloaded", videos[0], ""
    detail = (result.stderr or result.stdout).strip().splitlines()
    if "not a bot" in result.stderr:
        return "blocked", None, detail[-1]
    if result.returncode == 0:
        return "filtered", None, "not CC BY or no format >= 1080p"
    return "unavailable", None, detail[-1] if detail else f"exit {result.returncode}"


def glob_escape(text: str) -> str:
    return text.replace("[", "[[]")


def write_env(output_dir: Path, args: argparse.Namespace) -> None:
    def run(*command: str) -> str:
        try:
            return subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip()
        except FileNotFoundError:
            return "missing"

    env = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "cpus": os.cpu_count(),
        "git_commit": run("git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"),
        "yt_dlp": run("yt-dlp", "--version"),
        "ffmpeg": run("ffmpeg", "-version").splitlines()[0],
        "packages": {name: version(name) for name in ("ltx-face-restore", "opencv-python-headless", "numpy")},
        "format": FORMAT,
        "format_sort": SORT,
    }
    runs = output_dir / "runs"
    runs.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (runs / f"{stamp}-env.json").write_text(json.dumps(env, indent=2))
    (runs / f"{stamp}-args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))


CurateResult = tuple[dict[str, object] | None, list[dict[str, object]]]


class Pipeline:
    """Downloads in threads; each finished download is curated in a process; results land in one queue.

    When YouTube answers with a bot check, every download pauses for a backoff that doubles up to
    MAX_BACKOFF, and the video is retried later; the rate is lowered rather than the check worked around.
    """

    def __init__(self, args: argparse.Namespace, config: CurateConfig, model: Path) -> None:
        self.sources_dir = args.output_dir / "sources"
        self.curated_dir = args.output_dir / "curated"
        self.section: str = args.section
        self.config = config
        self.results: queue.Queue[dict[str, object]] = queue.Queue()
        self.downloads = ThreadPoolExecutor(args.download_workers)
        self.curators = ProcessPoolExecutor(
            args.curate_workers,
            mp_context=multiprocessing.get_context("spawn"),  # OpenCV threads make fork unsafe
            initializer=_init_worker,
            initargs=(model,),
        )
        self.lock = threading.Lock()
        self.pause_until = 0.0
        self.backoff = 60.0
        self.blocked: Counter[str] = Counter()

    def submit(self, video_id: str) -> None:
        future = self.downloads.submit(self._fetch, video_id)
        future.add_done_callback(lambda f: self._downloaded(video_id, f))

    def _fetch(self, video_id: str) -> tuple[str, Path | None, str, float]:
        while (wait := self.pause_until - time.time()) > 0:
            time.sleep(min(wait, 30.0))
        started = time.time()
        return (*download(video_id, self.sources_dir, self.section), started)

    def _back_off(self, video_id: str) -> bool:
        """Pause all downloads after a bot check. Returns False once the video has used its retries."""
        with self.lock:
            self.blocked[video_id] += 1
            if self.blocked[video_id] > BLOCKED_RETRIES:
                return False
            now = time.time()
            if now < self.pause_until:
                # Downloads that were already in flight when the first check hit: one pause covers them all.
                logger.warning("bot check on %s during a pause, retrying after it", video_id)
                return True
            self.pause_until = now + self.backoff
            logger.warning("bot check on %s: pausing downloads for %.0f s", video_id, self.backoff)
            self.backoff = min(self.backoff * 2, MAX_BACKOFF)
        return True

    def _downloaded(self, video_id: str, future: Future[tuple[str, Path | None, str, float]]) -> None:
        started = time.time()
        try:
            outcome, path, detail, started = future.result()
        except Exception as error:
            outcome, path, detail = "error", None, repr(error)
        if outcome == "blocked" and self._back_off(video_id):
            self.submit(video_id)
            return
        if outcome == "downloaded":
            with self.lock:
                self.backoff = max(60.0, self.backoff / 2)
        row: dict[str, object] = {"id": video_id, "download": outcome, "detail": detail, "section": self.section}
        row["download_seconds"] = round(time.time() - started, 1)
        if path is None:
            self.results.put(row)
            return
        curate_started = time.time()
        job = self.curators.submit(_curate, path, self.curated_dir, self.config)
        job.add_done_callback(lambda f: self._curated(row, curate_started, f))

    def _curated(self, row: dict[str, object], started: float, future: Future[CurateResult]) -> None:
        try:
            source, clips = future.result()
            row.update(source=source, clips=clips)
        except Exception as error:
            row.update(curate_error=repr(error), clips=[])
        row["curate_seconds"] = round(time.time() - started, 1)
        self.results.put(row)

    def shutdown(self) -> None:
        self.downloads.shutdown()
        self.curators.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", type=Path, help="text file, one YouTube video id per line")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--section", default="15-195", help="seconds to download from each video")
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--curate-workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--limit", type=int, help="only the first N ids, for a pilot run")
    parser.add_argument("--min-sharpness", type=float, default=0.0, help="0 keeps every window; filter later")
    parser.add_argument("--max-clips-per-source", type=int, default=3)
    parser.add_argument("--detector-model", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    (output_dir / "sources").mkdir(parents=True, exist_ok=True)
    (output_dir / "curated").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "build.log"), logging.StreamHandler()],
    )
    write_env(output_dir, args)

    ids = list(dict.fromkeys(line.strip() for line in args.ids.read_text().splitlines() if line.strip()))
    ids = ids[: args.limit]
    status_path = output_dir / "status.jsonl"
    done = set()
    if status_path.exists():
        rows = [json.loads(line) for line in status_path.read_text().splitlines()]
        done = {r["id"] for r in rows if r["download"] != "blocked" and "not a bot" not in str(r.get("detail"))}
    todo = [i for i in ids if i not in done]
    logger.info("%d ids, %d already done, %d to do", len(ids), len(done), len(todo))

    config = CurateConfig(min_sharpness=args.min_sharpness, max_clips_per_source=args.max_clips_per_source)
    (output_dir / "curate_config.json").write_text(json.dumps(asdict(config), indent=2))
    pipeline = Pipeline(args, config, ensure_yunet_model(args.detector_model))
    for video_id in todo:
        pipeline.submit(video_id)

    total = 0
    with status_path.open("a") as status, (output_dir / "curated" / "manifest.jsonl").open("a") as manifest:
        for count in range(1, len(todo) + 1):
            row = pipeline.results.get()
            clips = row.pop("clips", [])
            if not isinstance(clips, list):
                raise TypeError("clips must be a list")
            manifest.writelines(json.dumps(clip) + "\n" for clip in clips)
            row["n_clips"] = len(clips)
            total += len(clips)
            status.write(json.dumps(row) + "\n")
            status.flush()
            manifest.flush()
            note = row.get("detail") or row.get("curate_error") or ""
            logger.info(
                "[%d/%d] %s %s %s clips=%d total=%d",
                count,
                len(todo),
                row["id"],
                row["download"],
                note,
                len(clips),
                total,
            )
    pipeline.shutdown()
    logger.info("finished: %d new clips", total)


if __name__ == "__main__":
    main()
