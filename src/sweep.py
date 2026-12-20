"""Unattended run over several models (OVERNIGHT=1 bash run_linux.sh).

Trains each model on train and scores it on val, retrains the members of the best combination
on train+val, and refreshes runs/ensemble/answer.csv after every step, so there is always a
best-so-far answer. A failed step is retried once and then skipped. Starting it again resumes.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

from .config import PRESETS, auto_preset
from .ensemble import evaluate_all

RUNS = Path("runs")
OUT = RUNS / "ensemble"
DOWNLOAD_GB = {"yandex": 17, "nemo": 25, "qwen14b": 30}


def say(text: str) -> None:
    line = f"[sweep {time.strftime('%d.%m %H:%M')}] {text}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sweep_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def keep_awake() -> None:
    if os.name == "nt":     # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no sleep while we run
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def enough_disk(preset: str) -> bool:
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.constants import HF_HUB_CACHE
    if isinstance(try_to_load_from_cache(PRESETS[preset]["model_name"], "config.json"), str):
        return True         # download already started or finished
    need = DOWNLOAD_GB.get(preset.split("-")[-1], 17) + 5
    cache = Path(HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache).free / 1e9
    if free < need:
        say(f"SKIP {preset}: needs {need} GB of free disk, only {free:.0f} GB left")
    return free >= need


def step(preset: str, extra: list[str]) -> bool:
    for attempt in (1, 2):
        say(f"start {preset} {' '.join(extra)} (attempt {attempt})")
        code = subprocess.run([sys.executable, "-m", "src.pipeline", preset, *extra]).returncode
        if code == 0:
            say(f"done {preset}")
            return True
        say(f"FAILED {preset}, exit code {code}")
        time.sleep(20)
    return False


def refresh() -> list[str]:
    """Best combination of everything finished so far + one zip with all small files."""
    runs = [p.parent for p in sorted(RUNS.glob("*/report.json"))
            if (p.parent / "test_preds_stage1.csv").exists()]
    best: list[str] = []
    try:
        if runs:
            best = evaluate_all(runs, Path("data"), OUT)
            say(f"best so far: {' + '.join(best)} -> {OUT / 'answer.csv'}")
        with zipfile.ZipFile(RUNS / "results_all.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for d in [OUT, *[p for p in RUNS.iterdir() if p.is_dir() and p != OUT]]:
                for f in sorted(d.glob("*")):
                    if f.suffix in (".csv", ".json", ".txt"):
                        z.write(f, f.relative_to(RUNS))
    except Exception:
        say("combining failed:\n" + traceback.format_exc())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="yandex nemo qwen14b (default: all that fit)")
    ap.add_argument("--hours", type=float, default=15, help="start no new step after this")
    ap.add_argument("--debug", type=int, default=0, help="test run: N training steps")
    args = ap.parse_args()
    keep_awake()
    card = "5070ti" if args.debug else auto_preset()
    models = args.models or (["yandex", "nemo", "qwen14b"] if card == "5070ti" else ["yandex"])
    presets = [f"{card}-{m}" for m in models if f"{card}-{m}" in PRESETS]
    debug = ["--max_steps", str(args.debug)] if args.debug else []
    t0 = time.time()
    in_time = lambda: time.time() - t0 < args.hours * 3600
    say(f"plan: {presets}")

    def retrain_best():
        for name in refresh():
            if name in presets and not (RUNS / name / "answer.csv").exists() and in_time():
                step(name, debug)
                refresh()

    # The first two models give two new opinions; retrain what helps before trying the 14B.
    for group in (presets[:2], presets[2:]):
        for p in group:
            if in_time() and (args.debug or enough_disk(p)):
                step(p, ["--stage1_only", *debug])
                refresh()
        if group:
            retrain_best()
    say("ALL DONE: send runs/results_all.zip, the best answer is runs/ensemble/answer.csv")


if __name__ == "__main__":
    main()
