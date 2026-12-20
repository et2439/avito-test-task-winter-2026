"""Zip the small result files of a run (answers, val/test predictions, report, log)."""
import sys
import zipfile
from pathlib import Path

PATTERNS = ["answer*.csv", "report.json", "log.txt", "val_errors.csv", "val_preds_*.csv",
            "test_preds_*.csv", "stage*/final/train_config.json"]


def pack(run) -> None:
    run = Path(run)
    dst = run / f"results_{run.name}.zip"
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for pat in PATTERNS:
            for f in sorted(run.glob(pat)):
                z.write(f, f.relative_to(run))
    print(f"[pack] {dst}", flush=True)


if __name__ == "__main__":
    pack(sys.argv[1])
