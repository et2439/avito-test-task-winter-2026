"""Compare finished runs on val and combine them into one answer.

    python -m src.ensemble runs/5070ti runs/5070ti-yandex

P(NONE) is averaged over the runs; the price is the candidate with the largest total
probability. Every subset of runs is scored on val twice: with thresholds tuned on the whole
val, and with cross-validated thresholds. The second number picks the winner. Needs no GPU.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .data import NONE, buyer_text, read_csv
from .metric import VERTICALS, apply_thresholds, macro_f1, tune_thresholds


def load(path: Path, chats: pd.DataFrame) -> pd.DataFrame:
    p = read_csv(path).set_index("chat_id").loc[chats.chat_id]
    return pd.DataFrame({"cand": p.cand.to_numpy(), "p_none": p.p_none.astype(float).to_numpy(),
                         "lp": p.cand_logprob.astype(float).to_numpy()})


def combine(preds: list[pd.DataFrame], chats: pd.DataFrame) -> pd.DataFrame:
    """One row per chat: blended P(NONE) and the candidate with the most support."""
    buyers = [buyer_text(p) for p in chats.payload]
    cands = []
    for i, buyer in enumerate(buyers):
        votes: dict[str, float] = {}
        for p in preds:
            c = p.cand[i]
            if c != NONE and c in buyer:
                votes[c] = votes.get(c, 0.0) + (1 - p.p_none[i]) * float(np.exp(p.lp[i]))
        cands.append(max(votes, key=votes.get) if votes else NONE)
    out = chats[["chat_id", "vertical"] + (["target"] if "target" in chats else [])].copy()
    out["cand"] = cands
    out["p_none"] = np.mean([p.p_none.to_numpy() for p in preds], axis=0)
    out["in_buyer"] = [c != NONE for c in cands]
    return out.reset_index(drop=True)


def cross_validated_f1(df: pd.DataFrame, repeats: int = 20, folds: int = 5) -> float:
    rng, scores = np.random.default_rng(0), []
    for _ in range(repeats):
        fold = np.zeros(len(df), int)
        for v in VERTICALS:
            ix = np.flatnonzero(df.vertical == v)
            fold[rng.permutation(ix)] = np.arange(len(ix)) % folds
        pred = pd.Series(NONE, index=df.index, dtype=object)
        for k in range(folds):
            thr, _ = tune_thresholds(df[fold != k], True)
            pred[fold == k] = apply_thresholds(df[fold == k], thr, True)
        scores.append(macro_f1(df.assign(pred=pred))[0])
    return float(np.mean(scores))


def evaluate_all(runs: list[Path], data: Path, out: Path) -> list[str]:
    """Score every subset of runs on val, write the answer of the best one, return its runs."""
    va, te = read_csv(data / "val.csv"), read_csv(data / "test.csv")
    val = {}
    for run in runs:
        k = json.loads((run / "report.json").read_text("utf-8"))["best_epoch"]
        val[run] = load(run / f"val_preds_epoch{k}.csv", va)
    results = []
    for n in range(1, len(runs) + 1):
        for subset in combinations(runs, n):
            df = combine([val[r] for r in subset], va)
            thr, _ = tune_thresholds(df, True)
            f, per = macro_f1(df.assign(pred=apply_thresholds(df, thr, True)))
            results.append((cross_validated_f1(df), f, per, thr, subset))
    results.sort(key=lambda r: -r[0])
    lines = [f"cross-validated {cv:.4f} | tuned {f:.4f} | "
             + " ".join(f"{v} {x:.3f}" for v, x in per.items())
             + " | " + " + ".join(r.name for r in subset) for cv, f, per, _, subset in results]
    print("\n".join(lines), flush=True)

    from .pipeline import write_answer
    _, _, _, thr, subset = results[0]
    test = []
    for run in subset:
        final = run / "test_preds_stage2.csv"        # retrained on train+val, if it exists
        test.append(load(final if final.exists() else run / "test_preds_stage1.csv", te))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_answer(te, apply_thresholds(combine(test, te), thr, True), out / "answer.csv")
    return [r.name for r in subset]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/ensemble"))
    args = ap.parse_args()
    evaluate_all(args.runs, args.data, args.out)


if __name__ == "__main__":
    main()
