"""Competition metric (macro F1 over verticals) and per-vertical threshold tuning."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import NONE

VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def f1_counts(pred: pd.Series, true: pd.Series) -> tuple[int, int, int]:
    p_has = pred != NONE
    t_has = true != NONE
    P, T = int(p_has.sum()), int(t_has.sum())
    C = int((p_has & t_has & (pred == true)).sum())
    return C, P, T


def f1(pred, true) -> float:
    C, P, T = f1_counts(pd.Series(list(pred)), pd.Series(list(true)))
    return 2 * C / (P + T) if P + T else 1.0


def macro_f1(df: pd.DataFrame, pred_col="pred", true_col="target") -> tuple[float, dict]:
    per = {}
    for v in VERTICALS:
        d = df[df.vertical == v]
        if len(d):
            per[v] = f1(d[pred_col], d[true_col])
    return float(np.mean(list(per.values()))), per


def apply_thresholds(df: pd.DataFrame, thr: dict, require_in_buyer: bool = False,
                     cand_col="cand", p_col="p_none") -> pd.Series:
    """Answer the candidate price when P(NONE) < threshold of the chat's vertical.

    With ``require_in_buyer`` a candidate that is not a literal substring of the buyer's
    messages is replaced by NONE: such an answer can never match exactly, and under this F1
    a NONE costs less than a wrong price (wrong price: P+1 and T+1, NONE: only T+1).
    """
    t = df.vertical.map(thr).fillna(0.5)
    has = (df[p_col] < t) & (df[cand_col] != NONE) & (df[cand_col].str.len() > 0)
    if require_in_buyer:
        has &= df["in_buyer"].astype(str).isin(["True", "true", "1"])
    return df[cand_col].where(has, NONE)


def tune_thresholds(df: pd.DataFrame, require_in_buyer: bool = False,
                    grid=None) -> tuple[dict, dict]:
    """Pick, per vertical, the P(NONE) threshold that maximises that vertical's F1.

    F1 of each vertical depends only on its own threshold, so they are tuned independently.
    To be less sensitive to noise on the small verticals we take the centre of the plateau of
    thresholds whose F1 is within 0.002 of the best.
    """
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2) if grid is None else grid
    thr, report = {}, {}
    for v in VERTICALS:
        d = df[df.vertical == v]
        if not len(d):
            continue
        # usable candidates and correct ones do not depend on t: count them for all t at once
        usable = (apply_thresholds(d, {v: np.inf}, require_in_buyer) != NONE).to_numpy()
        right = usable & (d["cand"] == d["target"]).to_numpy()
        below = d["p_none"].to_numpy()[:, None] < grid[None]
        P, C = (below & usable[:, None]).sum(0), (below & right[:, None]).sum(0)
        scores = 2 * C / np.maximum(P + int((d["target"] != NONE).sum()), 1)
        best = scores.max()
        ok = grid[scores >= best - 0.002]
        t_mid = float(np.median(ok))
        # the plateau may be non-contiguous: fall back to the arg-max if its centre is worse
        if scores[np.argmin(np.abs(grid - t_mid))] < best - 0.002:
            t_mid = float(grid[scores.argmax()])
        thr[v] = t_mid
        report[v] = {"f1_at_0.5": float(scores[np.argmin(np.abs(grid - 0.5))]),
                     "best_f1": float(best), "threshold": thr[v]}
    return thr, report
