"""End-to-end run: train -> validate & tune -> (retrain on train+val) -> answer.csv.

    python -m src.pipeline                       # preset chosen by GPU memory
    python -m src.pipeline 3060 --set epochs=2   # explicit preset + overrides

Every stage writes its result under ``--out`` and is skipped when that result already
exists, so after a crash simply run the same command again (training resumes from its
last checkpoint).

Outputs (in --out):
    stage1/                    LoRA trained on train.csv (epoch_k/, final/)
    val_preds_epoch{k}.csv     val predictions (candidate, P(NONE)) for each epoch adapter
    report.json                val scores, chosen epoch, per-vertical thresholds
    val_errors.csv             val mistakes of the chosen model, for error analysis
    answer_stage1.csv          test answer from the stage-1 model (submittable early)
    stage2/                    LoRA retrained on train+val (if full_retrain)
    answer.csv                 final answer
    results_<run>.zip          the small files above, refreshed after each answer
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd  # noqa: E402


def read_preds(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["p_none"] = df.p_none.astype(float)
    return df


class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()


def write_answer(test_df: pd.DataFrame, preds: pd.Series, path: Path) -> None:
    ans = pd.DataFrame({"chat_id": test_df.chat_id.values, "target_price": preds.values})
    ans["target_price"] = ans.target_price.fillna("NONE").astype(str)
    ans.loc[ans.target_price.str.strip() == "", "target_price"] = "NONE"
    ans.to_csv(path, index=False, encoding="utf-8")
    # sanity check exactly as the grader reads it
    back = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(back.columns) == ["chat_id", "target_price"]
    assert len(back) == len(test_df) and set(back.chat_id) == set(test_df.chat_id)
    assert (back.target_price != "").all()
    assert (back.target_price.values == ans.target_price.values).all()
    n_price = int((back.target_price != "NONE").sum())
    print(f"[answer] wrote {path} ({len(back)} rows, {n_price} with a price)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("preset_pos", nargs="?", metavar="preset", help="same as --preset")
    ap.add_argument("--preset", default="auto", help="auto = by GPU memory; see src/config.py")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None, help="run directory (default runs/<preset>)")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N rows per split")
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop training early")
    ap.add_argument("--stage1_only", action="store_true",
                    help="stop after answer_stage1.csv; run again without it to retrain")
    args = ap.parse_args(argv)

    from .config import auto_preset, make_config
    args.preset = args.preset_pos or args.preset
    if args.preset == "auto":
        args.preset = auto_preset()
    elif args.preset == "yandex":
        args.preset = f"{auto_preset()}-yandex"
    cfg = make_config(args.preset, args.set)
    out = Path(args.out or f"runs/{args.preset}")
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out / "log.txt")
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} preset={args.preset}\n{cfg.to_json()}",
          flush=True)

    import torch
    from .data import encode_df, read_csv, buyer_text
    from .metric import apply_thresholds, macro_f1, tune_thresholds
    from .model import free_gpu, load_for_inference, load_tokenizer
    from .pack_results import pack
    from .predict import predict
    from .train import train

    if torch.cuda.is_available():
        if os.name == "nt":
            # Windows silently spills into slow shared memory; prefer an OOM, which we split
            torch.cuda.set_per_process_memory_fraction(0.94)
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB", flush=True)
    else:
        print("WARNING: CUDA not available, running on CPU", flush=True)

    data = Path(args.data)
    tr, va, te = (read_csv(data / f) for f in ("train.csv", "val.csv", "test.csv"))
    if args.limit:
        tr, va, te = (d.sample(min(args.limit, len(d)), random_state=0) for d in (tr, va, te))
    tok = load_tokenizer(cfg.model_name)
    t0 = time.time()
    ex_tr = encode_df(tr, tok, cfg, with_target=True)
    ex_va = encode_df(va, tok, cfg, with_target=True)
    ex_te = encode_df(te, tok, cfg, with_target=False)
    n_tok = sum(len(e["prompt_ids"]) + len(e["answer_ids"]) for e in ex_tr)
    print(f"[data] encoded in {time.time() - t0:.0f}s; train tokens/epoch {n_tok:,}", flush=True)
    max_steps = args.max_steps or None

    # ---------------- stage 1: train on train.csv
    s1 = out / "stage1"
    train(cfg, ex_tr, str(s1), tok, max_steps=max_steps)
    free_gpu()

    # buyer-side text of every chat: a valid answer must be a substring of it
    buyer = {r.chat_id: buyer_text(r.payload) for d in (va, te) for r in d.itertuples()}

    def add_in_buyer(df):
        df["in_buyer"] = [c in buyer[i] for i, c in zip(df.chat_id, df.cand)]
        return df

    # ---------------- stage 2: validate every epoch adapter, tune thresholds
    report_path = out / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        adapters = sorted(s1.glob("epoch_*"), key=lambda p: int(p.name.split("_")[1]))
        adapters = [p for p in adapters if (p / "adapter_config.json").exists()] or [s1 / "final"]
        model = None
        report = {"runs": {}}
        for ad in adapters:
            k = int(ad.name.split("_")[1]) if ad.name.startswith("epoch_") else cfg.epochs
            vp_path = out / f"val_preds_epoch{k}.csv"
            if vp_path.exists():
                vp = read_preds(vp_path)
            else:
                if model is None:
                    model = load_for_inference(cfg, str(ad))
                    name = "default"
                else:
                    name = f"e{k}"
                    model.load_adapter(str(ad), adapter_name=name)
                model.set_adapter(name)
                vp = predict(model, tok, ex_va, cfg)
                vp = vp.merge(va[["chat_id", "target"]], on="chat_id")
                vp.to_csv(vp_path, index=False, encoding="utf-8")
            add_in_buyer(vp)
            has = vp.target != "NONE"
            cand_acc = float((vp.cand[has] == vp.target[has]).mean())
            for rib in (True, False):     # True first: wins ties (it can only help)
                vp["pred"] = apply_thresholds(vp, {}, rib)          # 0.5 everywhere ~ greedy
                f_greedy, per_greedy = macro_f1(vp)
                thr, rep = tune_thresholds(vp, rib)
                vp["pred"] = apply_thresholds(vp, thr, rib)
                f_tuned, per_tuned = macro_f1(vp)
                key = f"epoch{k}_inbuyer{int(rib)}"
                report["runs"][key] = {
                    "epoch": k, "require_in_buyer": rib,
                    "macro_f1_t0.5": f_greedy, "per_vertical_t0.5": per_greedy,
                    "macro_f1_tuned": f_tuned, "per_vertical_tuned": per_tuned,
                    "thresholds": thr, "tuning": rep, "cand_exact_when_price": cand_acc}
                print(f"[val] {key}: macro-F1 @0.5 {f_greedy:.4f} | tuned {f_tuned:.4f} "
                      f"{ {v: round(x, 4) for v, x in per_tuned.items()} } thr {thr} "
                      f"| candidate exact when price {cand_acc:.4f}", flush=True)
        best = max(report["runs"], key=lambda k: report["runs"][k]["macro_f1_tuned"])
        b = report["runs"][best]
        report.update(best=best, best_epoch=b["epoch"], require_in_buyer=b["require_in_buyer"],
                      thresholds=b["thresholds"], val_macro_f1=b["macro_f1_tuned"])
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        # error analysis file
        vp = add_in_buyer(read_preds(out / f"val_preds_epoch{b['epoch']}.csv"))
        vp["pred"] = apply_thresholds(vp, b["thresholds"], b["require_in_buyer"])
        err = vp[vp.pred != vp.target].merge(va[["chat_id", "payload"]], on="chat_id")
        err["buyer_text"] = err.payload.map(buyer_text)
        err.drop(columns="payload").to_csv(out / "val_errors.csv", index=False, encoding="utf-8")
        model = None
        free_gpu()
    best_k, thr, rib = report["best_epoch"], report["thresholds"], report["require_in_buyer"]
    print(f"[val] best: {report['best']} macro-F1 {report['val_macro_f1']:.4f}, "
          f"thresholds {thr}", flush=True)

    def answer_from(tp_path: Path, model_dir: Path | None, dst: Path):
        if tp_path.exists():
            tp = read_preds(tp_path)
        else:
            model = load_for_inference(cfg, str(model_dir))
            tp = predict(model, tok, ex_te, cfg)
            tp.to_csv(tp_path, index=False, encoding="utf-8")
            del model
            free_gpu()
        tp = add_in_buyer(te[["chat_id"]].merge(tp, on="chat_id", how="left"))
        write_answer(te, apply_thresholds(tp, thr, rib), dst)

    # ---------------- stage 1 answer (fallback, available early)
    ans1 = out / "answer_stage1.csv"
    if not ans1.exists():
        ad = s1 / f"epoch_{best_k}"
        ad = ad if (ad / "adapter_config.json").exists() else s1 / "final"
        answer_from(out / "test_preds_stage1.csv", ad, ans1)
        pack(out)

    if args.stage1_only:
        return

    # ---------------- stage 3: retrain on train+val, predict test
    final = out / "answer.csv"
    if final.exists():
        print(f"[done] {final} already exists", flush=True)
        return
    if not cfg.full_retrain:
        shutil.copy(ans1, final)
        print(f"[done] full_retrain=False -> {final} = {ans1.name}", flush=True)
        pack(out)
        return
    cfg.epochs = best_k
    s2 = out / "stage2"
    train(cfg, ex_tr + ex_va, str(s2), tok, max_steps=max_steps)
    free_gpu()
    answer_from(out / "test_preds_stage2.csv", s2 / "final", final)
    a1 = pd.read_csv(ans1, dtype=str, keep_default_na=False).set_index("chat_id").target_price
    a2 = pd.read_csv(final, dtype=str, keep_default_na=False).set_index("chat_id").target_price
    print(f"[done] {final}; agreement with stage-1 answer {(a1 == a2.reindex(a1.index)).mean():.3f}",
          flush=True)
    pack(out)


if __name__ == "__main__":
    main()
