"""LoRA supervised fine-tuning: prompt -> exact price text (or NONE).

Plain PyTorch loop (no HF Trainer) so that:
  * the loss/logits are computed only on the few answer tokens (``logits_to_keep``), which
    avoids materialising a [batch, seq, 150k] logits tensor;
  * micro-batches are length-bucketed by a token budget (little padding);
  * training resumes from the last checkpoint after a crash / reboot.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import torch

from .model import add_lora, compute_dtype, device, load_base_model


def make_batches(lengths: list[int], max_tokens: int, max_bs: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    # sort by length with a little noise so batches differ between epochs
    order = sorted(range(len(lengths)), key=lambda i: lengths[i] + rng.random() * 8)
    batches, cur, cur_max = [], [], 0
    for i in order:
        new_max = max(cur_max, lengths[i])
        if cur and (new_max * (len(cur) + 1) > max_tokens or len(cur) >= max_bs):
            batches.append(cur)
            cur, new_max = [], lengths[i]
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def plan_steps(n_examples_per_batch: list[int], per_step: int) -> list[list[int]]:
    """Group micro-batch indices into optimizer steps of ~``per_step`` examples."""
    steps, cur, n = [], [], 0
    for bi, k in enumerate(n_examples_per_batch):
        cur.append(bi)
        n += k
        if n >= per_step:
            steps.append(cur)
            cur, n = [], 0
    if cur:
        steps.append(cur)
    return steps


def collate(examples: list[dict], pad_id: int):
    """Left-pad prompt+answer; answers therefore sit at the end of every row."""
    seqs = [e["prompt_ids"] + e["answer_ids"] for e in examples]
    L = max(map(len, seqs))
    K = max(len(e["answer_ids"]) for e in examples) + 1   # positions whose logits we need
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.full((len(seqs), K - 1), -100, dtype=torch.long)
    for r, (s, e) in enumerate(zip(seqs, examples)):
        ids[r, L - len(s):] = torch.tensor(s)
        att[r, L - len(s):] = 1
        a = len(e["answer_ids"])
        lab[r, K - 1 - a:] = torch.tensor(e["answer_ids"])
    pos = (att.cumsum(1) - 1).clamp(min=0)
    return ids, att, pos, lab, K


def _loss_sum(model, batch, pad_id, dev):
    ids, att, pos, lab, K = collate(batch, pad_id)
    ids, att, pos, lab = ids.to(dev), att.to(dev), pos.to(dev), lab.to(dev)
    with torch.autocast(device_type=dev.type, dtype=compute_dtype(), enabled=dev.type == "cuda"):
        out = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=K,
                    use_cache=False)
    logits = out.logits[:, :-1].float()                     # predicts tokens of lab
    tok_loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), lab.reshape(-1), ignore_index=-100,
        reduction="none").view(lab.shape)
    mask = (lab != -100).float()
    per_ex = (tok_loss * mask).sum(1) / mask.sum(1).clamp(min=1)
    return per_ex.sum()


def _forward_backward(model, batch, pad_id, dev, scale):
    """Forward+backward; on CUDA OOM split the micro-batch in halves and retry."""
    try:
        loss = _loss_sum(model, batch, pad_id, dev)
        (loss * scale).backward()
        return loss.item()
    except torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
    # outside the except block, so the failed attempt's tensors are already released
    torch.cuda.empty_cache()
    h = len(batch) // 2
    print(f"  OOM on micro-batch of {len(batch)}, splitting", flush=True)
    return (_forward_backward(model, batch[:h], pad_id, dev, scale)
            + _forward_backward(model, batch[h:], pad_id, dev, scale))


def lr_lambda(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def train(cfg, examples: list[dict], out_dir: str, tok, max_steps: int | None = None) -> None:
    """Train LoRA on ``examples``; writes ``out_dir/epoch_{k}`` adapters and ``out_dir/final``."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final" / "adapter_config.json").exists():
        print(f"[train] {out}/final exists, skipping", flush=True)
        return
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    dev = device()
    pad_id = tok.pad_token_id

    model = load_base_model(cfg, for_training=True)
    model = add_lora(model, cfg)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay,
                            betas=(0.9, 0.999), fused=dev.type == "cuda")

    lengths = [len(e["prompt_ids"]) + len(e["answer_ids"]) for e in examples]
    epochs_plan = []  # list of (epoch, batches, steps)
    for ep in range(cfg.epochs):
        batches = make_batches(lengths, cfg.max_batch_tokens, cfg.max_batch_size, cfg.seed + ep)
        steps = plan_steps([len(b) for b in batches], cfg.examples_per_step)
        epochs_plan.append((ep, batches, steps))
    total_steps = sum(len(s) for _, _, s in epochs_plan)
    if max_steps:
        total_steps = min(total_steps, max_steps)
    warmup = int(cfg.warmup_ratio * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, total_steps, warmup))

    # ---- resume
    ckpt_path = out / "checkpoint.pt"
    gstep = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, ck["lora"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gstep = ck["gstep"]
        print(f"[train] resumed from step {gstep}/{total_steps}", flush=True)

    def save_ckpt():
        tmp = out / "checkpoint.pt.tmp"
        torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "gstep": gstep}, tmp)
        os.replace(tmp, ckpt_path)

    print(f"[train] {len(examples)} examples, {cfg.epochs} epochs, {total_steps} optimizer steps",
          flush=True)
    t0, tok_seen, loss_acc, n_acc = time.time(), 0, 0.0, 0
    done_steps, start_step = 0, gstep
    for ep, batches, steps in epochs_plan:
        for step_batches in steps:
            if done_steps >= total_steps:
                break
            if done_steps < gstep:          # already done before the restart
                done_steps += 1
                continue
            n_ex = sum(len(batches[b]) for b in step_batches)
            for b in step_batches:
                batch = [examples[i] for i in batches[b]]
                loss_acc += _forward_backward(model, batch, pad_id, dev, 1.0 / n_ex)
                n_acc += len(batch)
                tok_seen += sum(lengths[i] for i in batches[b])
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(gnorm):
                print(f"  WARNING: non-finite grad norm at step {gstep + 1}, step skipped",
                      flush=True)
                opt.zero_grad(set_to_none=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            gstep += 1
            done_steps += 1
            if gstep % 20 == 0 or gstep == total_steps:
                el = time.time() - t0
                rate = tok_seen / max(el, 1e-6)
                eta = (total_steps - gstep) * el / max(1, gstep - start_step)
                mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0
                print(f"[train] ep {ep + 1} step {gstep}/{total_steps} loss {loss_acc / max(n_acc, 1):.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {rate:.0f} tok/s peak {mem:.1f}GB "
                      f"elapsed {el / 60:.1f}m eta {eta / 60:.1f}m", flush=True)
                loss_acc, n_acc = 0.0, 0
            if gstep % cfg.save_every_steps == 0:
                save_ckpt()
        if max_steps and done_steps >= total_steps:
            break                       # debugging run: stop early, no epoch adapters
        ep_dir = out / f"epoch_{ep + 1}"
        if not (ep_dir / "adapter_config.json").exists():
            model.save_pretrained(ep_dir)
            save_ckpt()
            print(f"[train] saved {ep_dir}", flush=True)
    model.save_pretrained(out / "final")
    (out / "final" / "train_config.json").write_text(cfg.to_json(), encoding="utf-8")
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"[train] done in {(time.time() - t0) / 60:.1f} min", flush=True)
    del model, opt, sched, params     # the caller runs free_gpu()
