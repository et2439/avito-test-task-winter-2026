"""Hyper-parameter presets.

A preset is picked by name on the command line (``--preset``); any field can be
overridden with ``--set key=value``.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field


@dataclass
class Config:
    # model
    model_name: str = "t-tech/T-lite-it-2.1"
    load_in_4bit: bool = True          # QLoRA (nf4) vs plain bf16 LoRA
    # prompt / truncation
    max_prompt_tokens: int = 1024      # dialog budget (tokens), 99.5% of chats fit untouched
    cap_seller_chars: int = 400        # long seller messages (ads, templates) are clipped
    cap_buyer_chars: int = 1000
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    # optimisation
    epochs: int = 2
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    examples_per_step: int = 16        # effective batch size (examples)
    max_batch_tokens: int = 4096       # padded tokens per micro-batch
    max_batch_size: int = 32
    grad_checkpointing: bool = True
    save_every_steps: int = 200        # resumable checkpoint frequency (optimizer steps)
    seed: int = 42
    # inference
    infer_batch_tokens: int = 12288
    infer_max_batch_size: int = 64
    max_new_tokens: int = 24
    constrain_to_buyer: bool = True    # decode only text that occurs in the buyer's messages
    # pipeline
    full_retrain: bool = True          # stage 3: retrain on train+val for the final answer

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False, indent=2)


PRESETS: dict[str, dict] = {
    # T-lite presets keep constrain_to_buyer=False: that is how the 0.910 val run was made.
    # RTX 5070 Ti 16 GB: 8B Russian-adapted Qwen3 (T-Bank), QLoRA
    "5070ti": dict(model_name="t-tech/T-lite-it-2.1", load_in_4bit=True,
                   max_batch_tokens=4096, infer_batch_tokens=12288,
                   constrain_to_buyer=False),
    # RTX 3060 12 GB: same 8B model, smaller batches; one epoch because the card is ~3x slower
    "3060": dict(model_name="t-tech/T-lite-it-2.1", load_in_4bit=True, epochs=1,
                 max_batch_tokens=2048, max_batch_size=16,
                 infer_batch_tokens=6144, infer_max_batch_size=32, constrain_to_buyer=False),
    # YandexGPT-5-Lite 8B, trained on Russian from scratch, same sizes as above.
    # "yandex" on the command line picks one of these two by GPU memory.
    "5070ti-yandex": dict(model_name="yandex/YandexGPT-5-Lite-8B-instruct", load_in_4bit=True,
                          max_batch_tokens=4096, infer_batch_tokens=12288),
    # 12B / 14B, only for 16 GB: smaller batches
    "5070ti-nemo": dict(model_name="Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24",
                        load_in_4bit=True, max_batch_tokens=3072, infer_batch_tokens=8192,
                        infer_max_batch_size=48),
    "5070ti-qwen14b": dict(model_name="Qwen/Qwen3-14B", load_in_4bit=True,
                           max_batch_tokens=2048, infer_batch_tokens=6144,
                           infer_max_batch_size=32),
    "3060-yandex": dict(model_name="yandex/YandexGPT-5-Lite-8B-instruct", load_in_4bit=True,
                        epochs=1, max_batch_tokens=2048, max_batch_size=16,
                        infer_batch_tokens=6144, infer_max_batch_size=32),
    # RTX 4060 8 GB: 4B Russian-adapted Qwen3, QLoRA
    "4060": dict(model_name="RefalMachine/RuadaptQwen3-4B-Instruct", load_in_4bit=True,
                 max_batch_tokens=2048, max_batch_size=16,
                 infer_batch_tokens=6144, infer_max_batch_size=32),
    # 4B in bf16 on a 16 GB card (faster than QLoRA, no bitsandbytes)
    "5070ti-4b": dict(model_name="RefalMachine/RuadaptQwen3-4B-Instruct", load_in_4bit=False,
                      max_batch_tokens=3072, infer_batch_tokens=12288),
    # CPU smoke test of the whole pipeline (tiny model, a few steps)
    "smoke": dict(model_name="Qwen/Qwen3-0.6B", load_in_4bit=False, epochs=1,
                  max_batch_tokens=1024, max_batch_size=8, examples_per_step=4,
                  save_every_steps=2, infer_batch_tokens=2048, infer_max_batch_size=8,
                  max_new_tokens=8, max_prompt_tokens=384),
}


def auto_preset() -> str:
    """Pick a preset by the amount of GPU memory."""
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible. Run `python -m src.check_env`, or pass a preset.")
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return "5070ti" if gb > 14.5 else "3060" if gb > 11 else "4060"


def _parse_value(old, raw: str):
    if isinstance(old, bool):
        return raw.lower() in ("1", "true", "yes", "y")
    if isinstance(old, int):
        return int(raw)
    if isinstance(old, float):
        return float(raw)
    if isinstance(old, list):
        return [x for x in raw.split(",") if x]
    return raw


def make_config(preset: str, overrides: list[str] | None = None) -> Config:
    if preset not in PRESETS:
        raise SystemExit(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    cfg = Config(**PRESETS[preset])
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not hasattr(cfg, key):
            raise SystemExit(f"unknown config key {key!r}")
        setattr(cfg, key, _parse_value(getattr(cfg, key), raw))
    return cfg
