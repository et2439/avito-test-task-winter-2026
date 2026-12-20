"""Loading the base model / tokenizer, attaching LoRA."""
from __future__ import annotations

import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def compute_dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def free_gpu() -> None:
    """Really release a deleted model: peft/accelerate wrappers hold reference cycles."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"[gpu] {torch.cuda.memory_allocated() / 2**30:.2f} GB still allocated", flush=True)


def load_tokenizer(name: str):
    if "yandexgpt-5-lite" in name.lower():
        from .sp_tokenizer import YandexTokenizer
        return YandexTokenizer.from_pretrained(name)
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(cfg, for_training: bool):
    kwargs = dict(dtype=compute_dtype(), attn_implementation="sdpa")
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
        if cfg.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
    model.config.use_cache = not for_training
    gen = model.generation_config
    gen.do_sample, gen.temperature, gen.top_p, gen.top_k = False, None, None, None
    if for_training and cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def add_lora(model, cfg):
    from peft import LoraConfig, get_peft_model
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=list(cfg.lora_targets), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    return model


def load_for_inference(cfg, adapter_dir: str):
    from peft import PeftModel
    model = load_base_model(cfg, for_training=False)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model
