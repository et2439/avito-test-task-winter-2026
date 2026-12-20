"""Reading the CSVs and turning a chat into a prompt for the LLM."""
from __future__ import annotations

import json

import pandas as pd

NONE = "NONE"
BUYER, SELLER = "Покупатель", "Продавец"
VERTICAL_RU = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость",
               "Services": "услуги"}

# Deliberately short: the rules are learned from 20k labelled chats, and a long instruction is
# paid for in every one of them (the first version took ~40% of all training tokens).
SYSTEM_PROMPT = ("Выпиши дословно максимальную цену, которую сам предложил или готов заплатить "
                 "покупатель. Если её нет, ответь NONE.")


def read_csv(path) -> pd.DataFrame:
    # dtype=str keeps chat ids like "007" intact; keep_default_na keeps "NONE"/"NA" as text
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def parse_payload(payload: str) -> list[dict]:
    return json.loads(payload)


def _clip(text: str, cap: int) -> str:
    return text if len(text) <= cap else text[:cap] + "…"


def _render(vertical: str, lines: list[str]) -> str:
    head = f"Категория: {VERTICAL_RU.get(vertical, vertical)}\nДиалог:\n"
    return head + "\n".join(lines)


def dialog_text(vertical: str, msgs: list[dict], tok, max_tokens: int,
                cap_seller: int, cap_buyer: int) -> str:
    """Render a chat, shrinking it until it fits ``max_tokens`` tokens.

    Shrinking order (only ~0.5% of chats get past step 1):
      1. clip very long messages (seller ads/templates first),
      2. clip seller messages harder,
      3. drop seller messages, longest first,
      4. drop buyer messages from the middle of the chat.
    """
    items = [(bool(m["side"]), str(m.get("text", ""))) for m in msgs]

    def lines_of(items_, cs, cb):
        return [f"{SELLER if s else BUYER}: {_clip(t, cs if s else cb)}" for s, t in items_]

    def n_tok(text):
        return len(tok(text, add_special_tokens=False)["input_ids"])

    text = _render(vertical, lines_of(items, cap_seller, cap_buyer))
    if n_tok(text) <= max_tokens:
        return text
    text = _render(vertical, lines_of(items, 120, cap_buyer))
    if n_tok(text) <= max_tokens:
        return text
    # drop seller messages, longest first
    keep = list(range(len(items)))
    sellers = sorted((i for i in keep if items[i][0]), key=lambda i: -len(items[i][1]))
    for i in sellers:
        keep.remove(i)
        text = _render(vertical, lines_of([items[j] for j in keep], 120, cap_buyer))
        if n_tok(text) <= max_tokens:
            return text
    # drop buyer messages from the middle
    while len(keep) > 2:
        keep.pop(len(keep) // 2)
        text = _render(vertical, lines_of([items[j] for j in keep], 120, cap_buyer))
        if n_tok(text) <= max_tokens:
            return text
    return text


def build_prompt_ids(tok, vertical: str, payload: str, cfg) -> list[int]:
    user = dialog_text(vertical, parse_payload(payload), tok, cfg.max_prompt_tokens,
                       cfg.cap_seller_chars, cfg.cap_buyer_chars)
    if hasattr(tok, "chat_ids"):       # tokenizer with its own template (YandexGPT)
        return tok.chat_ids(SYSTEM_PROMPT, user)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]
    # enable_thinking=False: hybrid Qwen3 templates then emit an empty <think></think> block,
    # identical at train and inference time; non-hybrid templates ignore the flag.
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def end_token_id(tok) -> int:
    if hasattr(tok, "chat_ids"):
        return tok.eos_token_id
    tid = tok.convert_tokens_to_ids("<|im_end|>")
    if tid is None or tid == tok.unk_token_id:
        tid = tok.eos_token_id
    return tid


def encode_df(df: pd.DataFrame, tok, cfg, with_target: bool) -> list[dict]:
    """Tokenise every chat. Returns dicts with prompt ids and (optionally) answer ids."""
    eos = end_token_id(tok)
    out = []
    for r in df.itertuples(index=False):
        ex = {"chat_id": r.chat_id, "vertical": r.vertical, "buyer": buyer_text(r.payload),
              "prompt_ids": build_prompt_ids(tok, r.vertical, r.payload, cfg)}
        if with_target:
            ex["answer_ids"] = tok(r.target, add_special_tokens=False)["input_ids"] + [eos]
        out.append(ex)
    return out


def buyer_text(payload: str) -> str:
    return "\n".join(str(m.get("text", "")) for m in parse_payload(payload) if not m["side"])
