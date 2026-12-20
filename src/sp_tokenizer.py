"""YandexGPT-5-Lite tokenizer on top of raw sentencepiece.

transformers 5 cannot load this model's tokenizer.model, and Yandex itself recommends plain
sentencepiece. The raw model reproduces every message and every target of the task exactly.
Only the methods used by this project are implemented.
"""
from __future__ import annotations


class YandexTokenizer:
    bos_token_id, eos_token_id, sep_token_id = 1, 2, 4
    unk_token_id = 0
    pad_token_id = 2               # padding is always masked out, so EOS can serve as PAD

    def __init__(self, model_file: str):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=model_file)
        assert self.sp.id_to_piece(self.sep_token_id) == "[SEP]"
        # Answers that start with a digit are tokenised as "▁", "5", ...: this bare word-start
        # piece decodes to an empty string but is a legal first token of a price.
        self.bare_space_id = self.sp.piece_to_id("▁")

    @classmethod
    def from_pretrained(cls, name: str) -> "YandexTokenizer":
        from pathlib import Path
        local = Path(name) / "tokenizer.model"
        if local.exists():
            return cls(str(local))
        from huggingface_hub import hf_hub_download
        return cls(hf_hub_download(name, "tokenizer.model"))

    def __len__(self):
        return self.sp.get_piece_size()

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        ids = self.sp.encode(text)
        return {"input_ids": [self.bos_token_id] + ids if add_special_tokens else ids}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        special = (self.bos_token_id, self.eos_token_id) if skip_special_tokens else ()
        return self.sp.decode([int(i) for i in ids if int(i) not in special])

    def chat_ids(self, system: str, user: str) -> list[int]:
        """The model's own one-turn template. It has no system role, and the model card says
        every turn is tokenised separately."""
        return ([self.bos_token_id] + self.sp.encode(f"Пользователь: {system}\n{user}\n\n")
                + self.sp.encode("Ассистент:") + [self.sep_token_id])
