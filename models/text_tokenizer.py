"""Simple word-level tokenizer for spoken-language text."""

from __future__ import annotations

from collections import Counter
from typing import List, Sequence


class WordTokenizer:
    PAD = "<pad>"
    UNK = "<unk>"
    SOS = "<sos>"
    EOS = "<eos>"

    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: list[str] = []

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.UNK]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def build_vocab(self, texts: Sequence[str]) -> None:
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(self._tokenize(text))

        special = [self.PAD, self.UNK, self.SOS, self.EOS]
        tokens = [token for token, freq in counts.items() if freq >= self.min_freq]
        tokens.sort()
        self.id_to_token = special + tokens
        self.token_to_id = {token: index for index, token in enumerate(self.id_to_token)}

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().strip().split()

    def encode(self, text: str, add_special: bool = False) -> List[int]:
        tokens = self._tokenize(text)
        if add_special:
            tokens = [self.SOS] + tokens + [self.EOS]
        return [self.token_to_id.get(token, self.unk_id) for token in tokens]

    def decode(self, ids: Sequence[int]) -> str:
        words = []
        for index in ids:
            if index < 0 or index >= len(self.id_to_token):
                continue
            token = self.id_to_token[index]
            if token in {self.PAD, self.SOS, self.EOS}:
                continue
            words.append(token)
        return " ".join(words)
