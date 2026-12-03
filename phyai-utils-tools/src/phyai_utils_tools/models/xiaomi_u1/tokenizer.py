"""Local Xiaomi-Robotics-U1 tokenizer, adapted from Xiaomi Robotics and BAAI."""

from __future__ import annotations

import base64
import re
import unicodedata
from pathlib import Path

import tiktoken

BOS = "<|extra_203|>"
BSS = "<|extra_100|>"
BSS_ID = 151746
ESS_ID = 151747
EOL_ID = 151846
EOS_ID = 151850
IMG_ID = 151851
BOI_ID = 151852
EOI_ID = 151853
VISUAL_OFFSET = 151854
VISUAL_VOCAB_SIZE = 131072
SPECIAL_TOKEN = re.compile(r"<\|[^|>]*\|>")
PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


class U1Tokenizer:
    def __init__(self, checkpoint_dir: str | Path) -> None:
        ranks = {}
        for line in (Path(checkpoint_dir) / "u1.tiktoken").read_bytes().splitlines():
            if line.strip():
                word, rank = line.split()
                ranks[base64.b64decode(word)] = int(rank)
        names = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            *(f"<|extra_{i}|>" for i in range(205)),
            "<|image token|>",
            "<|image start|>",
            "<|image end|>",
            *(f"<|visual token {i:06d}|>" for i in range(VISUAL_VOCAB_SIZE)),
        ]
        if len(ranks) != 151643:
            raise ValueError("Expected 151643 Xiaomi U1 text BPE ranks.")
        self.encoding = tiktoken.Encoding(
            "Xiaomi-Robotics-U1",
            pat_str=PATTERN,
            mergeable_ranks=ranks,
            special_tokens={name: i for i, name in enumerate(names, 151643)},
            explicit_n_vocab=VISUAL_OFFSET + VISUAL_VOCAB_SIZE,
        )
        if self.encode("0123456789*") != [*range(15, 25), 9]:
            raise ValueError("Unexpected image dimension tokens in U1 vocabulary.")

    def encode(self, text: str) -> list[int]:
        text = unicodedata.normalize("NFC", text)
        # Passing all 131k visual token names to tiktoken copies the set to Rust
        # on each call, even for a two-digit image dimension.
        return self.encoding.encode(
            text,
            allowed_special=set(SPECIAL_TOKEN.findall(text)),
            disallowed_special=(),
        )

    def decode(self, ids: list[int]) -> str:
        return self.encoding.decode(ids)
