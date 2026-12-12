"""Prompt construction.

The *instruction language* (template text, field labels) is varied independently
of the *content language* (context, question, options). This is the crossed
design of Proposition 4. Option letters are A/B/C in every language so that the
response format is held constant.

Two further manipulations:
  * permutations -- cyclic shifts of answer order, to neutralise positional
    preferences (supports Assumption 1, symmetric non-comprehension);
  * noise -- controlled degradation of the context only, used to lower
    comprehension in a known direction (test of Proposition 6).
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import yaml

from .data import Item

LETTERS = ["A", "B", "C"]
NO_SPACE_LANGS = {"zh", "ja", "th"}  # character-level degradation for scripts without spaces


def load_templates(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        t = yaml.safe_load(f)["templates"]
    for lang, spec in t.items():
        for key in ("instruction", "context_label", "question_label", "answer_label"):
            if key not in spec:
                raise ValueError(f"template '{lang}' missing '{key}'")
    return t


def permutation(shift: int) -> list[int]:
    """presented position j shows original option perm[j]."""
    return [(j + shift) % 3 for j in range(3)]


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def degrade(text: str, p: float, lang: str, key: str) -> str:
    """Drop each word (or character, for scripts without spaces) with probability p.
    Deterministic given `key`. Applied to the context only, so the question and
    the answer options remain intact and symmetric between the two people."""
    if p <= 0:
        return text
    if p >= 1:
        return ""  # context removed entirely: comprehension is zero by construction
    rng = random.Random(_seed(key, p))
    if lang in NO_SPACE_LANGS:
        kept = [ch for ch in text if ch.isspace() or rng.random() >= p]
        return "".join(kept)
    words = text.split()
    kept = [w for w in words if rng.random() >= p]
    return " ".join(kept) if kept else (words[0] if words else text)


@dataclass
class PromptRecord:
    item: Item
    instr_lang: str
    shift: int
    noise: float
    text: str
    perm: list

    @property
    def key(self) -> str:
        return f"{self.item.uid}|{self.instr_lang}|{self.shift}|{self.noise}"


def build_prompt(item: Item, tpl: dict, instr_lang: str, shift: int = 0, noise: float = 0.0) -> PromptRecord:
    perm = permutation(shift)
    context = degrade(item.context, noise, item.lang, item.uid)
    opts = "\n".join(f"{LETTERS[j]}. {item.options[perm[j]]}" for j in range(3))
    text = (f"{tpl['instruction']}\n\n"
            f"{tpl['context_label']}: {context}\n"
            f"{tpl['question_label']}: {item.question}\n"
            f"{opts}\n"
            f"{tpl['answer_label']}:")
    return PromptRecord(item=item, instr_lang=instr_lang, shift=shift, noise=noise, text=text, perm=perm)
