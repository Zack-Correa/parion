"""Local request requirements used for retrieval. No embeddings leave the host."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .profiles import _normalize

# Dimensions describe work, not destinations. A request can activate many axes.
_VOCAB = {
    "construction": r"implement\w*|refactor\w*|patch\w*|repair\w*|fix|bug|function|module|coding|codigo|implemente|corrig\w*",
    "reasoning": r"why|explain|analy[sz]\w*|investigat\w*|debug\w*|diagnos\w*|cause|compare|review|tradeoffs?|risks?|analise|causa",
    "planning": r"architect\w*|plan\w*|design|schedule|sequence|strateg\w*|dependencies|constraints?|requirements?|prerequisites?|order|capacity|prioriti\w*",
    "quantitative": r"optimi[sz]\w*|minimum|maximum|calculat\w*|sum|count|costs?|capacity|mathemat\w*|algorithm\w*|distance|numerical|quant\w*",
    "precision": r"exact\w*|json|schema|validat\w*|assert\w*|tests?|regression|verify|check|preserve|strict|identical|constraint\w*",
    "synthesis": r"summari[sz]\w*|document\w*|draft|explain|rewrite|brainstorm|suggest|ideas?|readme|describe|notes|summar\w*|resum\w*",
    "dependency": r"across|multi\w*|upstream|downstream|concurren\w*|race|transaction\w*|rollback|migrat\w*|interact\w*|handoff|dependencies",
}
_PATTERNS = [re.compile(r"\b(?:" + pattern + r")\b") for pattern in _VOCAB.values()]
_LANG = re.compile(r"\b(javascript|python|sqlite|xpath)\b")


@dataclass(frozen=True)
class Requirements:
    vector: tuple[float, ...]
    language: str | None
    axes: tuple[str, ...]


def represent(prompt: str, *, turns=1, tools=False, structured=False) -> Requirements:
    # Inspect both ends of long inputs for instructions. Only classification is bounded.
    text = _normalize(prompt if len(prompt) <= 16384 else prompt[:8192] + "\n" + prompt[-8192:])
    levels = [min(1.0, len(set(p.findall(text))) / 2) for p in _PATTERNS]
    if structured:
        levels[4] = 1.0
    if re.search(r"(?m)^\s*(?:def |class |function |SELECT |const |import )", text, re.I):
        levels[0] = max(0.5, levels[0])
    langs = set(_LANG.findall(text))
    vector = (*levels, min(1.0, math.log1p(len(prompt)) / 10), float(turns > 1), float(tools))
    return Requirements(
        vector,
        next(iter(langs)) if len(langs) == 1 else None,
        tuple(k for k, v in zip(_VOCAB, levels) if v),
    )


def distance(left, right):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)) / len(left))
