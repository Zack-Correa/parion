"""Small, deterministic calibration suite for generative candidates."""
from __future__ import annotations

import json

from .evaluation import EvaluationCase, EvaluationSuite, Grade


CASES = (
    EvaluationCase("patch-replace", "implementation",
                   'Return only a JSON Patch replacing /limit with the number 12. Use replace.',
                   '[{"op":"replace","path":"/limit","value":12}]'),
    EvaluationCase("patch-append", "implementation",
                   'Return only a JSON Patch appending the string "blue" to /colors. Use add.',
                   '[{"op":"add","path":"/colors/-","value":"blue"}]'),
    EvaluationCase("weighted-rate", "analysis",
                   "A worker makes 8 parts per hour for 2 hours and 14 per hour for 4 hours. "
                   "Return the overall average hourly rate as a number.", "12"),
    EvaluationCase("percent-change", "analysis",
                   "A price of 200 rises by 20% and then falls by 25%. Return the final price as a number.", "180"),
    EvaluationCase("ideas-studio", "brainstorm",
                   "Suggest three distinct two-word names for an art studio. Each must end in Studio. "
                   "Return one name per line without bullets or numbering.", "studio"),
    EvaluationCase("ideas-garden", "brainstorm",
                   "Suggest three distinct two-word names for a community garden. Each must end in Garden. "
                   "Return one name per line without bullets or numbering.", "garden"),
    EvaluationCase("json-record", "general",
                   'Source: order AB-004, 3 items. Return only a JSON object with keys id (string) and items (integer).',
                   '{"id":"AB-004","items":3}'),
    EvaluationCase("json-flags", "general",
                   'Source: archived is false, tags are empty. Return only a JSON object with keys archived and tags.',
                   '{"archived":false,"tags":[]}'),
)


def starter_suite():
    return EvaluationSuite("parion/starter", "1", CASES, "local-checks", "1"), grade


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def grade(case, text):
    if case.task == "brainstorm":
        lines = [line.split() for line in text.strip().casefold().splitlines()]
        names = {words[0] for words in lines if len(words) == 2
                 and words[0].isalpha() and words[1] == case.reference}
        score = len(names) / 3 if len(lines) == 3 else 0
    else:
        try:
            actual = json.loads(text, object_pairs_hook=_unique_keys)
            expected = json.loads(case.reference)
            if case.task == "analysis":
                score = type(actual) in (int, float) and actual == expected
            else:
                # Canonical JSON preserves distinctions such as false vs. 0.
                score = json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
        except (ValueError, RecursionError):
            score = 0
    return Grade(float(score), cost_microusd=0)
