"""Cold-start maintenance decisions using host prices and paired functional outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json

from .knowledge import _read
from .profiles import Task, integer, number
from .routing import _cost, _eligible

_DIGEST = "cad7062747833e0eefd69580c094bfa620eaa75be1dc4ed138ca3df275e04f17"
_METHOD = {"requested_model": "gpt-5.6-luna", "effort_key": "reasoning.effort",
           "output_limit_including_reasoning": 1600}
_TIME_VALUE = {"savings": 0, "balanced": 200, "speed": 1000}
_KINDS = {"maintenance_repair": "repair", "regression_fixture": "regression"}


@dataclass(frozen=True)
class UtilityPreferences:
    """Explicit consent to transfer requested-model evidence to the host's declared workload.

    Monetary values are micro-USD. Time values are micro-USD per second.
    Risk limits concern the paired functional validator in the training population.
    """
    preference: str = "balanced"
    max_net_loss: float = 0.02
    max_individual_loss: float = 0.06
    max_extra_microusd: int = 0
    time_value_microusd_per_second: int | None = None
    cache_write_price: int | None = None

    def __post_init__(self):
        if self.preference not in _TIME_VALUE:
            raise ValueError("choose savings, balanced or speed")
        for value in (self.max_net_loss, self.max_individual_loss):
            number(value, "quality risk tolerance", 1)
        integer(self.max_extra_microusd, "maximum expected premium")
        for value in (self.time_value_microusd_per_second, self.cache_write_price):
            if value is not None:
                integer(value, "tariff or value of time")

    @property
    def time_value(self):
        if self.preference == "savings":
            return 0
        if self.time_value_microusd_per_second is not None:
            return self.time_value_microusd_per_second
        return _TIME_VALUE[self.preference]


@lru_cache(maxsize=1)
def _resource():
    model = json.loads(_read("utility-v1.json", _DIGEST))
    if model["schema"] != 1:
        raise ValueError("unsupported utility model")
    return model["panels"]


def _cohort(kind, request, language):
    if (request.required or request.output_contract or request.cache_read_tokens or request.reference or
            request.routing_context or request.task not in (None, Task.IMPLEMENTATION) or
            request.max_output_tokens != 1600 or not request.prompt.strip()):
        return None
    if kind == "software_maintenance":
        prompt = request.prompt.lstrip().lower()
        if prompt.startswith("maintenance ticket:") and "\ncurrent implementation:" in prompt:
            key = "repair"
        elif prompt.startswith("write the expected-value portion of a regression fixture") and "\nfixture inputs:" in prompt:
            key = "regression"
        else:
            return None
    else:
        key = _KINDS.get(kind)
    if not key:
        return None
    if language is None and key == "repair":
        # A declared deliverable is available before inference. Ignore mentions inside
        # specifications and source code, which can name unrelated languages.
        instruction = request.prompt.rstrip().rsplit("\n", 1)[-1].lower()
        for marker, name in (("only the complete corrected javascript defining", "JavaScript"),
                             ("only the complete corrected python 3 module", "Python"),
                             ("only the complete corrected one read-only sqlite select", "SQLite"),
                             ("only the complete corrected one xpath 1.0 expression", "XPath"),
                             ("the corrected javascript function.", "JavaScript")):
            if instruction.startswith("return " + marker):
                language = name
                break
    if isinstance(language, str):
        language = {"python": "Python", "javascript": "JavaScript", "sqlite": "SQLite",
                    "xpath": "XPath"}.get(language.casefold(), language)
    return key if language is None else key + "/" + language


def _price(row, profile, prefs):
    rates = (profile.input_price, profile.cache_read_price, prefs.cache_write_price, profile.output_price)
    if any(count and rate is None for count, rate in zip(row["mean_tokens"], rates)):
        return None
    return sum(count * (rate or 0) for count, rate in zip(row["mean_tokens"], rates)) / 1_000_000


def _choose(rows, profiles, prefs):
    """Gate paired risk and premium, discard dominated options, maximize absolute utility."""
    reference = rows["high"]
    baseline = _price(reference, profiles["high"], prefs)
    if baseline is None:
        return "high", "incomplete_tariff"
    premium = 0 if prefs.preference == "savings" else prefs.max_extra_microusd
    points = {}
    for arm, profile in profiles.items():
        row = rows[arm]
        price = _price(row, profile, prefs)
        if (price is None or row["loss_upper"] > prefs.max_net_loss or
                row["gross_upper"] > prefs.max_individual_loss or price > baseline + premium):
            continue
        points[arm] = (1-row["ok"], price, row["seconds"])
    def dominates(left, right):
        return left != right and all(x <= y for x,y in zip(left,right))
    frontier = [a for a,p in points.items() if not any(dominates(q,p) for q in points.values())]
    def disutility(arm):
        failure, price, seconds = points[arm]
        return price + prefs.time_value * seconds + 5000 * failure
    winner = min(frontier, key=lambda a:(disutility(a), a!="high", a))
    # An alternative must pay for a one-millisecond planning allowance and a small
    # absolute margin. Keep the reference in the comparison even when dominated.
    if winner == "high" or disutility("high")-disutility(winner) <= 20 + .001*prefs.time_value:
        return "high", "reference_under_utility_contract"
    return winner, "pretrained_utility:" + prefs.preference


def select_pretrained(optimizer, request, language, ceiling):
    cohort = _cohort(optimizer.workload_kind, request, language)
    profiles = optimizer._utility_profiles
    if not cohort or profiles.get("high") is not optimizer.reference:
        return None
    try:
        panel = _resource().get(cohort)
    except (ValueError, KeyError, OSError):
        return None
    if panel is None:
        return None
    eligible = {"high": profiles["high"]}
    for arm, profile in profiles.items():
        if arm == "high" or not _eligible(profile, request):
            continue
        bound = _cost(profile, request.input_tokens, request.max_output_tokens, upper_bound=True)
        if ceiling is None or (bound is not None and bound <= ceiling):
            eligible[arm] = profile
    arm, reason = _choose(panel["arms"], eligible, optimizer.pretrained)
    return eligible[arm].id, reason
