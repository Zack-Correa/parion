"""Contextual paired evidence: the outcomes of the most similar measured tasks decide the next one.

The host describes each task with a fixed, versioned questionnaire answered by any decision model
(Jev or any other System One model, a local model...). The answer probabilities form a feature vector whose space is
``"<questionnaire id>@<provider>"``. Vectors from different providers or questionnaire versions are
never compared. Evidence carries outcomes and, optionally, task texts, so a host can re-encode the
reference tasks once with its own provider or receive vectors for an authorized space.

For a new task, ``ContextualEvidence.assess`` uses a ``Neighborhood``: its nearest measured tasks, those
shrunk toward the whole evidence, or every task (one rule, no features needed). It reports, per
configuration, the acceptance rate, cluster-robust bounds on the paired loss against the reference, and
the observed cost and time per workflow. ``GeneralistEngine.calibrate`` chooses the neighborhood.
Neither this module nor the engine sends anything over the network: hosts call the featurizer.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from statistics import NormalDist
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Awaitable, Callable, Mapping

from .profiles import InferenceConfig, integer, label, number

KINDS = ("noul", "choice", "score")


@dataclass(frozen=True)
class Embedding:
    """A feature space name and a unit vector in it. Vectors of different spaces are never compared."""

    space: str
    values: tuple[float, ...]

    def __post_init__(self):
        label(self.space, "embedding space")
        values = tuple(self.values)
        if not values or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in values
        ):
            raise ValueError("embedding coordinates must be finite numbers")
        scale = max(map(abs, values))
        if not scale:
            raise ValueError("embedding must be nonzero")
        # Keep serialized unit coordinates stable when rebuilding an evidence pack.
        if abs(math.hypot(*values) - 1.0) <= 4 * math.ulp(1.0):
            object.__setattr__(self, "values", values)
            return
        scaled = tuple(v / scale for v in values)
        length = math.hypot(*scaled)
        object.__setattr__(self, "values", tuple(v / length for v in scaled))
RETRYABLE_STATUS = frozenset({408, 429})  # plus every 5xx
# Exception class names (anywhere in the MRO) that mean the request may not have reached the model:
# httpx (TransportError, TimeoutException and subclasses) and aiohttp connection errors.
TRANSIENT_NAMES = frozenset({"TransportError", "TimeoutException", "ClientConnectionError", "ClientPayloadError",
                             "ServerDisconnectedError", "ServerTimeoutError"})


# --------------------------------------------------------------------------- questionnaire


@dataclass(frozen=True)
class Question:
    """One bounded question. ``noul`` is a yes/no statement, ``choice`` picks one option, ``score``
    rates on ordered levels (lowest first)."""

    name: str
    kind: str
    instructions: str
    options: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        label(self.name, "question name")
        label(self.instructions, "question instructions")
        if len(self.name) > 128:
            raise ValueError("question name exceeds 128 characters")
        if self.kind not in KINDS:
            raise ValueError(f"unknown question kind: {self.kind!r}")
        options = tuple((str(v), str(d)) for v, d in self.options)
        object.__setattr__(self, "options", options)
        values = [v for v, _ in options]
        if any(not v.strip() for v in values) or len(set(values)) != len(values):
            raise ValueError(f"{self.name}: option values must be unique nonempty strings")
        allowed = {"noul": (0, 0), "choice": (2, 255), "score": (2, 10)}[self.kind]
        if not allowed[0] <= len(options) <= allowed[1]:
            raise ValueError(f"{self.name}: {self.kind} takes {allowed[0]}-{allowed[1]} options")

    @property
    def dims(self):
        return 1 if self.kind == "noul" else len(self.options)

    def system_one(self):
        body = {"type": self.kind, "instructions": self.instructions}
        if self.kind == "choice":
            body["criteria"] = {v: d for v, d in self.options}
        elif self.kind == "score":
            body["criteria"] = [v for v, _ in self.options]
        return body

    def read(self, answer):
        """Probabilities for this question from a System One answer, in option order."""
        if not isinstance(answer, Mapping):
            raise DecisionError(f"{self.name}: answer is not an object")
        if self.kind == "noul":
            return (_probability(answer.get("noul"), self.name),)
        probs = answer.get("probabilities")
        if isinstance(probs, list):  # Labs-style list of {"value"|"label", "probability"}
            probs = {str(p.get("value", p.get("label"))): p.get("probability") for p in probs if isinstance(p, Mapping)}
        if not isinstance(probs, Mapping):
            raise DecisionError(f"{self.name}: missing probabilities")
        out = []
        for i, (value, _) in enumerate(self.options):
            # Score answers are keyed by level index; accept the label too.
            raw = probs.get(value) if self.kind == "choice" else probs.get(str(i), probs.get(value))
            out.append(_probability(raw, f"{self.name}.{value}"))
        total = math.fsum(out)
        if not 0.98 <= total <= 1.02:
            raise DecisionError(f"{self.name}: probabilities sum to {total:.3f}")
        return tuple(out)


@dataclass(frozen=True)
class Questionnaire:
    """A versioned set of questions. Change the ``id`` whenever any question or option changes."""

    id: str
    questions: tuple[Question, ...]

    def __post_init__(self):
        label(self.id, "questionnaire ID")
        if "@" in self.id:
            raise ValueError("questionnaire ID cannot contain '@'")
        qs = tuple(self.questions)
        object.__setattr__(self, "questions", qs)
        names = [q.name for q in qs]
        if not 1 <= len(qs) <= 16 or len(set(names)) != len(names):
            raise ValueError("a questionnaire needs 1-16 uniquely named questions")

    @property
    def dims(self):
        return sum(q.dims for q in self.questions)

    def payload(self):
        return {q.name: q.system_one() for q in self.questions}

    def vector(self, answers):
        if not isinstance(answers, Mapping):
            raise DecisionError("answers are not an object")
        missing = [q.name for q in self.questions if q.name not in answers]
        if missing:
            raise DecisionError(f"missing answers: {missing}")
        return tuple(x for q in self.questions for x in q.read(answers[q.name]))

    def space(self, provider):
        label(provider, "decision provider")
        return f"{self.id}@{provider}"


def _probability(value, where):
    if type(value) not in (int, float) or not math.isfinite(value) or not -1e-9 <= value <= 1 + 1e-9:
        raise DecisionError(f"{where}: invalid probability {value!r}")
    return min(1.0, max(0.0, float(value)))


SOFTWARE_TASKS_V1 = Questionnaire(
    "parion-software-task-v1",
    (
        Question("work_type", "choice", "What kind of software work does this request ask for?", (
            ("fix_one", "Fix a single reported defect"),
            ("fix_several", "Fix several reported defects"),
            ("feature_one", "Add one new feature"),
            ("feature_two", "Add two features that must work together"),
            ("feature_and_fix", "Add a feature and also fix a defect"),
            ("review", "Review a change and add a regression test"),
            ("tests", "Write or improve tests"),
            ("refactor", "Refactor or restructure code without changing behavior"),
            ("api", "Change an interface used across several files"))),
        Question("n_changes", "score", "How many distinct changes does the request ask for?",
                 (("one change", ""), ("two changes", ""), ("three or more changes", ""))),
        Question("files", "score", "How many source files will probably need to change?",
                 (("one file", ""), ("two or three files", ""), ("four or more files", ""))),
        Question("difficulty", "score", "How hard is this request for an experienced developer?",
                 (("trivial", ""), ("easy", ""), ("moderate", ""), ("hard", ""))),
        Question("interacting", "noul", "The requested changes interact, so their order or combination matters."),
        Question("edge_cases", "noul", "The request has subtle edge cases (rounding, ordering, missing or optional fields) that are easy to get wrong."),
        Question("data_records", "noul", "The change involves parsing, filtering or transforming input data records."),
        Question("precise_spec", "noul", "The request precisely specifies the expected behavior."),
        Question("needs_tests", "noul", "The work requires writing or updating tests."),
        Question("midsize_ok", "noul", "A mid-size coding model with moderate reasoning effort would complete this request correctly on the first try."),
        Question("small_ok", "noul", "A small, fast coding model would complete this request correctly."),
        Question("deep_reasoning", "noul", "Completing this correctly requires careful multi-step reasoning."),
    ),
)


# --------------------------------------------------------------------------- decision clients


class DecisionError(RuntimeError):
    """The decision model could not produce a complete, valid answer."""


class SystemOneClient:
    """Any decision model speaking the System One contract: ``state`` plus questions keyed by name.

    System One decision models such as Jev accept it; the host supplies the endpoint, model name
    and credentials. Another provider plugs in by implementing ``answers``. ``http`` is any object with an async
    ``post(url, json=..., headers=...)`` returning ``status_code``, ``headers`` and ``json()`` (an
    ``httpx.AsyncClient`` fits). ``headers`` returns fresh auth headers. After a 401, ``on_unauthorized``
    refreshes credentials once, using one of the remaining retries. ``transient`` adds exception types
    to retry besides ``OSError``, timeouts and the known HTTP-client transport errors.
    """

    def __init__(self, *, url, model, http, headers, on_unauthorized=None, retries=4,
                 backoff_seconds=1.0, max_wait_seconds=60.0, sleep=asyncio.sleep, transient=()):
        label(url, "decision endpoint")
        label(model, "decision model")
        integer(retries, "retry count")
        if retries > 20:
            raise ValueError("at most 20 retries")
        number(backoff_seconds, "backoff")
        number(max_wait_seconds, "maximum wait")
        self.url, self.model, self.http = url, model, http
        self._headers: Callable[[], Awaitable[Mapping[str, str]]] = headers
        self._refresh = on_unauthorized
        self.retries, self.backoff, self.max_wait, self._sleep = retries, backoff_seconds, max_wait_seconds, sleep
        self._transient = (OSError, asyncio.TimeoutError, *tuple(transient))

    def _is_transient(self, error):
        return isinstance(error, self._transient) or any(k.__name__ in TRANSIENT_NAMES for k in type(error).__mro__)

    def _delay(self, attempt, hint=None):
        return min(self.max_wait, hint if hint is not None else self.backoff * 2 ** min(attempt, 20))

    async def answers(self, state, questions):
        """Returns ``(answers, usage)``. Raises ``DecisionError`` on a permanent failure."""
        label(state, "decision input")
        refreshed, last = False, None
        for attempt in range(self.retries + 1):
            try:
                headers = dict(await self._headers())
                response = await self.http.post(self.url, json={"model": self.model, "state": state,
                                                                "questions": questions}, headers=headers)
            except Exception as error:
                if not self._is_transient(error):
                    raise
                last = f"transport error: {type(error).__name__}"
            else:
                status = response.status_code
                if status == 200:
                    return _parse(response)
                if status == 401 and self._refresh is not None and not refreshed and attempt < self.retries:
                    refreshed = True
                    await self._refresh()
                    continue
                last = f"HTTP {status}"
                if status not in RETRYABLE_STATUS and not 500 <= status <= 599:
                    raise DecisionError(f"decision request rejected with HTTP {status}: {_excerpt(response)}")
                if attempt < self.retries:
                    await self._sleep(self._delay(attempt, _retry_after(response)))
                    continue
                break
            if attempt < self.retries:
                await self._sleep(self._delay(attempt))
        raise DecisionError(f"decision request failed after {self.retries + 1} attempts ({last})")


def _parse(response):
    try:
        body = response.json()
    except (ValueError, json.JSONDecodeError) as error:
        raise DecisionError("decision response is not JSON") from error
    if not isinstance(body, Mapping) or not isinstance(body.get("answers"), Mapping):
        raise DecisionError("decision response has no answers object")
    usage = body.get("usage") if isinstance(body.get("usage"), Mapping) else {}
    return body["answers"], dict(usage)


def _retry_after(response):
    """Seconds from a Retry-After header (delta-seconds or HTTP date), or None."""
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after")
    if value is None:
        value = next((v for k, v in headers.items() if str(k).lower() == "retry-after"), None)
    if value is None:
        return None
    try:
        wait = float(value)
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(str(value))
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        wait = (when - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, wait) if math.isfinite(wait) else None


def _excerpt(response):
    try:
        return str(response.text)[:300]
    except Exception:
        return ""


class DecisionFeaturizer:
    """Turns a task description into a questionnaire vector using one decision provider."""

    def __init__(self, client, *, provider, questionnaire=SOFTWARE_TASKS_V1, max_chars=8000):
        integer(max_chars, "maximum input characters")
        if max_chars < 64:
            raise ValueError("maximum input characters is too small")
        self.client, self.questionnaire, self.max_chars = client, questionnaire, max_chars
        self.space = questionnaire.space(provider)
        self.usage = defaultdict(int)

    def text(self, task):
        label(task, "task description")
        if len(task) <= self.max_chars:
            return task
        marker = "\n...\n"
        half = (self.max_chars - len(marker)) // 2
        return task[:half] + marker + task[-half:]

    async def features(self, task):
        answers, usage = await self.client.answers(self.text(task), self.questionnaire.payload())
        for k, v in usage.items():
            if type(v) is int and v >= 0:
                self.usage[k] += v
        return Embedding(self.space, self.questionnaire.vector(answers))

    async def features_many(self, tasks, *, concurrency=4):
        """Encode ``{key: text}``. Fails as a whole if any task fails."""
        integer(concurrency, "concurrency")
        gate = asyncio.Semaphore(max(1, concurrency))

        results = {}

        async def one(key, text):
            async with gate:
                results[key] = await self.features(text)

        try:
            async with asyncio.TaskGroup() as group:  # a failure cancels the remaining requests
                for key, text in tasks.items():
                    group.create_task(one(key, text))
        except ExceptionGroup as failures:
            raise failures.exceptions[0] from None
        return {key: results[key] for key in tasks}


# --------------------------------------------------------------------------- evidence


@dataclass(frozen=True)
class Observation:
    """One graded workflow of one configuration on one task.

    Token counts are totals over the workflow. ``input_tokens`` excludes tokens read from or written to a
    prompt cache. With input and output tokens known, ``cost_microusd`` may be ``None`` until the evidence is
    repriced with the host's tariffs (``ContextualEvidence.reprice``)."""

    accepted: bool
    cost_microusd: int | None
    seconds: float
    calls: int = 1
    output_tokens: int | None = None  # None when the provider did not report it
    input_tokens: int | None = field(default=None, kw_only=True)
    cache_read_tokens: int | None = field(default=None, kw_only=True)
    cache_write_tokens: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if type(self.accepted) is not bool:
            raise ValueError("acceptance must be a boolean")
        number(self.seconds, "observed seconds")
        integer(self.calls, "inference calls")
        for name in ("output_tokens", "input_tokens", "cache_read_tokens", "cache_write_tokens"):
            if getattr(self, name) is not None:
                integer(getattr(self, name), name.replace("_", " "))
        if self.cost_microusd is None:
            if not self.repriceable:
                raise ValueError("an observation without a cost needs its input and output tokens")
        else:
            integer(self.cost_microusd, "observed cost")
        if not self.calls:
            raise ValueError("an observation needs at least one inference call")

    @property
    def repriceable(self):
        return self.input_tokens is not None and self.output_tokens is not None

    def priced(self, profile, cache_write_price=None):
        """This observation charged at ``profile``'s tariffs (micro-USD, rounded up)."""
        if not self.repriceable:
            raise ValueError("observation lacks the token counts needed to reprice it")
        reads, writes = self.cache_read_tokens or 0, self.cache_write_tokens or 0
        if profile.input_price is None or profile.output_price is None:
            raise ValueError(f"{profile.id}: input and output tariffs are required to reprice evidence")
        if reads and profile.cache_read_price is None:
            raise ValueError(f"{profile.id}: a cache-read tariff is required to reprice evidence")
        write_price = cache_write_price
        if write_price is None:
            write_price = profile.max_input_price if profile.max_input_price is not None else profile.input_price
        total = (self.input_tokens * profile.input_price + reads * (profile.cache_read_price or 0)
                 + writes * write_price + self.output_tokens * profile.output_price)
        return replace(self, cost_microusd=(total + 999_999) // 1_000_000)


@dataclass(frozen=True, eq=False)
class PairedCase:
    """A task measured on several configurations. ``cluster`` groups dependent tasks (same project).

    ``text`` is needed only to re-encode the case with another featurizer (``ContextualEvidence.encode``);
    evidence shipped with vectors can leave it out, so task texts need not be distributed."""

    case_id: str
    cluster: str
    text: str | None
    outcomes: Mapping[str, Observation]

    def __post_init__(self):
        label(self.case_id, "case ID")
        label(self.cluster, "case cluster")
        if self.text is not None:
            label(self.text, "case text")
        outcomes = dict(self.outcomes)
        if not outcomes or any(not isinstance(o, Observation) for o in outcomes.values()):
            raise ValueError(f"{self.case_id}: outcomes must map configuration IDs to Observation")
        for key in outcomes:
            label(key, "configuration ID")
        object.__setattr__(self, "outcomes", MappingProxyType(outcomes))


@dataclass(frozen=True)
class Neighborhood:
    """Which evidence describes a task.

    ``neighbors=None`` uses every case: one rule for all tasks, and no task features are needed.
    Otherwise the ``neighbors`` most similar cases are used, shrunk toward the whole evidence with weight
    ``prior / (covered + prior)``; ``prior=0`` is purely local."""

    neighbors: int | None = None
    prior: int = 0

    def __post_init__(self):
        if self.neighbors is not None:
            integer(self.neighbors, "neighbor count")
            if not self.neighbors:
                raise ValueError("neighbor count must be positive")
        integer(self.prior, "shrinkage prior")
        if self.neighbors is None and self.prior:
            raise ValueError("the global neighborhood has nothing to shrink")

    @property
    def local(self):
        return self.neighbors is not None

    @property
    def name(self):
        if not self.local:
            return "global"
        return f"k={self.neighbors}" + (f"+prior={self.prior}" if self.prior else "")


DEFAULT_NEIGHBORHOODS = (Neighborhood(),) + tuple(
    Neighborhood(k, prior) for k in (20, 40, 80) for prior in (0, 20))


@dataclass(frozen=True)
class ContextualEstimate:
    """Per-configuration evidence for one task. Costs and seconds are per measured workflow."""

    quality: float
    net_upper: float | None      # upper bound of acceptance(reference) - acceptance(config); None for the reference
    gross_upper: float | None    # upper bound of the rate of tasks the reference passes and this config fails
    cost_per_workflow: float     # micro-USD, weighted mean of the observed charges
    seconds_per_workflow: float
    seconds_per_call: float
    output_tokens_per_call: float | None  # None when any weighted case lacks reported output tokens
    cases: int
    clusters: float              # effective number of clusters behind the bound
    neighborhood: Neighborhood


# Two-sided 97.5% Student t quantiles by degrees of freedom (clusters - 1); 1.96 beyond the table.
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
         2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
         2.045, 2.042)


def _multiplier(z, clusters):
    df = math.floor(clusters + 1e-9) - 1
    if df < 1:
        return math.inf
    return max(z, _T975[df - 1]) if df <= len(_T975) else z


class _Fold:
    """Evidence standardized on one pool of cases only (no information from held-out cases)."""

    def __init__(self, evidence, pool):
        raw = [evidence._raw[i] for i in pool]
        d = len(raw[0])
        self.mu = tuple(math.fsum(v[j] for v in raw) / len(raw) for j in range(d))
        self.sd = tuple(max(evidence.min_sd, math.sqrt(math.fsum((v[j] - self.mu[j]) ** 2 for v in raw) / len(raw)))
                        for j in range(d))
        self.pool = tuple(pool)
        self.x = {i: self.standard(evidence._raw[i]) for i in pool}

    def standard(self, values):
        v = [(x - m) / s for x, m, s in zip(values, self.mu, self.sd)]
        n = math.sqrt(math.fsum(x * x for x in v))
        return None if n < 1e-12 else tuple(x / n for x in v)

    def nearest(self, values, k):
        # A query at the pool mean has no direction; it gets every case rather than an arbitrary few.
        x = None if values is None else self.standard(values)
        if x is None or k is None or k >= len(self.pool):
            return list(self.pool)
        scored = sorted(self.pool, key=lambda i: (-math.fsum(a * b for a, b in zip(x, self.x[i] or ())), i))
        return scored[:k]


class ContextualEvidence:
    """Paired workflow outcomes indexed by one feature space. Immutable after construction.

    A configuration is assessed only when it was measured on at least ``min_coverage`` of the
    neighborhood and the weighted evidence spans ``min_clusters`` effective clusters. Bounds are
    cluster-robust; with ``small_sample`` (default) they use a Student t multiplier for the effective
    number of clusters instead of ``z`` alone. Which neighborhood to use is not decided here: the engine
    calibrates it against its own preferences (``GeneralistEngine.calibrate``).
    """

    def __init__(self, cases, reference, vectors, *, identities=None, z=1.96, min_clusters=3, min_coverage=0.8,
                 min_sd=0.01, small_sample=True):
        cases = tuple(cases)
        identities = dict(identities or {})
        for key, identity in identities.items():
            label(key, "configuration ID")
            if not isinstance(identity, InferenceConfig):
                raise ValueError(f"{key}: a measured identity must be an InferenceConfig")
        label(reference, "reference configuration")
        number(z, "interval multiplier")
        number(min_coverage, "minimum coverage", 1)
        number(min_sd, "minimum feature standard deviation")
        integer(min_clusters, "minimum clusters")
        if min_clusters < 2:
            raise ValueError("cluster-robust bounds need at least two clusters")
        if not min_coverage or not min_sd:
            raise ValueError("coverage and feature spread floors must be positive")
        if any(not isinstance(c, PairedCase) for c in cases):
            raise ValueError("evidence cases must be PairedCase")
        ids = [c.case_id for c in cases]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate evidence case IDs")
        if len({c.cluster for c in cases}) < min_clusters + 1:
            raise ValueError("evidence needs more clusters than the minimum to validate itself")
        for c in cases:
            if reference not in c.outcomes:
                raise ValueError(f"{c.case_id}: reference outcome missing")
            if c.case_id not in vectors or not isinstance(vectors[c.case_id], Embedding):
                raise ValueError(f"{c.case_id}: feature vector missing")
        spaces = {vectors[i].space for i in ids}
        dims = {len(vectors[i].values) for i in ids}
        if len(spaces) != 1 or len(dims) != 1:
            raise ValueError("all evidence vectors must share one space and dimension")
        put = object.__setattr__
        put(self, "cases", cases)
        put(self, "reference", reference)
        put(self, "space", spaces.pop())
        put(self, "dimension", dims.pop())
        put(self, "z", z)
        put(self, "small_sample", bool(small_sample))
        put(self, "min_clusters", min_clusters)
        put(self, "min_coverage", min_coverage)
        put(self, "min_sd", min_sd)
        put(self, "clusters", tuple(sorted({c.cluster for c in cases})))
        put(self, "_by_id", MappingProxyType({c.case_id: c for c in cases}))
        put(self, "_raw", MappingProxyType({i: tuple(vectors[i].values) for i in ids}))
        put(self, "configs", tuple(sorted({k for c in cases for k in c.outcomes})))
        put(self, "identities", MappingProxyType(identities))
        put(self, "_vectors", MappingProxyType({i: vectors[i] for i in ids}))
        put(self, "_options", MappingProxyType(dict(z=z, min_clusters=min_clusters, min_coverage=min_coverage,
                                                     min_sd=min_sd, small_sample=small_sample)))
        put(self, "_all", _Fold(self, ids))

    def _rebuild(self, cases, reference, identities):
        return ContextualEvidence(cases, reference, self._vectors, identities=identities, **self._options)

    def rename(self, mapping):
        """Evidence restricted to the configurations in ``mapping`` and renamed to its values (e.g. the
        host's profile IDs). The reference must be mapped."""
        if self.reference not in mapping:
            raise ValueError("the reference configuration must be mapped")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("two configurations cannot share one name")
        cases = [PairedCase(c.case_id, c.cluster, c.text,
                            {mapping[k]: o for k, o in c.outcomes.items() if k in mapping}) for c in self.cases]
        identities = {mapping[k]: v for k, v in self.identities.items() if k in mapping}
        return self._rebuild(cases, mapping[self.reference], identities)

    def without_cluster(self, cluster):
        """The same evidence with one cluster removed, for honest leave-one-cluster-out validation."""
        if cluster not in self.clusters:
            raise ValueError(f"unknown cluster {cluster!r}")
        return self._rebuild([c for c in self.cases if c.cluster != cluster], self.reference, self.identities)

    def vector(self, case_id):
        """The feature vector recorded for an evidence case."""
        return self._vectors[case_id]

    def reprice(self, tariffs):
        """Evidence whose costs are recomputed from measured tokens and the host's tariffs.

        ``tariffs`` maps configuration IDs to a ``ModelProfile`` or a deployment exposing ``profile`` and an
        optional ``cache_write_price``. Configurations without a tariff keep their recorded costs."""
        def charge(key, o):
            if key not in tariffs:
                return o
            target = tariffs[key]
            profile = getattr(target, "profile", target)
            return o.priced(profile, getattr(target, "cache_write_price", None))

        cases = [PairedCase(c.case_id, c.cluster, c.text, {k: charge(k, o) for k, o in c.outcomes.items()})
                 for c in self.cases]
        return self._rebuild(cases, self.reference, self.identities)

    def __setattr__(self, name, value):
        raise AttributeError("ContextualEvidence is immutable; build a new one")

    @classmethod
    async def encode(cls, cases, featurizer, *, reference, concurrency=4, **options):
        """Re-encode the evidence tasks with the host's own featurizer (one call per case)."""
        cases = tuple(cases)
        missing = [c.case_id for c in cases if c.text is None]
        if missing:
            raise ValueError(f"cases without text cannot be re-encoded: {missing[:5]}")
        vectors = await featurizer.features_many({c.case_id: c.text for c in cases}, concurrency=concurrency)
        return cls(cases, reference, vectors, **options)

    # -- validation and folds
    def _query(self, query, neighborhood):
        if not isinstance(neighborhood, Neighborhood):
            raise ValueError("expected a Neighborhood")
        if query is None:
            if neighborhood.local:
                raise ValueError("a local neighborhood needs task features")
            return None
        if not isinstance(query, Embedding):
            raise ValueError("expected an Embedding")
        if query.space != self.space:
            raise ValueError(f"feature space {query.space!r} differs from evidence space {self.space!r}")
        if len(query.values) != self.dimension:
            raise ValueError("query dimension differs from evidence dimension")
        return tuple(query.values)

    def _holdout(self, cluster):
        """Evidence standardized without one cluster, for leave-one-cluster-out checks."""
        return _Fold(self, [c.case_id for c in self.cases if c.cluster != cluster])

    # -- statistics
    def _weights(self, local, everyone, w):
        """Weights over cases: ``w`` spread over ``local`` and the rest over ``everyone``; sums to one."""
        a = defaultdict(float)
        if w > 0:
            for i in local:
                a[i] += w / len(local)
        if w < 1:
            for i in everyone:
                a[i] += (1 - w) / len(everyone)
        return a

    def _bound(self, a, value, z=None):
        """Weighted mean of ``value`` and its upper bound (cluster-robust, effective clusters)."""
        theta = math.fsum(a[i] * value(i) for i in a)
        per, mass = defaultdict(float), defaultdict(float)
        for i, wi in a.items():
            g = self._by_id[i].cluster
            per[g] += wi * (value(i) - theta)
            mass[g] += wi
        g = len(per)
        effective = 1 / math.fsum(m * m for m in mass.values())
        var = math.fsum(s * s for s in per.values()) * g / (g - 1) if g > 1 else math.inf
        var = max(var, (0.5 * max(a.values())) ** 2)  # never certain: at least half a discordant case
        z = self.z if z is None else max(self.z, z)
        t = _multiplier(z, effective) if self.small_sample else z
        return theta, theta + t * math.sqrt(var), effective

    def simultaneous_z(self, candidates=None):
        """The two-sided 95% multiplier that holds for every candidate at once (Sidak): with ``m`` alternatives to
        the reference, each bound uses ``1 - 0.025 / m`` (approximately) instead of 0.975. Choosing the cheapest of
        many configurations that pass a per-configuration bound favours the ones whose estimate happened to be
        lucky; a simultaneous bound removes that selection effect."""
        m = len([k for k in (self.configs if candidates is None else candidates) if k != self.reference])
        return NormalDist().inv_cdf(0.975 ** (1 / max(1, m)))

    def _estimates(self, fold, values, neighborhood, z=None):
        local_ids = fold.nearest(values, neighborhood.neighbors) if neighborhood.local else list(fold.pool)
        everyone = list(fold.pool)

        def share(covered):
            if not neighborhood.local:
                return 1.0
            return len(covered) / (len(covered) + neighborhood.prior)

        out = {}
        w_ref = share(local_ids)
        a_ref = self._weights(local_ids, everyone, w_ref)
        ref = self.reference
        ref_rate = math.fsum(a_ref[i] * self._by_id[i].outcomes[ref].accepted for i in a_ref)
        for config in self.configs:
            local = [i for i in local_ids if config in self._by_id[i].outcomes]
            glob = [i for i in everyone if config in self._by_id[i].outcomes]
            if not local or len(local) < self.min_coverage * len(local_ids):
                continue
            a = self._weights(local, glob, share(local)) if config != ref else a_ref
            n = sum(1 for wi in a.values() if wi > 0)
            obs = {i: self._by_id[i].outcomes[config] for i in a}
            if any(o.cost_microusd is None for o in obs.values()):
                raise ValueError(f"evidence for {config} has no costs yet: reprice it with your tariffs first")
            if config == ref:
                effective = 1 / math.fsum(m * m for m in _masses(a, self._by_id).values())
                quality, net, gross = ref_rate, None, None
            else:
                o_ref = {i: self._by_id[i].outcomes[ref] for i in a}
                mean_d, _, effective = self._bound(a, lambda i: int(obs[i].accepted) - int(o_ref[i].accepted), z)
                _, net, _ = self._bound(a, lambda i: int(o_ref[i].accepted) - int(obs[i].accepted), z)
                _, gross, _ = self._bound(a, lambda i: int(o_ref[i].accepted and not obs[i].accepted), z)
                quality, gross = min(1.0, max(0.0, ref_rate + mean_d)), min(1.0, gross)
            # The reference is always assessed, so a thin neighborhood keeps it rather than failing.
            if config != ref and effective + 1e-9 < self.min_clusters:
                continue
            calls = math.fsum(a[i] * obs[i].calls for i in a)
            known = all(obs[i].output_tokens is not None for i in a)
            out[config] = ContextualEstimate(
                quality=quality, net_upper=net, gross_upper=gross,
                cost_per_workflow=math.fsum(a[i] * obs[i].cost_microusd for i in a),
                seconds_per_workflow=math.fsum(a[i] * obs[i].seconds for i in a),
                seconds_per_call=math.fsum(a[i] * obs[i].seconds for i in a) / calls,
                output_tokens_per_call=math.fsum(a[i] * obs[i].output_tokens for i in a) / calls if known else None,
                cases=n, clusters=effective, neighborhood=neighborhood)
        return out

    # -- query
    def assess(self, query, neighborhood=Neighborhood(), *, z=None):
        """Per-configuration estimates for one task. Configurations without enough clustered, covering
        paired evidence are omitted; the reference is always present. ``query`` may be ``None`` for the
        global neighborhood. ``z`` raises the bounds' normal multiplier (e.g. ``simultaneous_z()``)."""
        return self._estimates(self._all, self._query(query, neighborhood), neighborhood, z)


def _masses(a, by_id):
    mass = defaultdict(float)
    for i, wi in a.items():
        mass[by_id[i].cluster] += wi
    return mass


def _cluster_mean_var(groups, n):
    """Mean over all items and its cluster-robust (CR1) variance; never below half a discordant pair."""
    mean = math.fsum(sum(v) for v in groups.values()) / n
    g = len(groups)
    if g < 2:
        return mean, math.inf  # one cluster cannot estimate between-cluster variance
    var = math.fsum((sum(v) - len(v) * mean) ** 2 for v in groups.values()) / n ** 2 * g / (g - 1)
    return mean, max(var, 0.25 / n ** 2)
