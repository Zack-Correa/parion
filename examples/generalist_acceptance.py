"""Run against an installed Parion wheel. Clients below are recording fakes; no network."""

import asyncio
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from parion import (
    Deployment,
    GeneralistEngine,
    InferenceConfig,
    Invocation,
    ModelProfile,
    NativeAdapter,
    Preferences,
    Session,
    SessionBudgetLedger,
    Signal,
    ServingReceipt,
    TurnConflict,
)

PROMPTS = (
    "What should a team agree on before replacing its notification service?",
    "Design the handoff across workers. Compare risks and explain rollback dependencies.",
    "Implement a function that converts incoming names to lowercase.",
    "Investigate why two concurrent writers lose an update. Explain the root cause.",
    "Write three unit tests for an empty name, a Unicode name and a duplicate.",
    "Review the transaction boundaries across services and explain the risks.",
    "Draft two paragraphs for the README about enabling notifications.",
)


class Recorder:
    def __init__(self):
        self.bodies = []

    async def create(self, **body):
        self.bodies.append(body)
        return SimpleNamespace(model=body["model"], text="Recorded response", billed=40)


def adapter(dialect, recorder):
    settings = (
        {"reasoning.effort": ("high", "low")}
        if dialect == "responses"
        else {"thinking.budget_tokens": (1024,)}
    )
    return NativeAdapter(
        dialect,
        recorder.create,
        lambda response, p: ServingReceipt(response, response.billed, (p.id, p.revision)),
        lambda p, body: 2048,
        settings,
        parameters=frozenset({"temperature"}),
        native_fields=frozenset({"tools", "text", "output_config"}),
    )


def entry(name, model, provider, effort, adapter, price, signals=(), *, peer=None, latency=None):
    key, value = effort
    config = InferenceConfig(provider, model, key, value, generation_parameters={"temperature": 1})
    profile = ModelProfile(
        name,
        model,
        execution=config,
        input_price=price,
        output_price=price,
        cache_read_price=0,
        max_input_tokens=32768,
        max_output_tokens=4096,
        capabilities={"tools", "structured"},
    )
    return Deployment(profile, adapter, tuple(signals), peer, latency)


def catalog(first, second):
    # Deliberately fictional host estimates to exercise the decision contract.
    easy = Signal(0.99, 2, 100, samples=100)
    hard = Signal(
        0.45,
        9,
        650,
        "Analyze why concurrent services interact across a transaction. "
        "Compare architecture risks and explain dependency failures.",
        samples=100,
    )
    return (
        entry(
            "expert",
            "expert-v1",
            "primary",
            ("reasoning.effort", "high"),
            first,
            1_000_000,
            [Signal(0.98, 8, 450, samples=100)],
        ),
        entry("compact", "compact-v2", "secondary", (None, None), second, 350_000, [easy, hard]),
        entry(
            "compact-thinking",
            "compact-v2",
            "secondary",
            ("thinking.budget_tokens", 1024),
            second,
            350_000,
            [Signal(0.97, 5, 1150, samples=100)],
        ),
    )


async def exercise(directory):
    primary, secondary = Recorder(), Recorder()
    first, second = adapter("responses", primary), adapter("messages", secondary)
    entries = catalog(first, second)
    ledger = SessionBudgetLedger(Path(directory) / "budget.sqlite")
    events = []

    def engine(entries=entries, **kw):
        return GeneralistEngine(entries, reference=entries[0].profile.id, max_output_tokens=2048, **kw)

    def session(name):
        ledger.create_session(name, 1_000_000)
        return Session(name)

    async def send(label, app, call, state, turn="1", **kw):
        choice, receipt, state = await app.serve(
            call, session=state, ledger=ledger, attempt_id=turn, **kw
        )
        assert receipt.actual_config == (choice.profile.id, choice.profile.revision)
        assert receipt.value.model == choice.profile.execution.deployment
        cfg = choice.profile.execution
        body = (secondary if cfg.provider == "secondary" else primary).bodies[-1]
        if cfg.effort_key == "reasoning.effort":
            assert body["reasoning"]["effort"] == cfg.effort_value
        elif cfg.effort_key == "thinking.budget_tokens":
            assert body["thinking"]["budget_tokens"] == cfg.effort_value
        else:
            assert "thinking" not in body and "reasoning" not in body
        events.append(
            (label, choice.profile.id, choice.estimates[choice.profile.id].evidence, choice.reason)
        )
        return choice, state, receipt.value.text

    app = engine()
    state = session("development")
    history = ()
    for index, prompt in enumerate(PROMPTS):
        choice, state, reply = await send("A", app, Invocation(prompt, history), state, str(index))
        body = (primary if choice.profile.execution.provider == "primary" else secondary).bodies[-1]
        messages = body.get("messages", body.get("input"))
        assert [(m["role"], m["content"]) for m in messages] == [*history, ("user", prompt)]
        assert body["temperature"] == 1
        history += (("user", prompt), ("assistant", reply))
    assert len({e[1] for e in events}) >= 2
    choice, _, _ = await send("B", app, "Summarize the release notes for a customer.", session("models"))
    assert choice.profile.execution.deployment != "expert-v1"
    choice, _, _ = await send(
        "C", engine((entries[0], entries[2])), "Condense this discussion.", session("joint")
    )
    assert (
        choice.profile.id == "compact-thinking"
        and secondary.bodies[-1]["thinking"]["budget_tokens"] == 1024
    )
    await send(
        "D", app, "Could this paragraph be clearer for someone new to the team?", session("natural")
    )
    choice, _, _ = await send(
        "E",
        app,
        "Schedule refrigerated deliveries subject to capacity constraints and minimum distance.",
        session("logistics"),
    )
    assert {"planning", "quantitative"} <= set(choice.axes)
    # New identities receive only a host-declared comparability group and timing.
    peers = tuple(
        replace(
            d,
            observations=(),
            peer_group="capable",
            typical_seconds=5,
            adapter=replace(d.adapter, input_bound=lambda p, body: 8192),
        )
        for d in (entries[0], entries[1])
    )
    peer_app = engine(peers, preferences=Preferences("savings"))
    state = session("cache")
    prompt = "Implement a small function to fix the formatter."
    _, state, _ = await send("F seed", peer_app, prompt, state, allowed={"expert"})
    cold = peer_app.decide(prompt, state, budget=99999)
    warm, state, _ = await send("F warm", peer_app, prompt, state, "2", cache_tokens=8192)
    assert warm.profile.id == "expert" and cold.profile.id == "compact"
    fast = entry(
        "fast",
        "fast-v1",
        "secondary",
        (None, None),
        second,
        1_150_000,
        [Signal(0.98, 1, 450, samples=100)],
    )
    speed_entries = (entries[0], fast)
    a, _, _ = await send(
        "G savings",
        engine(speed_entries, preferences=Preferences("savings")),
        "Describe our release.",
        session("economy"),
    )
    b, _, _ = await send(
        "G speed",
        engine(speed_entries, preferences=Preferences("speed", premium_microusd=500)),
        "Describe our release.",
        session("speed"),
    )
    premium = b.estimates["fast"].cost - b.estimates["expert"].cost
    assert a.profile.id == "expert" and b.profile.id == "fast" and 0 < premium <= 500
    state = session("failure")
    choice, state, _ = await send(
        "H first", app, "Summarize the notes.", state, accepted=lambda response: False
    )
    assert state.failed and ledger.balance(state.id).spent == 40
    try:
        await app.serve("Summarize again.", session=state, ledger=ledger, attempt_id="1")
    except TurnConflict:
        pass
    else:
        raise AssertionError("duplicate attempt dispatched")
    choice2, state, _ = await send("H explicit follow-up", app, "Summarize again.", state, "2")
    assert choice.profile.id != choice2.profile.id and ledger.balance(state.id).spent == 80
    unknown = entry("new", "future-deployment", "secondary", (None, None), second, 1)
    choice, _, _ = await send(
        "I", engine((entries[0], unknown)), "Review this design.", session("unknown")
    )
    assert choice.profile.id == "expert" and "evidence" in choice.excluded["new"]
    native = {
        "primary": {
            "input": [{"role": "user", "content": "List changes."}],
            "tools": [{"type": "function", "name": "changes", "parameters": {"type": "object"}}],
            "text": {"format": {"type": "json_object"}},
        }
    }
    call = Invocation("List changes.", required={"tools", "structured"}, native=native)
    choice, _, _ = await send("J native", app, call, session("contracts"))
    assert choice.profile.id == "expert" and all(
        primary.bodies[-1][k] == v for k, v in native["primary"].items()
    )
    # Final bundled RC4 cohort within the general serving path, on a natural request.
    luna = tuple(
        Deployment(
            ModelProfile(
                e,
                "gpt-5.6-luna",
                input_price=1000000,
                cache_read_price=100000,
                output_price=3000000,
                max_input_tokens=8192,
                max_output_tokens=1600,
                execution=InferenceConfig("openai", "gpt-5.6-luna", "reasoning.effort", e),
            ),
            replace(first, efforts={"reasoning.effort": ("high", "medium", "low")}),
            cache_write_price=1000000,
        )
        for e in ("high", "medium", "low")
    )
    app = GeneralistEngine(luna, reference="high", max_output_tokens=1600)
    for lang in ("javascript", "sqlite", "python", "xpath"):
        choice, _, _ = await send(
            "J " + lang,
            app,
            f"Please fix the bug in this {lang} implementation.",
            session("pack-" + lang),
        )
        assert choice.estimates["high"].evidence == "maintenance_cohort"
    roles = (
        replace(entries[0], observations=(), compute_role="full-reasoning"),
        replace(entries[1], observations=(), compute_role="compact-direct"),
        replace(entries[2], observations=(), compute_role="intermediate-compute"),
    )
    for i, prompt in enumerate(PROMPTS):
        choice, _, _ = await send("J cold role", engine(roles), prompt, session(f"role-{i}"))
        if choice.estimates[choice.profile.id].evidence == "insufficient_configuration_evidence":
            assert choice.reason == "abstained_insufficient_evidence"
    assert any(e[0] == "J cold role" and e[2] == "compute_role_transfer" for e in events)
    print("scenario | dispatched configuration | evidence | reason")
    for row in events:
        print(" | ".join(row))
    print(f"{len(primary.bodies) + len(secondary.bodies)} recorded provider calls")
    return events


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(exercise(tmp))
