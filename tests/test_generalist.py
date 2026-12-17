import asyncio
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from parion import (
    Deployment,
    GeneralistEngine,
    IdentityMismatch,
    InferenceConfig,
    Invocation,
    ModelProfile,
    NativeAdapter,
    PairedRisk,
    PolicyUnsatisfied,
    Preferences,
    Session,
    SessionBudgetLedger,
    Signal,
    ServingReceipt,
    TurnConflict,
)


class GeneralistTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.ledger = SessionBudgetLedger(Path(self.dir.name) / "ledger")
        self.state = Session("session")
        self.ledger.create_session(self.state.id, 100000)
        self.sent = []
        self.model = None
        self.charge = 21

        async def send(**body):
            self.sent.append(body)
            return SimpleNamespace(model=self.model or body["model"])

        self.adapter = NativeAdapter(
            "responses",
            send,
            lambda r, p: ServingReceipt(r, self.charge, (p.id, p.revision)),
            lambda p, body: 100,
            {"reasoning.effort": ("high", "low")},
        )
        self.ref = Deployment(
            ModelProfile(
                "ref",
                "r",
                max_input_tokens=200,
                max_output_tokens=150,
                input_price=1000000,
                output_price=1000000,
                execution=InferenceConfig("p", "r", "reasoning.effort", "high"),
            ),
            self.adapter,
            (Signal(0.99, 2, 50, samples=100),),
        )
        self.alt = replace(
            self.ref,
            profile=replace(
                self.ref.profile,
                id="alt",
                revision="a",
                input_price=100000,
                execution=InferenceConfig("p", "a", "reasoning.effort", "low"),
            ),
        )

    def engine(self, *entries, **options):
        return GeneralistEngine(
            entries or (self.ref, self.alt), reference="ref", max_output_tokens=100, **options
        )

    async def call(self, engine, key="one", **options):
        return await engine.serve(
            "Explain the output.", session=self.state, ledger=self.ledger, attempt_id=key, **options
        )

    async def test_duplicate_concurrent_claim_executes_once(self):
        app = self.engine()
        result = await asyncio.gather(self.call(app), self.call(app), return_exceptions=True)
        self.assertEqual(sum(isinstance(r, TurnConflict) for r in result), 1)
        self.assertEqual(
            self.sent,
            [
                dict(
                    model="a",
                    reasoning={"effort": "low"},
                    max_output_tokens=100,
                    input=[dict(role="user", content="Explain the output.")],
                )
            ],
        )

    async def test_snapshot_mismatch_billed_and_quarantined(self):
        self.model = "unknown-snapshot"
        app = self.engine()
        with self.assertRaises(IdentityMismatch):
            await self.call(app)
        self.assertEqual(self.ledger.balance("session").spent, 21)
        self.model = None
        d, _, _ = await self.call(app, "two")
        self.assertEqual(d.excluded["alt"], "identity_mismatch")
        self.assertEqual(d.profile.id, "ref")

    async def test_authorized_alias_and_unknown_billing(self):
        self.charge = None
        self.model = "snapshot"
        app = self.engine(
            self.ref,
            replace(self.alt, adapter=replace(self.adapter, model_aliases={"a": ("snapshot",)})),
        )
        choice, _, state = await self.call(app)
        self.assertEqual(state.last[0], "alt")
        self.assertEqual(self.ledger.balance("session").reserved, choice.cost_bound_microusd)
        self.ledger.settle("session", "one", inference_cost=9)
        self.assertEqual(self.ledger.balance("session").spent, 9)

    async def test_constraint_rejection_before_dispatch(self):
        app = self.engine()
        for kw in ({"budget": 1}, {"allowed": set()}):
            with self.assertRaises(PolicyUnsatisfied):
                await self.call(app, **kw)
        with self.assertRaises(PolicyUnsatisfied):
            await app.serve(
                Invocation("Review this", required={"streaming"}),
                session=self.state,
                ledger=self.ledger,
                attempt_id="one",
            )
        self.assertFalse(self.sent)
        self.assertEqual(self.ledger.balance("session").reserved, 0)

    def test_cost_evidence_and_native_parameters_are_explicit(self):
        untariffed = replace(self.alt, profile=replace(self.alt.profile, output_price=None))
        choice = self.engine(self.ref, untariffed).decide("Write a test", self.state, budget=9999)
        self.assertEqual(choice.excluded["alt"], "incomplete_tariff")
        foreign = replace(
            self.alt,
            profile=replace(
                self.alt.profile,
                execution=replace(
                    self.alt.profile.execution, generation_parameters={"extra_body": "ignored"}
                ),
            ),
        )
        choice = self.engine(self.ref, foreign).decide("Write a test", self.state, budget=9999)
        self.assertIn("unforwardable", choice.excluded["alt"])
        self.assertEqual(choice.estimates["ref"].output_tokens, 50)

    def test_incompatible_paired_reference(self):
        with self.assertRaises(ValueError):
            PairedRisk(self.ref.profile, 1, 1, 1)
        candidate = replace(
            self.alt,
            paired=PairedRisk(replace(self.ref.profile, revision="old"), 50, 0, 0),
            observations=(Signal(0.99, 1, 50, source="local", samples=50),),
        )
        d = self.engine(self.ref, candidate).decide("Write a function", self.state, budget=9999)
        self.assertNotIn("paired", d.estimates["alt"].evidence)

    def test_savings_contract_forbids_premium(self):
        with self.assertRaises(ValueError):
            Preferences("savings", premium_microusd=1)

    async def test_transport_error_retains_reservation(self):
        async def lost(**body):
            raise ConnectionError()

        app = self.engine(self.ref, replace(self.alt, adapter=replace(self.adapter, create=lost)))
        with self.assertRaises(ConnectionError):
            await self.call(app)
        self.assertEqual(self.ledger.balance("session").reserved, 110)
        with self.assertRaises(TurnConflict):
            await self.call(app)

    def test_compute_roles_and_peer_priors_work_without_measurements(self):
        primary = replace(self.ref, observations=(), compute_role="full-reasoning")
        other = replace(self.alt, observations=(), compute_role="reduced-compute")
        app = self.engine(primary, other)
        choice = app.decide(
            "Fix the Python implementation and preserve its public API.", self.state, budget=9999
        )
        self.assertEqual(choice.estimates["alt"].evidence, "compute_role_transfer")
        pc = replace(primary, compute_role=None, peer_group="same")
        ac = replace(other, compute_role=None, peer_group="same")
        choice = self.engine(pc, ac).decide("Fix a bug in this function.", self.state, budget=9999)
        self.assertEqual(choice.estimates["alt"].evidence, "declared_peer_with_pooled_time")
        self.assertEqual(choice.profile.id, "alt")

    def test_ambiguous_terms_do_not_activate_maintenance_evidence(self):
        cfg = InferenceConfig("openai", "gpt-5.6-luna", "reasoning.effort", "high")
        profile = replace(
            self.ref.profile, revision=cfg.deployment, execution=cfg, max_output_tokens=1600
        )
        app = GeneralistEngine(
            [Deployment(profile, self.adapter)], reference="ref", max_output_tokens=1600
        )
        for prompt in (
            "How do we fix the bug in our marketing pitch?",
            "Explain a regression test of housing prices.",
        ):
            d = app.decide(prompt, self.state, budget=99999)
            self.assertEqual(d.estimates["ref"].evidence, "insufficient_configuration_evidence")

    def test_adaptive_thinking_preserves_structured_format(self):
        adapter = replace(
            self.adapter,
            dialect="messages",
            efforts={"output_config.effort": ("high",)},
            native_fields=frozenset({"output_config"}),
        )
        cfg = InferenceConfig("p", "r", "output_config.effort", "high")
        profile = replace(self.ref.profile, execution=cfg)
        schema = {"type": "json_schema", "schema": {"type": "object"}}
        call = Invocation(
            "Return a record",
            required={"structured"},
            native={
                "p": {
                    "messages": [{"role": "user", "content": "Return a record"}],
                    "output_config": {"format": schema},
                }
            },
        )
        body = adapter.prepare(profile, call, 100).payload
        self.assertEqual(body["output_config"], {"effort": "high", "format": schema})
        self.assertEqual(body["thinking"], {"type": "adaptive"})
        self.assertNotIn("effort", call.native["p"]["output_config"])

    def test_missing_media_is_ineligible(self):
        call = Invocation(
            "Inspect this image",
            required={"multimodal"},
            native={"p": {"input": [{"role": "user", "content": "no image here"}]}},
        )
        from parion import Unsupported

        with self.assertRaisesRegex(Unsupported, "missing native media"):
            self.adapter.prepare(self.ref.profile, call, 100)

    def test_all_exclusion_reasons_are_reported(self):
        bare_ref = replace(self.ref, observations=())
        bare_alt = replace(self.alt, observations=())
        choice = self.engine(bare_ref, bare_alt).decide("Write a test", self.state, budget=9999)
        self.assertEqual(choice.excluded["alt"], "insufficient_configuration_evidence")
        self.assertEqual(choice.reasons["alt"][0], choice.excluded["alt"])
        self.assertIn("insufficient_latency_evidence", choice.reasons["alt"])
        self.assertEqual(choice.profile.id, "ref")
        # A transport exclusion also reports whether evidence would have blocked it.
        foreign = replace(
            bare_alt,
            profile=replace(
                bare_alt.profile,
                execution=replace(
                    bare_alt.profile.execution, generation_parameters={"extra_body": "x"}
                ),
            ),
        )
        choice = self.engine(bare_ref, foreign).decide("Write a test", self.state, budget=9999)
        self.assertIn("unforwardable", choice.reasons["alt"][0])
        self.assertIn("insufficient_configuration_evidence", choice.reasons["alt"])
        self.assertNotIn("alt", choice.estimates)

    def test_reasons_do_not_change_a_permitted_switch(self):
        choice = self.engine().decide("Explain the output.", self.state, budget=9999)
        self.assertEqual(choice.profile.id, "alt")
        self.assertNotIn("alt", choice.reasons)
        self.assertEqual(choice.warnings, ())

    async def test_output_cap_exhaustion_is_reported_without_switching(self):
        async def capped(**body):
            self.sent.append(body)
            return SimpleNamespace(
                model=body["model"],
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            )

        app = self.engine(replace(self.ref, adapter=replace(self.adapter, create=capped)))
        choice, receipt, state = await self.call(app)
        self.assertTrue(receipt.output_exhausted)
        self.assertEqual(state.exhausted, ("ref",))
        self.assertEqual(choice.warnings, ())
        nxt = app.decide("Explain the output.", state, budget=9999)
        self.assertEqual(nxt.warnings, ("reference_exhausted_output_cap",))
        self.assertEqual(nxt.profile.id, "ref")
        self.assertEqual(Session("s", exhausted=("a", "a")).exhausted, ("a",))

    async def test_messages_stop_reason_reports_exhaustion(self):
        async def stopped(**body):
            return {"model": body["model"], "stop_reason": "max_tokens"}

        adapter = replace(
            self.adapter,
            dialect="messages",
            create=stopped,
            efforts={"output_config.effort": ("high",)},
        )
        profile = replace(
            self.ref.profile, execution=InferenceConfig("p", "r", "output_config.effort", "high")
        )
        wire = adapter.prepare(profile, Invocation("Explain"), 100)
        receipt = await adapter.execute(wire, profile, "x")
        self.assertTrue(receipt.output_exhausted)
        receipt = await replace(adapter, create=self.adapter.create).execute(wire, profile, "y")
        self.assertIsNone(receipt.output_exhausted)

    async def test_handoff_fee_is_settled_once(self):
        app = self.engine(switch_fee_microusd=7)
        _, _, state = await self.call(app, allowed={"ref"})
        _, receipt, _ = await app.serve(
            "Explain the notes", session=state, ledger=self.ledger, attempt_id="two"
        )
        self.assertEqual(receipt.cost_microusd, 28)
        self.assertEqual(self.ledger.balance(state.id).spent, 49)


class MappingResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_identity_is_checked_on_decoded_json_responses(self):
        async def send(**body):
            return {"model": "someone-else", "reasoning": {"effort": "high"}, "status": "completed"}

        adapter = NativeAdapter("responses", send, lambda r, p: ServingReceipt(r, 1), lambda p, body: 10,
                                {"reasoning.effort": ("high",)})
        profile = ModelProfile("x", "m", max_input_tokens=1000, max_output_tokens=100, input_price=1,
                               output_price=1, execution=InferenceConfig("responses", "m", "reasoning.effort", "high"))
        prepared = adapter.prepare(profile, Invocation("hello"), 100)
        receipt = await adapter.execute(prepared, profile, "a1")
        self.assertEqual(receipt.actual_config, ("someone-else", "unrecognized"))

        async def other_effort(**body):
            return {"model": "m", "reasoning": {"effort": "low"}}

        adapter = replace(adapter, create=other_effort)
        receipt = await adapter.execute(prepared, profile, "a2")
        self.assertEqual(receipt.actual_config, ("m", "low"))
