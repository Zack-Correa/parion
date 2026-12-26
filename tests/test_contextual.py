import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from parion import (
    ContextualEvidence,
    DecisionError,
    DecisionFeaturizer,
    Deployment,
    Embedding,
    GeneralistEngine,
    InferenceConfig,
    ModelProfile,
    Neighborhood,
    Observation,
    PairedCase,
    Preferences,
    Prepared,
    Question,
    Questionnaire,
    SOFTWARE_TASKS_V1,
    ServingReceipt,
    Session,
    SessionBudgetLedger,
    SystemOneClient,
)

SPACE = "test-q@fake"


class Response:
    def __init__(self, status, body=None, headers=None, raw=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = raw if raw is not None else json.dumps(body)

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


class FakeHTTP:
    def __init__(self, *responses):
        self.responses, self.sent = list(responses), []

    async def post(self, url, json=None, headers=None):
        self.sent.append((url, json, headers))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def answers_for(q):
    out = {}
    for question in q.questions:
        if question.kind == "noul":
            out[question.name] = {"type": "noul", "noul": 0.5}
        elif question.kind == "choice":
            p = 1 / len(question.options)
            out[question.name] = {"type": "choice", "probabilities": {v: p for v, _ in question.options}}
        else:
            p = 1 / len(question.options)
            out[question.name] = {"type": "score", "probabilities": {str(i): p for i in range(len(question.options))}}
    return out


class QuestionnaireTests(unittest.TestCase):
    def test_payload_and_vector_follow_system_one(self):
        q = Questionnaire("t", (
            Question("u", "noul", "Urgent."),
            Question("team", "choice", "Which team?", (("eng", "Bugs"), ("acct", "Billing"))),
            Question("sev", "score", "Severity?", (("low", ""), ("mid", ""), ("high", ""))),
        ))
        self.assertEqual(q.payload()["team"], {"type": "choice", "instructions": "Which team?",
                                               "criteria": {"eng": "Bugs", "acct": "Billing"}})
        self.assertEqual(q.payload()["sev"]["criteria"], ["low", "mid", "high"])
        vec = q.vector({
            "u": {"noul": 0.9},
            "team": {"probabilities": {"acct": 0.25, "eng": 0.75}},
            "sev": {"probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}},
        })
        self.assertEqual(vec, (0.9, 0.75, 0.25, 0.1, 0.2, 0.7))
        self.assertEqual(q.dims, 6)
        self.assertEqual(q.space("acme"), "t@acme")

    def test_labs_list_format_and_score_labels_are_accepted(self):
        q = Question("sev", "score", "Severity?", (("low", ""), ("high", "")))
        self.assertEqual(q.read({"probabilities": [{"label": "low", "probability": 0.4},
                                                   {"label": "high", "probability": 0.6}]}), (0.4, 0.6))

    def test_invalid_answers_raise(self):
        q = Question("team", "choice", "Which?", (("a", ""), ("b", "")))
        for bad in ({}, {"probabilities": {"a": 0.9}}, {"probabilities": {"a": 0.5, "b": 2.0}},
                    {"probabilities": {"a": 0.2, "b": 0.2}}, "x"):
            with self.assertRaises(DecisionError):
                q.read(bad)
        with self.assertRaises(DecisionError):
            SOFTWARE_TASKS_V1.vector({})

    def test_invalid_definitions_raise(self):
        with self.assertRaises(ValueError):
            Question("x", "choice", "One option", (("a", ""),))
        with self.assertRaises(ValueError):
            Question("x", "noul", "Has options", (("a", ""), ("b", "")))
        with self.assertRaises(ValueError):
            Question("x", "maybe", "Unknown kind")
        with self.assertRaises(ValueError):
            Questionnaire("a@b", (Question("x", "noul", "y"),))
        with self.assertRaises(ValueError):
            Questionnaire("a", (Question("x", "noul", "y"), Question("x", "noul", "z")))

    def test_default_questionnaire_shape(self):
        self.assertEqual(SOFTWARE_TASKS_V1.dims, 27)
        self.assertEqual(len(SOFTWARE_TASKS_V1.vector(answers_for(SOFTWARE_TASKS_V1))), 27)


class ClientTests(unittest.IsolatedAsyncioTestCase):
    def client(self, http, **options):
        self.waits = []

        async def headers():
            return {"Authorization": "Bearer t"}

        async def sleep(seconds):
            self.waits.append(seconds)

        return SystemOneClient(url="https://x/decisions", model="m", http=http, headers=headers, sleep=sleep, **options)

    async def test_success_sends_system_one_body(self):
        http = FakeHTTP(Response(200, {"answers": {"u": {"noul": 0.2}}, "usage": {"input_tokens": 5}}))
        answers, usage = await self.client(http).answers("text", {"u": {"type": "noul", "instructions": "U."}})
        self.assertEqual(answers, {"u": {"noul": 0.2}})
        self.assertEqual(usage, {"input_tokens": 5})
        self.assertEqual(http.sent[0][1], {"model": "m", "state": "text", "questions": {"u": {"type": "noul", "instructions": "U."}}})

    async def test_retries_rate_limits_honoring_retry_after(self):
        http = FakeHTTP(Response(429, {}, {"retry-after": "3"}), Response(503, {}), Response(200, {"answers": {}}))
        await self.client(http, backoff_seconds=0.5).answers("t", {})
        self.assertEqual(self.waits, [3.0, 1.0])

    async def test_transport_errors_are_retried_then_reported(self):
        http = FakeHTTP(OSError("down"), asyncio.TimeoutError(), OSError("down"))
        with self.assertRaisesRegex(DecisionError, "after 3 attempts"):
            await self.client(http, retries=2).answers("t", {})

    async def test_unauthorized_refreshes_once(self):
        refreshed = []

        async def refresh():
            refreshed.append(1)

        http = FakeHTTP(Response(401, {}), Response(401, {}))
        with self.assertRaisesRegex(DecisionError, "HTTP 401"):
            await self.client(http, on_unauthorized=refresh).answers("t", {})
        self.assertEqual(refreshed, [1])

    async def test_unauthorized_without_retries_is_reported(self):
        async def refresh():
            raise AssertionError("no attempt left to use refreshed credentials")

        with self.assertRaisesRegex(DecisionError, "HTTP 401"):
            await self.client(FakeHTTP(Response(401, {})), retries=0, on_unauthorized=refresh).answers("t", {})

    async def test_permanent_errors_and_bad_bodies(self):
        with self.assertRaisesRegex(DecisionError, "HTTP 400"):
            await self.client(FakeHTTP(Response(400, {"error": "bad"}))).answers("t", {})
        with self.assertRaisesRegex(DecisionError, "not JSON"):
            await self.client(FakeHTTP(Response(200, None, raw="<html>"))).answers("t", {})
        with self.assertRaisesRegex(DecisionError, "no answers"):
            await self.client(FakeHTTP(Response(200, {"result": 1}))).answers("t", {})

    async def test_client_transport_subclasses_are_retried(self):
        class TransportError(Exception):
            pass

        class ReadError(TransportError):  # httpx-style hierarchy, matched through the MRO
            pass

        http = FakeHTTP(ReadError("reset"), Response(200, {"answers": {}}))
        await self.client(http).answers("t", {})
        self.assertEqual(len(http.sent), 2)

    async def test_retry_after_any_case_and_http_date(self):
        http = FakeHTTP(Response(503, {}, {"Retry-After": "7"}), Response(599, {}, {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
                        Response(200, {"answers": {}}))
        await self.client(http).answers("t", {})
        self.assertEqual(self.waits, [7.0, 0.0])

    async def test_retry_limit(self):
        with self.assertRaises(ValueError):
            self.client(FakeHTTP(), retries=21)

    async def test_unrelated_exceptions_propagate(self):
        with self.assertRaises(KeyError):
            await self.client(FakeHTTP(KeyError("bug"))).answers("t", {})


class FakeDecisions:
    def __init__(self, q):
        self.q, self.states = q, []

    async def answers(self, state, questions):
        self.states.append(state)
        return answers_for(self.q), {"input_tokens": 10, "output_tokens": 1}


class FeaturizerTests(unittest.IsolatedAsyncioTestCase):
    async def test_space_usage_and_truncation(self):
        client = FakeDecisions(SOFTWARE_TASKS_V1)
        f = DecisionFeaturizer(client, provider="acme", max_chars=100)
        vectors = await f.features_many({"a": "x" * 300, "b": "short"})
        self.assertEqual(f.space, "parion-software-task-v1@acme")
        self.assertEqual({v.space for v in vectors.values()}, {f.space})
        self.assertEqual(f.usage["input_tokens"], 20)
        self.assertLessEqual(len(client.states[0]), 106)
        self.assertIn("...", client.states[0])


def build_cases(clusters=8, easy=5, hard=3):
    """Reference always passes; 'alt' passes only easy tasks. Easy and hard tasks point different ways."""
    cases, vectors = [], {}
    for g in range(clusters):
        for i in range(easy + hard):
            is_easy = i < easy
            cid = f"c{g}-{i}"
            jitter = 0.01 * (g + i)
            vectors[cid] = Embedding(SPACE, (1.0, jitter) if is_easy else (jitter, 1.0))
            cases.append(PairedCase(cid, f"g{g}", f"task {cid}", {
                "ref": Observation(True, 1000, 10.0, 1, 50),
                "alt": Observation(is_easy, 100, 2.0, 1, 40),
            }))
    return cases, vectors


class EvidenceTests(unittest.TestCase):
    def test_local_neighbors_separate_easy_from_hard(self):
        cases, vectors = build_cases()
        ev = ContextualEvidence(cases, "ref", vectors)
        local = Neighborhood(30)
        easy = ev.assess(Embedding(SPACE, (1.0, 0.02)), local)
        hard = ev.assess(Embedding(SPACE, (0.02, 1.0)), local)
        self.assertLess(easy["alt"].net_upper, 0.05)
        self.assertEqual(easy["alt"].quality, 1.0)
        self.assertGreater(hard["alt"].net_upper, 0.5)
        self.assertEqual(easy["ref"].net_upper, None)
        self.assertEqual(easy["alt"].seconds_per_call, 2.0)
        self.assertEqual(easy["alt"].output_tokens_per_call, 40)
        self.assertAlmostEqual(easy["alt"].cost_per_workflow, 100)
        self.assertAlmostEqual(easy["ref"].seconds_per_workflow, 10.0)
        self.assertEqual(easy["alt"].neighborhood, local)

    def test_global_rule_needs_no_features_but_local_does(self):
        cases, vectors = build_cases()
        ev = ContextualEvidence(cases, "ref", vectors)
        found = ev.assess(None)
        self.assertAlmostEqual(found["alt"].quality, 5 / 8)
        with self.assertRaisesRegex(ValueError, "needs task features"):
            ev.assess(None, Neighborhood(30))

    def test_shrinkage_moves_local_estimates_toward_the_global_rule(self):
        cases, vectors = build_cases()
        ev = ContextualEvidence(cases, "ref", vectors)
        easy = Embedding(SPACE, (1.0, 0.02))
        local = ev.assess(easy, Neighborhood(30))["alt"]
        shrunk = ev.assess(easy, Neighborhood(30, prior=30))["alt"]
        overall = ev.assess(None)["alt"]
        self.assertGreater(local.quality, shrunk.quality)
        self.assertGreater(shrunk.quality, overall.quality)
        self.assertAlmostEqual(shrunk.quality, (local.quality + overall.quality) / 2)
        self.assertLess(local.net_upper, shrunk.net_upper)

    def test_neighborhood_validation(self):
        self.assertEqual(Neighborhood(20, 10).name, "k=20+prior=10")
        for bad in ((0,), (None, 5), (-1,), (5, -1)):
            with self.assertRaises(ValueError):
                Neighborhood(*bad)

    def test_rejects_inconsistent_inputs(self):
        cases, vectors = build_cases()
        with self.assertRaisesRegex(ValueError, "vector missing"):
            ContextualEvidence(cases, "ref", {k: v for k, v in vectors.items() if k != "c0-0"})
        mixed = dict(vectors, **{"c0-0": Embedding("other@x", (1.0, 0.0))})
        with self.assertRaisesRegex(ValueError, "one space"):
            ContextualEvidence(cases, "ref", mixed)
        with self.assertRaisesRegex(ValueError, "more clusters"):
            ContextualEvidence(cases[:16], "ref", vectors)
        with self.assertRaisesRegex(ValueError, "reference outcome"):
            ContextualEvidence(cases, "missing", vectors)
        ev = ContextualEvidence(cases, "ref", vectors)
        with self.assertRaisesRegex(ValueError, "differs from evidence space"):
            ev.assess(Embedding("other@x", (1.0, 0.0)), Neighborhood(30))
        with self.assertRaisesRegex(ValueError, "dimension"):
            ev.assess(Embedding(SPACE, (1.0, 0.0, 0.0)), Neighborhood(30))
        with self.assertRaisesRegex(ValueError, "Neighborhood"):
            ev.assess(None, 30)

    def test_too_few_clusters_in_neighborhood_omits_candidate(self):
        cases, vectors = build_cases()
        # Five neighbors can span at most five of eight clusters: no clustered bound is possible.
        ev = ContextualEvidence(cases, "ref", vectors, min_clusters=7)
        self.assertNotIn("alt", ev.assess(Embedding(SPACE, (1.0, 0.0)), Neighborhood(5)))
        with self.assertRaises(AttributeError):
            ev.z = 1.0

    def test_reference_survives_a_neighborhood_from_too_few_clusters(self):
        cases, vectors = build_cases()
        ev = ContextualEvidence(cases, "ref", vectors, min_clusters=7)
        found = ev.assess(Embedding(SPACE, (1.0, 0.0)), Neighborhood(5))
        self.assertEqual(set(found), {"ref"})

    def test_reference_survives_strongly_unbalanced_clusters(self):
        cases = [PairedCase(f"a{i}", "big", None, {"ref": Observation(True, 10, 1.0), "alt": Observation(True, 1, 1.0)})
                 for i in range(100)]
        cases += [PairedCase(f"s{g}", f"small{g}", None, {"ref": Observation(True, 10, 1.0),
                                                             "alt": Observation(True, 1, 1.0)}) for g in range(3)]
        vectors = {c.case_id: Embedding(SPACE, (1.0, 0.01 * (i + 1))) for i, c in enumerate(cases)}
        found = ContextualEvidence(cases, "ref", vectors).assess(None)
        self.assertEqual(set(found), {"ref"})
        self.assertLess(found["ref"].clusters, 3)

    def test_effective_clusters_count_unequal_weight(self):
        cases, vectors = build_cases()
        ev = ContextualEvidence(cases, "ref", vectors)
        self.assertAlmostEqual(ev.assess(None)["alt"].clusters, 8)
        # Thirty easy neighbors: five per cluster for six clusters and fewer in the rest.
        local = ev.assess(Embedding(SPACE, (1.0, 0.0)), Neighborhood(30))["alt"]
        self.assertLess(local.clusters, len({c.cluster for c in cases}))

    def test_partial_coverage_is_paired_or_omitted(self):
        cases, vectors = build_cases()
        # 'part' was measured only on the cases where it passes: never credit unobserved tasks.
        patched = [PairedCase(c.case_id, c.cluster, c.text, dict(c.outcomes, **(
            {"part": Observation(True, 10, 1.0, 1, 5)} if c.outcomes["alt"].accepted else {})))
            for c in cases]
        ev = ContextualEvidence(patched, "ref", vectors)
        self.assertNotIn("part", ev.assess(None))  # 40 of 64 cases < 80% coverage
        lenient = ContextualEvidence(patched, "ref", vectors, min_coverage=0.5)
        found = lenient.assess(None)
        self.assertEqual(found["part"].quality, found["ref"].quality)  # paired difference is zero

    def test_query_at_the_mean_uses_every_case(self):
        cases, vectors = build_cases()
        ev = ContextualEvidence(cases, "ref", vectors)
        # Embedding rescales queries to unit length, so probe the standardized geometry directly.
        self.assertIsNone(ev._all.standard(ev._all.mu))
        self.assertEqual(ev._all.nearest(ev._all.mu, 30), list(ev._all.pool))

    def test_held_out_folds_are_standardized_without_the_held_out_cluster(self):
        cases, vectors = build_cases()
        ev = ContextualEvidence(cases, "ref", vectors)
        fold = ev._holdout("g7")
        self.assertNotIn("c7-0", fold.x)
        self.assertNotEqual(fold.mu, ev._all.mu)

    def test_unknown_output_tokens_are_reported_as_unknown(self):
        cases, vectors = build_cases()
        blind = [PairedCase(c.case_id, c.cluster, c.text, dict(c.outcomes, alt=Observation(
            c.outcomes["alt"].accepted, 100, 2.0))) for c in cases]
        ev = ContextualEvidence(blind, "ref", vectors)
        self.assertIsNone(ev.assess(Embedding(SPACE, (1.0, 0.0)), Neighborhood(30))["alt"].output_tokens_per_call)

    def test_small_sample_multiplier_widens_bounds_with_few_clusters(self):
        cases = [PairedCase(f"c{g}-{i}", f"g{g}", "t", {"ref": Observation(True, 10, 1.0, 1, 1),
                 "alt": Observation(i != 0, 1, 1.0, 1, 1)}) for g in range(4) for i in range(10)]
        vectors = {c.case_id: Embedding(SPACE, (1.0, 0.01 * int(c.case_id[-1]))) for c in cases}
        t = ContextualEvidence(cases, "ref", vectors)
        z = ContextualEvidence(cases, "ref", vectors, small_sample=False)
        self.assertGreater(t.assess(None)["alt"].net_upper, z.assess(None)["alt"].net_upper)

    def test_texts_are_optional_but_needed_to_re_encode(self):
        cases, vectors = build_cases()
        bare = [PairedCase(c.case_id, c.cluster, None, c.outcomes) for c in cases]
        ContextualEvidence(bare, "ref", vectors)
        with self.assertRaisesRegex(ValueError, "without text"):
            asyncio.run(ContextualEvidence.encode(bare, None, reference="ref"))

    def test_observation_validation(self):
        with self.assertRaises(ValueError):
            Observation(1, 10, 1.0)
        with self.assertRaises(ValueError):
            Observation(True, 10, 1.0, calls=0)


class Adapter:
    def __init__(self):
        self.executed = []

    def prepare(self, profile, call, limit):
        return Prepared({"model": profile.revision}, 100)

    async def execute(self, wire, profile, attempt_id):
        self.executed.append(profile.id)
        return ServingReceipt("ok", 5, (profile.id, profile.revision))


IDENTITIES = {"ref": InferenceConfig("messages", "r", "output_config.effort", "max"),
              "alt": InferenceConfig("messages", "a", "output_config.effort", "medium")}


def evidence_for(cases, reference, vectors, **options):
    return ContextualEvidence(cases, reference, vectors, identities=IDENTITIES, **options)


class EngineTests(unittest.IsolatedAsyncioTestCase):
    OPTIONS = (Neighborhood(), Neighborhood(30))

    def setUp(self):
        self.adapter = Adapter()
        ref = ModelProfile("ref", "r", max_input_tokens=10000, max_output_tokens=1000, input_price=1_000_000,
                           output_price=10_000_000, capabilities={"tools"},
                           execution=InferenceConfig("messages", "r", "output_config.effort", "max"))
        alt = ModelProfile("alt", "a", max_input_tokens=10000, max_output_tokens=1000, input_price=100_000,
                           output_price=1_000_000, capabilities={"tools"},
                           execution=InferenceConfig("messages", "a", "output_config.effort", "medium"))
        self.deployments = (Deployment(ref, self.adapter), Deployment(alt, self.adapter))
        cases, vectors = build_cases()
        self.evidence = evidence_for(cases, "ref", vectors)

    def engine(self, evidence=None, calibrate=True, deployments=None, preferences=None, **options):
        app = GeneralistEngine(deployments or self.deployments, reference="ref", max_output_tokens=100,
                               preferences=preferences or Preferences(mode="savings", max_net_loss=0.05),
                               contextual=evidence, **options)
        if evidence is not None and calibrate:
            app.calibrate(lambda case: "Fix the bug.", neighborhoods=self.OPTIONS)
        return app

    def test_calibration_prefers_local_evidence_when_tasks_differ(self):
        app = self.engine(self.evidence)
        cal = app.calibration
        self.assertEqual(cal.policy, "k=30")
        self.assertTrue(app.needs_features)
        self.assertEqual(cal.scores["k=30"].acceptance, 1.0)
        self.assertEqual(cal.scores["k=30"].scored, 64)
        self.assertAlmostEqual(cal.scores["k=30"].cost_per_workflow, (5 * 100 + 3 * 1000) / 8)
        # The global rule cannot clear the margin on these tasks, so it keeps the reference everywhere.
        self.assertAlmostEqual(cal.scores["global"].cost_per_workflow, 1000)
        self.assertTrue(cal.scores["reference"].passed)

    def test_decision_model_cost_can_make_the_reference_the_better_policy(self):
        app = GeneralistEngine(self.deployments, reference="ref", max_output_tokens=100,
                               preferences=Preferences(mode="savings", max_net_loss=0.05), contextual=self.evidence)
        cal = app.calibrate(lambda case: "Fix the bug.", neighborhoods=self.OPTIONS, decision_cost_microusd=1000)
        self.assertEqual(cal.policy, "reference")
        self.assertFalse(app.needs_features)
        d = app.decide("Fix the bug.", Session("s"), budget=10**9)
        self.assertEqual(d.profile.id, "ref")
        self.assertEqual(d.excluded["alt"], "calibration_kept_reference")

    def test_a_local_policy_must_beat_the_simpler_one_by_more_than_noise(self):
        # 'alt' saves almost nothing on easy tasks and its saving changes sign from cluster to cluster.
        cases, vectors = build_cases()
        noisy = [PairedCase(c.case_id, c.cluster, c.text, dict(c.outcomes, alt=Observation(
            c.outcomes["alt"].accepted, 997 if int(c.cluster[1:]) % 2 == 0 else 1002, 2.0, 1, 40)))
            for c in cases]
        # Expected-value ranking, so the local policy does save its few micro-dollars: the one-SE rule, not the
        # pessimistic ranking, is what must keep the reference here.
        app = self.engine(evidence_for(noisy, "ref", vectors),
                          preferences=Preferences(mode="savings", max_net_loss=0.05, ranking="expected"))
        cal = app.calibration
        self.assertLess(cal.scores["k=30"].loss, cal.scores["reference"].loss)
        self.assertGreater(cal.scores["reference"].loss_gap_se, 0)
        self.assertEqual(cal.policy, "reference")

    def test_thin_evidence_keeps_the_reference_instead_of_failing(self):
        cases, vectors = build_cases()
        app = GeneralistEngine(self.deployments, reference="ref", max_output_tokens=100,
                               preferences=Preferences(mode="savings", max_net_loss=0.05),
                               contextual=evidence_for(cases, "ref", vectors, min_clusters=7))
        cal = app.calibrate(lambda case: "Fix the bug.", neighborhoods=(Neighborhood(5),))
        self.assertEqual(cal.policy, "reference")
        d = app.decide("Fix the bug.", Session("s"), budget=10**9)
        self.assertEqual(d.profile.id, "ref")

    def test_an_unmeasured_choice_counts_as_a_failure(self):
        # 'alt' looks perfect where measured but was measured on only some tasks.
        cases, vectors = build_cases(hard=0, easy=6)
        partial = [PairedCase(c.case_id, c.cluster, c.text, c.outcomes if not c.case_id.endswith("-5")
                              else {"ref": c.outcomes["ref"]}) for c in cases]
        app = GeneralistEngine(self.deployments, reference="ref", max_output_tokens=100,
                               preferences=Preferences(mode="savings", max_net_loss=0.05),
                               contextual=evidence_for(partial, "ref", vectors, min_coverage=0.5))
        cal = app.calibrate(lambda case: "Fix the bug.", neighborhoods=(Neighborhood(),))
        score = cal.scores["global"]
        self.assertEqual((score.scored, score.unmeasured), (48, 8))
        self.assertAlmostEqual(score.acceptance, 40 / 48)
        self.assertFalse(score.passed)

    def test_calibration_discovers_a_single_rule_when_everyone_agrees(self):
        cases, vectors = build_cases(hard=0, easy=6)
        app = self.engine(evidence_for(cases, "ref", vectors))
        self.assertEqual(app.calibration.policy, "global")
        self.assertFalse(app.needs_features)
        self.assertEqual(app.decide("Fix the bug.", Session("s"), budget=10**9).profile.id, "alt")

    def test_easy_task_switches_and_hard_task_keeps_reference(self):
        app = self.engine(self.evidence)
        easy = app.decide("Fix the bug.", Session("s"), budget=10**9, features=Embedding(SPACE, (1.0, 0.0)))
        hard = app.decide("Fix the bug.", Session("s"), budget=10**9, features=Embedding(SPACE, (0.0, 1.0)))
        self.assertEqual(easy.profile.id, "alt")
        self.assertEqual(easy.estimates["alt"].evidence, "contextual_paired")
        self.assertAlmostEqual(easy.estimates["alt"].cost, 100)
        self.assertEqual(hard.profile.id, "ref")
        self.assertEqual(hard.excluded["alt"], "estimated_quality_risk")

    def test_session_recipe_keeps_the_choice_on_later_turns(self):
        app = self.engine(self.evidence)
        easy = Embedding(SPACE, (1.0, 0.0))
        first = app.decide("Fix the bug.", Session("s"), budget=10**9, features=easy)
        later = app.decide("Now run the tests and finish.", Session("s", last=("alt", "a", self.deployments[1].profile.execution)),
                           budget=10**9, features=easy, allowed={first.profile.id, "ref"})
        self.assertEqual((first.profile.id, later.profile.id), ("alt", "alt"))

    def test_unknown_output_tokens_do_not_block_observed_costs(self):
        cases, vectors = build_cases()
        blind = [PairedCase(c.case_id, c.cluster, c.text, dict(c.outcomes, alt=Observation(
            c.outcomes["alt"].accepted, 100, 2.0))) for c in cases]
        app = self.engine(evidence_for(blind, "ref", vectors))
        d = app.decide("Fix the bug.", Session("s"), budget=10**9, features=Embedding(SPACE, (1.0, 0.0)))
        self.assertEqual(d.profile.id, "alt")
        self.assertIsNone(d.estimates["alt"].output_tokens)

    def test_without_contextual_evidence_or_calibration_the_engine_is_unchanged(self):
        for app in (self.engine(), self.engine(self.evidence, calibrate=False)):
            d = app.decide("Fix the bug.", Session("s"), budget=10**9)
            self.assertEqual(d.profile.id, "ref")
            self.assertEqual(d.reason, "abstained_insufficient_evidence")

    def test_candidate_without_contextual_evidence_is_excluded(self):
        extra = ModelProfile("new", "n", max_input_tokens=10000, max_output_tokens=1000, input_price=1, output_price=1,
                             capabilities={"tools"}, execution=InferenceConfig("messages", "n", "output_config.effort", "low"))
        app = self.engine(self.evidence, deployments=self.deployments + (Deployment(extra, self.adapter),))
        d = app.decide("Fix the bug.", Session("s"), budget=10**9, features=Embedding(SPACE, (1.0, 0.0)))
        self.assertEqual(d.excluded["new"], "insufficient_contextual_evidence")
        self.assertEqual(d.profile.id, "alt")

    def test_evidence_must_match_the_registered_identity(self):
        cases, vectors = build_cases()
        with self.assertRaisesRegex(ValueError, "measured identity"):
            self.engine(ContextualEvidence(cases, "ref", vectors))
        wrong = dict(IDENTITIES, alt=InferenceConfig("messages", "a", "output_config.effort", "low"))
        with self.assertRaisesRegex(ValueError, "another model, effort"):
            self.engine(ContextualEvidence(cases, "ref", vectors, identities=wrong))
        revised = dict(IDENTITIES, alt=InferenceConfig("messages", "a-v2", "output_config.effort", "medium"))
        with self.assertRaisesRegex(ValueError, "another model, effort"):
            self.engine(ContextualEvidence(cases, "ref", vectors, identities=revised))

    def test_token_evidence_is_repriced_with_host_tariffs(self):
        cases, vectors = build_cases()
        tokens = [PairedCase(c.case_id, c.cluster, None, {k: Observation(
            o.accepted, None, o.seconds, o.calls, output_tokens=1_000, input_tokens=10_000,
            cache_read_tokens=0) for k, o in c.outcomes.items()}) for c in cases]
        unpriced = evidence_for(tokens, "ref", vectors)
        with self.assertRaisesRegex(ValueError, "reprice"):
            self.engine(unpriced)
        priced = unpriced.reprice({d.profile.id: d for d in self.deployments})
        # ref: 10k input at 1 USD/M + 1k output at 10 USD/M = 0.02 USD; alt: a tenth of that
        self.assertEqual(priced.cases[0].outcomes["ref"].cost_microusd, 20_000)
        self.assertEqual(priced.cases[0].outcomes["alt"].cost_microusd, 2_000)
        self.assertEqual(self.engine(priced).calibration.policy, "k=30")

    def test_unpriced_evidence_explains_itself(self):
        cases, vectors = build_cases()
        tokens = [PairedCase(c.case_id, c.cluster, None, {k: Observation(
            o.accepted, None, o.seconds, output_tokens=10, input_tokens=10) for k, o in c.outcomes.items()})
            for c in cases]
        with self.assertRaisesRegex(ValueError, "reprice it with your tariffs"):
            evidence_for(tokens, "ref", vectors).assess(None)

    def test_evidence_can_be_renamed_to_host_profile_ids(self):
        cases, vectors = build_cases()
        renamed = evidence_for(cases, "ref", vectors).rename({"ref": "premium", "alt": "standard"})
        self.assertEqual((renamed.reference, renamed.configs), ("premium", ("premium", "standard")))
        self.assertEqual(set(renamed.identities), {"premium", "standard"})
        with self.assertRaisesRegex(ValueError, "reference"):
            renamed.rename({"standard": "x"})

    def test_configuration_errors(self):
        with self.assertRaisesRegex(ValueError, "require contextual evidence"):
            self.engine().decide("x", Session("s"), budget=10**9, features=Embedding(SPACE, (1.0, 0.0)))
        with self.assertRaisesRegex(ValueError, "calibration requires"):
            self.engine().calibrate(lambda case: "x")
        with self.assertRaisesRegex(ValueError, "calibrate the contextual evidence"):
            self.engine(self.evidence, calibrate=False).decide(
                "x", Session("s"), budget=10**9, features=Embedding(SPACE, (1.0, 0.0)))
        with self.assertRaisesRegex(ValueError, "needs task features"):
            self.engine(self.evidence).decide("x", Session("s"), budget=10**9)
        with self.assertRaisesRegex(ValueError, "distinct Neighborhood"):
            self.engine(self.evidence, calibrate=False).calibrate(lambda case: "x", neighborhoods=(Neighborhood(),) * 2)
        cases, vectors = build_cases()
        with self.assertRaisesRegex(ValueError, "another reference"):
            self.engine(evidence_for(cases, "alt", vectors))
        with self.assertRaisesRegex(ValueError, "ContextualEvidence"):
            self.engine(object(), calibrate=False)

    async def test_serve_dispatches_the_contextual_choice(self):
        with TemporaryDirectory() as d:
            ledger = SessionBudgetLedger(Path(d) / "ledger")
            ledger.create_session("s", 10**9)
            choice, receipt, state = await self.engine(self.evidence).serve(
                "Fix the bug.", session=Session("s"), ledger=ledger, attempt_id="1",
                features=Embedding(SPACE, (1.0, 0.0)))
            self.assertEqual(choice.profile.id, "alt")
            self.assertEqual(self.adapter.executed, ["alt"])
            self.assertEqual(ledger.balance("s").spent, 5)
            self.assertEqual(state.last[0], "alt")


if __name__ == "__main__":
    unittest.main()
