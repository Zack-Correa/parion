"""0.3.1rc2: simultaneous selection, alternatives after a veto, preflight reports and portable evidence."""

import unittest

from parion import (
    Deployment,
    Equivalence,
    EquivalenceCheck,
    GeneralistEngine,
    InferenceConfig,
    Invocation,
    ModelProfile,
    Observation,
    PackRouter,
    Preferences,
    Prepared,
    ServingReceipt,
    Session,
    check_equivalence,
    identity_differences,
    match_pack,
    packaged_evidence,
)

UNBOUNDED = 2 ** 62


class Adapter:
    def prepare(self, profile, call, limit):
        return Prepared({"model": profile.revision}, 2_000)

    async def execute(self, wire, profile, attempt_id):
        return ServingReceipt("done", 7, (profile.id, profile.revision))


def chat(model, inp, out, *, provider="mine", key="reasoning_effort", effort=None, pid=None):
    profile = ModelProfile(pid or model, model, capabilities={"tools"}, max_input_tokens=1_000_000,
                           max_output_tokens=64_000, input_price=inp, output_price=out, cache_read_price=inp // 10,
                           execution=InferenceConfig(provider, model, key if effort else None, effort))
    return Deployment(profile, Adapter())


def outcome(ok, seconds, tokens):
    return {"accepted": ok, "calls": 1, "seconds": seconds, "input_tokens": 500, "cache_read_tokens": 0,
            "cache_write_tokens": 0, "output_tokens": tokens}


def build(pack_id, configs, fails, *, clusters, per, tools=False, status="stable"):
    """configs: name -> (seconds, tokens); fails(name, cluster, i) says when a configuration fails."""
    cases = []
    for g in range(clusters):
        for i in range(per):
            cases.append({"id": f"{pack_id}-{g}-{i}", "project": f"t{g}",
                          "outcomes": {k: outcome(not fails(k, g, i), s, t) for k, (s, t) in configs.items()}})
    return {"schema": 1, "id": pack_id, "status": status, "space": None,
            "applies_to": {"tools": tools, "multi_turn": False},
            "configurations": {k: {"provider": "chat", "deployment": k} for k in configs}, "cases": cases}


# A reference, a safe mid-priced alternative, a cheap one that loses about 4% unevenly across clusters, and nine
# poor fillers that only add candidates.
FILLERS = [f"filler{j}" for j in range(9)]
SELECTION = build("selection-v1",
                  {"big": (20.0, 4000), "safe": (8.0, 1500), "lucky": (2.0, 300), **{f: (1.0, 100) for f in FILLERS}},
                  lambda k, g, i: (k == "lucky" and g % 2 == 0 and i < 2) or (k.startswith("filler") and i % 2 == 0),
                  clusters=30, per=25)
SELECTION_CATALOG = (chat("big", 10_000_000, 50_000_000), chat("safe", 2_000_000, 10_000_000),
                     chat("lucky", 500_000, 2_000_000), *(chat(f, 100_000, 500_000) for f in FILLERS))


class SimultaneousSelectionTests(unittest.TestCase):
    def engine(self, **prefs):
        return GeneralistEngine.pretrained(SELECTION_CATALOG, reference="big", max_output_tokens=64_000,
                                           pack=SELECTION, preferences=Preferences(mode="savings", **prefs))

    def serve(self, engine):
        return engine.decide(Invocation("Do it."), Session("s"), budget=UNBOUNDED).profile.id

    def test_per_candidate_bounds_reward_the_lucky_cheap_configuration(self):
        self.assertEqual(self.serve(self.engine(selection="per_candidate", ranking="expected")), "lucky")

    def test_simultaneous_bounds_choose_the_configuration_that_is_safe_for_all_candidates(self):
        engine = self.engine()   # the rc2 defaults
        self.assertEqual(engine.preferences.selection, "simultaneous")
        self.assertEqual(self.serve(engine), "safe")
        found = engine.contextual.assess(None, z=engine.contextual.simultaneous_z())
        plain = engine.contextual.assess(None)
        self.assertGreater(found["lucky"].net_upper, plain["lucky"].net_upper)
        self.assertGreater(found["lucky"].net_upper, 0.06)
        self.assertLess(plain["lucky"].net_upper, 0.06)

    def test_simultaneous_multiplier_grows_with_the_candidates(self):
        ev = self.engine().contextual
        self.assertAlmostEqual(ev.simultaneous_z(["big", "safe"]), 1.96, places=2)
        self.assertGreater(ev.simultaneous_z(), 2.7)

    def test_preferences_validate_the_new_options(self):
        with self.assertRaises(ValueError):
            Preferences(selection="best")
        with self.assertRaises(ValueError):
            Preferences(ranking="optimistic")


# Router: the deciding pack likes 'small' (cheapest) and 'mid'; the guard pack sees 'small' fail and 'mid' pass.
ROUTER_CONFIGS = {"big": (20.0, 4000), "mid": (6.0, 1000), "small": (2.0, 300)}
DECIDING = build("deciding-v1", ROUTER_CONFIGS, lambda k, g, i: False, clusters=8, per=10)
GUARD = build("guard-v1", ROUTER_CONFIGS, lambda k, g, i: k == "small" and i < 4, clusters=8, per=10,
              status="experimental")
ROUTER_CATALOG = (chat("big", 10_000_000, 50_000_000), chat("mid", 1_000_000, 5_000_000), chat("small", 200_000, 1_000_000))


class VetoAlternativeTests(unittest.TestCase):
    def router(self):
        return PackRouter.pretrained(ROUTER_CATALOG, reference="big", max_output_tokens=64_000, packs=[DECIDING],
                                     guards=[GUARD], preferences=Preferences(mode="savings"))

    def test_a_vetoed_rule_is_replaced_by_the_best_rule_every_pack_admits(self):
        router = self.router()
        route = router.route(Invocation("Answer."), Session("s"), budget=UNBOUNDED)
        self.assertEqual(route.picks["deciding-v1"], "small")
        self.assertEqual(route.vetoes, ("guard-v1",))
        self.assertEqual(route.reason, "vetoed_rule_replaced")
        self.assertEqual(route.profile_id, "mid")
        choice = router.decide(Invocation("Answer."), Session("s"), budget=UNBOUNDED)
        self.assertEqual(choice.profile.id, "mid")
        self.assertIn("vetoed_rule_replaced", choice.warnings)

    def test_the_reference_is_kept_when_no_admitted_alternative_remains(self):
        router = self.router()
        route = router.route(Invocation("Answer."), Session("s"), budget=UNBOUNDED, allowed={"big", "small"})
        self.assertEqual(route.reason, "pack_vetoes_rule")
        self.assertEqual(route.profile_id, "big")


class PreflightTests(unittest.TestCase):
    def test_a_switching_policy_reports_its_rule_coverage_and_folds(self):
        engine = GeneralistEngine.pretrained(ROUTER_CATALOG, reference="big", max_output_tokens=64_000, pack=DECIDING,
                                             preferences=Preferences(mode="savings"))
        report = engine.preflight()
        self.assertEqual(report.policy, "global")
        self.assertEqual(dict(report.served), {"small": 80})
        self.assertEqual(report.coverage, 1.0)
        self.assertFalse(report.keeps_reference)
        self.assertEqual(report.global_rule, "small")
        self.assertEqual(dict(report.fold_choices), {"small": 80})
        self.assertEqual(report.fold_divergence, 0.0)

    def test_a_policy_that_keeps_the_reference_says_so_and_why(self):
        hard = build("hard-v1", ROUTER_CONFIGS, lambda k, g, i: k != "big" and i < 5, clusters=8, per=10)
        engine = GeneralistEngine.pretrained(ROUTER_CATALOG, reference="big", max_output_tokens=64_000, pack=hard)
        report = engine.preflight()
        self.assertTrue(report.keeps_reference)
        self.assertEqual(report.coverage, 0.0)
        self.assertEqual(report.global_rule, "big")
        self.assertIn("estimated_quality_risk", report.blocked["small"])
        self.assertTrue(report.reasons)

    def test_router_preflight_covers_every_kind_of_call(self):
        router = PackRouter.pretrained(ROUTER_CATALOG, reference="big", max_output_tokens=64_000, packs=[DECIDING],
                                       guards=[GUARD], preferences=Preferences(mode="savings"))
        report = router.preflight()
        self.assertEqual(set(report.shapes), {"no tools, single turn", "no tools, multi-turn",
                                              "tools, single turn", "tools, multi-turn"})
        self.assertEqual(report.shapes["no tools, single turn"].profile_id, "mid")
        self.assertEqual(report.shapes["tools, single turn"].reason, "no_pack_for_call")
        self.assertFalse(report.keeps_reference)
        self.assertIn("deciding-v1", report.engines)


class PortabilityTests(unittest.TestCase):
    MEASURED = InferenceConfig("chat", "small", "reasoning_effort", "low")
    NATIVE = InferenceConfig("native", "small", "output_config.effort", "low")

    def native_catalog(self):
        small = chat("small", 200_000, 1_000_000, provider="native", key="output_config.effort", effort="low")
        return (chat("big", 10_000_000, 50_000_000), small)

    def portable_pack(self):
        return build("portable-v1", {"big": (20.0, 4000), "small": (2.0, 300)}, lambda k, g, i: False,
                     clusters=6, per=10) | {"configurations": {
                         "big": {"provider": "chat", "deployment": "big"},
                         "small": {"provider": "chat", "deployment": "small", "effort_key": "reasoning_effort",
                                   "effort_value": "low"}}}

    def probes(self, token_scale, seconds_scale=0.5, n=30, agree=True):
        measured = {f"p{i}": Observation(True, None, 2.0, 1, output_tokens=300 + i, input_tokens=500) for i in range(n)}
        native = {f"p{i}": Observation(bool(agree or i % 3), None, 2.0 * seconds_scale, 1,
                                       output_tokens=int((300 + i) * token_scale), input_tokens=500)
                  for i in range(n)}
        return list(measured), measured, native

    def test_a_different_native_effort_is_not_matched_by_name(self):
        found = match_pack(self.native_catalog(), "big", self.portable_pack())
        self.assertIn("small", found.unmatched)
        self.assertEqual(identity_differences(self.MEASURED, self.NATIVE), ("effort", "transport"))

    def test_a_passing_probe_check_ports_the_evidence_and_rescales_latency(self):
        ids, measured, native = self.probes(token_scale=1.05)
        check = check_equivalence(self.MEASURED, self.NATIVE, ids, measured_outcomes=measured, native_outcomes=native)
        self.assertTrue(check.passed, check.reasons)
        self.assertAlmostEqual(check.seconds_ratio, 0.5)
        e = Equivalence(self.MEASURED, self.NATIVE, "small", check)
        found = match_pack(self.native_catalog(), "big", self.portable_pack(), equivalences=[e])
        self.assertEqual(found.configurations, {"big": "big", "small": "small"})
        evidence = packaged_evidence(self.native_catalog(), "big", pack=self.portable_pack(), equivalences=[e])
        self.assertAlmostEqual(evidence.cases[0].outcomes["small"].seconds, 1.0)
        self.assertEqual(evidence.identities["small"], self.NATIVE)
        engine = GeneralistEngine.pretrained(self.native_catalog(), reference="big", max_output_tokens=64_000,
                                             pack=self.portable_pack(), equivalences=[e])
        self.assertEqual(engine.decide(Invocation("Go."), Session("s"), budget=UNBOUNDED).profile.id, "small")

    def test_effort_that_behaves_differently_fails_the_check(self):
        ids, measured, native = self.probes(token_scale=2.0)
        check = check_equivalence(self.MEASURED, self.NATIVE, ids, measured_outcomes=measured, native_outcomes=native)
        self.assertFalse(check.passed)
        self.assertTrue(any("output-token ratio" in r for r in check.reasons))
        with self.assertRaises(ValueError):
            Equivalence(self.MEASURED, self.NATIVE, "small", check)

    def test_disagreeing_verdicts_fail_the_check(self):
        ids, measured, native = self.probes(token_scale=1.0, agree=False)
        check = check_equivalence(self.MEASURED, self.NATIVE, ids, measured_outcomes=measured, native_outcomes=native)
        self.assertFalse(check.passed)
        self.assertTrue(any("acceptance agrees" in r for r in check.reasons))

    def test_another_model_or_parameters_can_never_be_made_equivalent(self):
        ids, measured, native = self.probes(token_scale=1.0)
        other = InferenceConfig("native", "small-2", "output_config.effort", "low")
        check = check_equivalence(self.MEASURED, other, ids, measured_outcomes=measured, native_outcomes=native)
        self.assertFalse(check.passed)
        self.assertTrue(any("different model" in r for r in check.reasons))
        fake = EquivalenceCheck(True, 30, 1.0, (0.95, 1.05), 1.0, 1.0)
        with self.assertRaises(ValueError):
            Equivalence(self.MEASURED, other, "small", fake)
        warm = InferenceConfig("native", "small", "output_config.effort", "low", generation_parameters={"temperature": 1})
        with self.assertRaises(ValueError):
            Equivalence(self.MEASURED, warm, "small", fake)

    def test_too_few_probes_fail(self):
        ids, measured, native = self.probes(token_scale=1.0, n=8)
        check = check_equivalence(self.MEASURED, self.NATIVE, ids, measured_outcomes=measured, native_outcomes=native)
        self.assertFalse(check.passed)

    def test_an_equivalence_checked_for_another_native_identity_is_refused(self):
        ids, measured, native = self.probes(token_scale=1.0)
        check = check_equivalence(self.MEASURED, self.NATIVE, ids, measured_outcomes=measured, native_outcomes=native)
        e = Equivalence(self.MEASURED, InferenceConfig("native", "small", "output_config.effort", "medium"), "small", check)
        with self.assertRaises(ValueError):
            match_pack(self.native_catalog(), "big", self.portable_pack(), equivalences=[e])


if __name__ == "__main__":
    unittest.main()
