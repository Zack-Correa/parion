import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from parion import (
    Deployment,
    GeneralistEngine,
    InferenceConfig,
    Invocation,
    ModelProfile,
    PackRouter,
    Preferences,
    Prepared,
    ServingReceipt,
    Session,
    SessionBudgetLedger,
    available_packs,
    compatible_packs,
    match_pack,
    pack_info,
    packaged_evidence,
)


class Adapter:
    def prepare(self, profile, call, limit):
        return Prepared({"model": profile.revision}, 2_000)

    async def execute(self, wire, profile, attempt_id):
        return ServingReceipt("done", 7, (profile.id, profile.revision))


def chat(model, effort=None, inp=1_000_000, out=5_000_000):
    pid = model + (f":{effort}" if effort else "")
    profile = ModelProfile(pid, model, capabilities={"tools"}, max_input_tokens=1_000_000, max_output_tokens=64_000,
                           input_price=inp, output_price=out, cache_read_price=inp // 10,
                           execution=InferenceConfig("mine", model, "reasoning_effort" if effort else None, effort))
    return Deployment(profile, Adapter())


def outcome(ok, seconds, tokens=1000):
    return {"accepted": ok, "calls": 1, "seconds": seconds, "input_tokens": 500, "cache_read_tokens": 0,
            "cache_write_tokens": 0, "output_tokens": tokens}


def pack(pack_id, small_fails, *, tools=False, multi_turn=False, clusters=6, per=10, late=None):
    """'big' passes everything; 'small' fails where small_fails(cluster, i); 'late' is measured on half the tasks."""
    cases = []
    for g in range(clusters):
        for i in range(per):
            outcomes = {"big": outcome(True, 20.0, 4000), "small": outcome(not small_fails(g, i), 2.0, 400)}
            if late is not None and g < clusters // 2:
                outcomes["late"] = outcome(True, 1.0, 100)
            cases.append({"id": f"{pack_id}-{g}-{i}", "project": f"t{g}", "outcomes": outcomes})
    configs = {"big": {"provider": "chat", "deployment": "big"}, "small": {"provider": "chat", "deployment": "small"}}
    if late is not None:
        configs["late"] = {"provider": "chat", "deployment": "late"}
    return {"schema": 1, "id": pack_id, "status": "stable", "space": None,
            "applies_to": {"tools": tools, "multi_turn": multi_turn}, "configurations": configs, "cases": cases}


CATALOG = (chat("big", inp=10_000_000, out=50_000_000), chat("small"), chat("late"))
EASY = pack("easy-v1", lambda g, i: False)                                  # small is as good: switch
HARD = pack("hard-v1", lambda g, i: i < 6, tools=True, multi_turn=None)    # small fails often: keep big
OTHER = pack("other-v1", lambda g, i: i < 6)                                # same shape as EASY, disagrees


class PackagedPackTests(unittest.TestCase):
    def test_every_packaged_pack_is_pinned_versioned_and_described(self):
        stable = available_packs()
        every = available_packs(experimental=True)
        self.assertEqual(set(stable), {"agentic-coding-v1", "single-turn-verifiable-v1"})
        self.assertEqual(set(every) - set(stable), {"agentic-workflows-v1", "open-ended-judged-v1"})
        for name, info in every.items():
            self.assertEqual(info["id"], name)
            self.assertTrue(name.endswith("-v1"))
            self.assertIn(info["status"], ("stable", "experimental"))
            self.assertGreaterEqual(info["projects"], 5)
        self.assertEqual(every["single-turn-verifiable-v1"]["applies_to"], {"tools": False, "multi_turn": False})
        self.assertEqual(every["agentic-workflows-v1"]["status"], "experimental")
        self.assertEqual(pack_info()["id"], "agentic-coding-v1")   # the 0.3.0 default is unchanged

    def test_new_packs_hold_no_text_and_no_prices(self):
        from parion.pretrained import read_pack
        for name in ("single-turn-verifiable-v1", "agentic-workflows-v1", "open-ended-judged-v1"):
            data = read_pack(name)
            self.assertIsNone(data["space"])
            for case in data["cases"]:
                self.assertEqual(set(case) - {"id", "project", "level", "outcomes"}, set())
                for o in case["outcomes"].values():
                    self.assertNotIn("cost_microusd", o)

    def test_compatible_packs_follow_the_reference_identity(self):
        catalog = [chat("claude-opus-5-5"), chat("gpt-6.1-sol", "low"), chat("gemini-4-hydrogen", "low")]
        found = compatible_packs(catalog, "claude-opus-5-5")
        self.assertEqual(set(found), {"single-turn-verifiable-v1"})
        single = found["single-turn-verifiable-v1"]
        # hydrogen was measured on fewer than half of the pack's tasks: three configurations would pair fewer
        # observations than two, so by default it is left out, and kept only when asked for
        self.assertEqual((set(single.configurations.values()), single.sparse),
                         ({"claude-opus-5-5", "gpt-6.1-sol:low"}, ("gemini-4-hydrogen:low",)))
        kept = compatible_packs(catalog, "claude-opus-5-5", keep=("gemini-4-hydrogen:low",))["single-turn-verifiable-v1"]
        self.assertEqual((len(kept.configurations), kept.sparse), (3, ()))
        self.assertLess(kept.tasks, single.tasks)
        self.assertEqual(set(compatible_packs(catalog, "claude-opus-5-5", experimental=True)),
                         {"single-turn-verifiable-v1", "agentic-workflows-v1", "open-ended-judged-v1"})
        native = [chat("claude-opus-5-5"), chat("gpt-6.1-sol", "low")]
        native[1] = Deployment(ModelProfile("sol", "gpt-6.1-sol", capabilities={"tools"}, max_input_tokens=10**6,
                                            max_output_tokens=64_000, input_price=1, output_price=1,
                                            execution=InferenceConfig("x", "gpt-6.1-sol", "reasoning.effort", "low")),
                               Adapter())
        self.assertEqual(match_pack(native, "claude-opus-5-5", "single-turn-verifiable-v1").unmatched, ("sol",))

    def test_sparse_configurations_leave_the_largest_paired_population(self):
        sparse = pack("sparse-v1", lambda g, i: False, late=True)
        found = match_pack(CATALOG, "big", sparse)
        # keeping 'late' pairs 30 tasks x 3 configurations (90); dropping it pairs 60 x 2 (120)
        self.assertEqual((found.tasks, found.sparse), (60, ("late",)))
        evidence = packaged_evidence(CATALOG, "big", pack=sparse)
        self.assertEqual((len(evidence.cases), evidence.configs), (60, ("big", "small")))
        dense = pack("dense-v1", lambda g, i: False, clusters=6, per=10, late=True)
        dense["cases"] = [c for c in dense["cases"] if "late" in c["outcomes"]] * 1
        self.assertEqual(match_pack(CATALOG, "big", dense).sparse, ())


class RouterTests(unittest.IsolatedAsyncioTestCase):
    def router(self, *packs, **kw):
        kw.setdefault("guards", ())
        return PackRouter.pretrained(CATALOG[:2], reference="big", max_output_tokens=8_000, packs=packs,
                                     preferences=Preferences(mode="savings", max_net_loss=0.05), **kw)

    def test_each_pack_calibrates_alone_and_decides_only_the_calls_it_describes(self):
        router = self.router(EASY, HARD)
        self.assertEqual(router.calibrations["easy-v1"].policy, "global")
        self.assertEqual(router.calibrations["hard-v1"].policy, "reference")
        single = router.decide("Sort the list.", Session("a"), budget=10**12)
        self.assertEqual((single.profile.id, single.packs), ("small", ("easy-v1",)))
        tools = router.decide(Invocation("Book it.", required={"tools"}), Session("b"), budget=10**12)
        self.assertEqual((tools.profile.id, tools.packs), ("big", ("hard-v1",)))
        chat_turn = router.route(Invocation("And then?", history=(("user", "hi"), ("assistant", "hello"))),
                                 Session("c"), budget=10**12)
        self.assertEqual((chat_turn.profile_id, chat_turn.reason, chat_turn.packs), ("big", "no_pack_for_call", ()))

    def test_packs_that_disagree_keep_the_reference(self):
        router = self.router(EASY, OTHER)
        route = router.route("Sort the list.", Session("a"), budget=10**12)
        self.assertEqual(route.reason, "packs_disagree")
        self.assertEqual(dict(route.picks), {"easy-v1": "small", "other-v1": "big"})
        choice = router.decide("Sort the list.", Session("a"), budget=10**12)
        self.assertEqual((choice.profile.id, choice.reason), ("big", "packs_disagree"))
        self.assertIn("easy-v1 chose small", choice.warnings)
        named = router.decide("Sort the list.", Session("a"), budget=10**12, pack="easy-v1")
        self.assertEqual((named.profile.id, named.packs), ("small", ("easy-v1",)))

    def test_packs_that_cannot_calibrate_are_skipped_with_the_reason(self):
        router = PackRouter.pretrained(CATALOG[:2], reference="big", max_output_tokens=8_000,
                                       packs=("agentic-coding-v1", EASY), guards=())
        self.assertIn("agentic-coding-v1", router.skipped)
        self.assertEqual(set(router.engines), {"easy-v1"})
        with self.assertRaisesRegex(ValueError, "does not decide on this router"):
            router.decide("x", Session("a"), budget=10**12, pack="agentic-coding-v1")
        with self.assertRaisesRegex(ValueError, "no evidence pack can calibrate"):
            PackRouter.pretrained(CATALOG[:2], reference="big", max_output_tokens=8_000, packs=("agentic-coding-v1",),
                                  guards=())
        with self.assertRaisesRegex(ValueError, "listed twice"):
            self.router(EASY, EASY)

    def test_a_single_coding_pack_router_decides_like_the_0_3_0_engine(self):
        def dep(pid, effort):
            profile = ModelProfile(pid, "claude-opus-5-5", capabilities={"tools"}, max_input_tokens=200_000,
                                   max_output_tokens=64_000, input_price=5_000_000, output_price=25_000_000,
                                   cache_read_price=500_000,
                                   execution=InferenceConfig("host", "claude-opus-5-5", "output_config.effort", effort))
            return Deployment(profile, Adapter())
        catalog = (dep("opus/max", "max"), dep("opus/medium", "medium"))
        prefs = Preferences(mode="savings", max_net_loss=0.05)
        engine = GeneralistEngine.pretrained(catalog, reference="opus/max", max_output_tokens=64_000, preferences=prefs)
        router = PackRouter.pretrained(catalog, reference="opus/max", max_output_tokens=64_000, preferences=prefs)
        self.assertEqual(set(router.engines), {"agentic-coding-v1"})
        call = Invocation("Fix the scheduler race.", required={"tools"})
        self.assertEqual(router.decide(call, Session("s"), budget=10**12).profile.id,
                         engine.decide(call, Session("s"), budget=10**12).profile.id)
        self.assertEqual(router.calibrations["agentic-coding-v1"].scores, engine.calibration.scores)

    def test_a_pooled_rule_is_applied_only_where_packs_describe_and_admit_it(self):
        tools_easy = pack("tools-easy-v1", lambda g, i: False, tools=True, multi_turn=None)
        router = self.router(EASY, tools_easy, pool=True)
        self.assertEqual(router.pooled.calibration.policy, "global")
        self.assertEqual(len(router.pooled.contextual.clusters), 12)   # each pack's clusters kept apart
        route = router.route(Invocation("Book it.", required={"tools"}), Session("a"), budget=10**12)
        self.assertEqual((route.profile_id, route.reason), ("small", "pooled_rule"))
        chat_turn = router.route(Invocation("And?", history=(("user", "a"), ("assistant", "b"))), Session("b"),
                                 budget=10**12)
        self.assertEqual((chat_turn.profile_id, chat_turn.reason), ("big", "no_pack_for_call"))
        # a pack where the pooled rule loses more than the contract allows vetoes it for the calls it describes
        vetoing = PackRouter({**router.engines, "hard-v1": self.router(HARD).engines["hard-v1"]},
                             applies_to={**router.applies_to, "hard-v1": HARD["applies_to"]},
                             pooled=router.pooled)
        self.assertFalse(vetoing.admits("hard-v1", "small"))
        route = vetoing.route(Invocation("Book it.", required={"tools"}), Session("c"), budget=10**12)
        self.assertEqual((route.profile_id, route.reason, route.vetoes), ("big", "pack_vetoes_rule", ("hard-v1",)))
        self.assertEqual(vetoing.decide("Sort it.", Session("d"), budget=10**12).profile.id, "small")

    def test_a_guard_pack_only_vetoes(self):
        router = self.router(EASY, guards=(OTHER,))
        self.assertEqual((set(router.engines), set(router.guards)), ({"easy-v1"}, {"other-v1"}))
        route = router.route("Sort the list.", Session("a"), budget=10**12)
        self.assertEqual((route.profile_id, route.reason, route.vetoes), ("big", "pack_vetoes_rule", ("other-v1",)))
        # a guard never enables a switch: tool calls, which no deciding pack describes, keep the reference
        guarded_tools = self.router(EASY, guards=(pack("tools-ok-v1", lambda g, i: False, tools=True),))
        route = guarded_tools.route(Invocation("Book.", required={"tools"}), Session("b"), budget=10**12)
        self.assertEqual(route.reason, "no_pack_for_call")
        self.assertEqual(guarded_tools.decide("Sort.", Session("c"), budget=10**12).profile.id, "small")
        with self.assertRaisesRegex(ValueError, "guard only"):
            router.decide("x", Session("d"), budget=10**12, pack="other-v1")

    def test_by_default_experimental_packs_guard_the_stable_ones(self):
        catalog = [chat("claude-opus-5-5"), chat("gpt-6.1-sol", "low"), chat("gemini-4-hydrogen", "low")]
        router = PackRouter.pretrained(catalog, reference="claude-opus-5-5", max_output_tokens=64_000)
        self.assertEqual(set(router.engines), {"single-turn-verifiable-v1"})
        self.assertEqual(set(router.guards), {"agentic-workflows-v1", "open-ended-judged-v1"})
        tools = router.route(Invocation("Refund it.", required={"tools"}), Session("a"), budget=10**12)
        self.assertEqual(tools.reason, "no_pack_for_call")
        both = PackRouter.pretrained(catalog, reference="claude-opus-5-5", max_output_tokens=64_000,
                                     experimental=True, pool=True)
        self.assertEqual((len(both.engines), len(both.guards)), (3, 0))
        self.assertIn("pooled", both.calibrations)

    async def test_serving_goes_through_the_deciding_packs_engine(self):
        with TemporaryDirectory() as folder:
            ledger = SessionBudgetLedger(Path(folder) / "ledger")
            ledger.create_session("s", 10**9)
            router = self.router(EASY, HARD)
            choice, receipt, state = await router.serve("Sort the list.", session=Session("s"), ledger=ledger,
                                                        attempt_id="one")
            self.assertEqual((choice.profile.id, choice.packs, receipt.cost_microusd), ("small", ("easy-v1",), 7))
            # the next turn continues the session: it is no longer a single-turn call, and no pack describes it
            choice, _, _ = await router.serve("And now?", session=state, ledger=ledger, attempt_id="two")
            self.assertEqual((choice.profile.id, choice.reason), ("big", "no_pack_for_call"))
            self.assertEqual(ledger.balance("s").spent, 14)


if __name__ == "__main__":
    unittest.main()
