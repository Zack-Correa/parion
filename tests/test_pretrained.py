import unittest

from parion import (
    Deployment,
    GeneralistEngine,
    InferenceConfig,
    ModelProfile,
    Preferences,
    Prepared,
    Session,
    pack_info,
    packaged_evidence,
)


class Adapter:
    def prepare(self, profile, call, limit):
        return Prepared({"model": profile.revision}, 2_000)


def deployment(profile_id, model, effort, input_price=5_000_000, output_price=25_000_000, cache_read=500_000,
               key="output_config.effort"):
    profile = ModelProfile(profile_id, model, capabilities={"tools"}, max_input_tokens=200_000,
                           max_output_tokens=64_000, input_price=input_price, output_price=output_price,
                           cache_read_price=cache_read, execution=InferenceConfig("host", model, key, effort))
    return Deployment(profile, Adapter())


ANTHROPIC = (
    deployment("opus/max", "claude-opus-5-5", "max"),
    deployment("opus/medium", "claude-opus-5-5", "medium"),
)


class PackTests(unittest.TestCase):
    def test_pack_is_verified_and_describes_its_coverage(self):
        info = pack_info()
        self.assertEqual((info["tasks"], info["projects"]), (196, 14))
        self.assertEqual(info["space"], "parion-software-task-v1@jev-1.14.0")
        self.assertEqual(len(info["configurations"]), 6)

    def test_deployments_match_by_exact_identity_and_are_repriced(self):
        unmatched = deployment("opus/high", "claude-opus-5-5", "high")
        evidence = packaged_evidence(ANTHROPIC + (unmatched,), "opus/max")
        self.assertEqual(evidence.configs, ("opus/max", "opus/medium"))
        self.assertEqual(evidence.reference, "opus/max")
        cheaper = packaged_evidence((deployment("opus/max", "claude-opus-5-5", "max", 1_000_000, 5_000_000,
                                                100_000), ANTHROPIC[1]), "opus/max")
        first = evidence.cases[0].outcomes["opus/max"].cost_microusd
        self.assertGreater(first, cheaper.cases[0].outcomes["opus/max"].cost_microusd)

    def test_unknown_reference_and_missing_tariffs_are_refused(self):
        with self.assertRaisesRegex(ValueError, "matches no configuration"):
            packaged_evidence((deployment("opus/high", "claude-opus-5-5", "high"),), "opus/high")
        no_cache = deployment("opus/max", "claude-opus-5-5", "max", cache_read=None)
        with self.assertRaisesRegex(ValueError, "cache-read tariff"):
            packaged_evidence((no_cache, ANTHROPIC[1]), "opus/max")


class PretrainedEngineTests(unittest.TestCase):
    def test_clean_install_calibrates_offline_and_decides_without_features(self):
        engine = GeneralistEngine.pretrained(ANTHROPIC, reference="opus/max", max_output_tokens=64_000,
                                             preferences=Preferences(mode="savings", max_net_loss=0.05))
        self.assertEqual(engine.calibration.policy, "global")
        self.assertFalse(engine.needs_features)
        self.assertEqual(set(engine.calibration.scores), {"reference", "global"})
        choice = engine.decide("Fix the race in the job scheduler.", Session("s"), budget=10**12)
        self.assertEqual(choice.profile.id, "opus/medium")
        self.assertEqual(choice.estimates["opus/medium"].evidence, "contextual_paired")

    def test_a_strict_contract_can_keep_the_reference(self):
        engine = GeneralistEngine.pretrained(ANTHROPIC, reference="opus/max", max_output_tokens=64_000,
                                             preferences=Preferences(mode="savings", max_net_loss=0.01))
        self.assertEqual(engine.calibration.policy, "reference")
        self.assertEqual(engine.decide("Fix it.", Session("s"), budget=10**12).profile.id, "opus/max")

    def test_per_task_policies_compete_only_with_the_packaged_decision_space(self):
        with self.assertRaisesRegex(ValueError, "packaged vectors"):
            GeneralistEngine.pretrained(ANTHROPIC, reference="opus/max", max_output_tokens=64_000,
                                        decision_space="other@model")
        engine = GeneralistEngine.pretrained(ANTHROPIC, reference="opus/max", max_output_tokens=64_000,
                                             decision_space=pack_info()["space"], decision_cost_microusd=35)
        self.assertIn("k=20", engine.calibration.scores)


if __name__ == "__main__":
    unittest.main()
