import gzip
import json
import tempfile
import unittest
from pathlib import Path

from parion import (
    Deployment,
    Embedding,
    GeneralistEngine,
    InferenceConfig,
    ModelProfile,
    Preferences,
    Prepared,
    Session,
    pack_info,
    packaged_evidence,
    read_pack,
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


def external_pack(projects=6, per_project=8, vectors=False):
    """A small measured pack in the export layout: 'big' always passes, 'small' fails on project p0."""
    cases = []
    for p in range(projects):
        for i in range(per_project):
            outcome = lambda ok, out: {"accepted": ok, "calls": 1, "seconds": out / 100, "input_tokens": 500,
                                       "cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": out}
            case = {"id": f"t{p}-{i}", "project": f"p{p}", "text": f"task {p} {i}",
                    "outcomes": {"big": outcome(True, 2000), "small": outcome(p != 0 or i % 2 == 0, 300)}}
            if vectors:
                case["vector"] = [1.0 if p == 0 else 0.1, 0.5 + i / 100]
            cases.append(case)
    return {"schema": 1, "id": "test-pack", "space": "test@space" if vectors else None,
            "configurations": {"big": {"provider": "chat", "deployment": "big-model"},
                               "small": {"provider": "chat", "deployment": "small-model"}},
            "cases": cases}


def chat(profile_id, model, output_price):
    profile = ModelProfile(profile_id, model, capabilities={"tools"}, max_input_tokens=200_000,
                           max_output_tokens=64_000, input_price=1_000_000, output_price=output_price,
                           cache_read_price=100_000, execution=InferenceConfig("chat", model))
    return Deployment(profile, Adapter())


CHAT = (chat("big", "big-model", 20_000_000), chat("small", "small-model", 2_000_000))


class ExternalPackTests(unittest.TestCase):
    def test_a_pack_file_without_vectors_calibrates_global_policies(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "pack.json.gz").write_bytes(gzip.compress(json.dumps(external_pack()).encode()))
        info = pack_info(folder / "pack.json.gz")
        self.assertEqual((info["tasks"], info["projects"], info["space"]), (48, 6, None))
        engine = GeneralistEngine.pretrained(CHAT, reference="big", max_output_tokens=4_000,
                                             pack=folder / "pack.json.gz")
        self.assertIn(engine.calibration.policy, ("reference", "global"))

    def test_supplied_vectors_replace_the_packs_features(self):
        pack = external_pack()
        vectors = {c["id"]: Embedding("mine@v1", (1.0, float(c["project"] == "p0"))) for c in pack["cases"]}
        evidence = packaged_evidence(CHAT, "big", pack=pack, vectors=vectors)
        self.assertEqual(evidence.space, "mine@v1")
        with self.assertRaisesRegex(ValueError, "no vector"):
            packaged_evidence(CHAT, "big", pack=pack, vectors=dict(list(vectors.items())[:3]))

    def test_malformed_packs_are_refused(self):
        bad = external_pack(vectors=True)
        del bad["cases"][0]["vector"]
        with self.assertRaisesRegex(ValueError, "has no vector"):
            read_pack(bad)
        bad = external_pack()
        del bad["cases"][0]["outcomes"]["big"]["output_tokens"]
        with self.assertRaisesRegex(ValueError, "output_tokens"):
            read_pack(bad)
        with self.assertRaisesRegex(ValueError, "schema"):
            read_pack({"schema": 2})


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
        with self.assertRaisesRegex(ValueError, "evidence vectors are in"):
            GeneralistEngine.pretrained(ANTHROPIC, reference="opus/max", max_output_tokens=64_000,
                                        decision_space="other@model")
        engine = GeneralistEngine.pretrained(ANTHROPIC, reference="opus/max", max_output_tokens=64_000,
                                             decision_space=pack_info()["space"], decision_cost_microusd=35)
        self.assertIn("k=20", engine.calibration.scores)


if __name__ == "__main__":
    unittest.main()
