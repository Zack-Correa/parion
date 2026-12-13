"""Offline contract for shipped informational evidence."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from parion import (InferenceConfig, InferenceOptimizer, ModelProfile, OptimizationPolicy,
                    Outcome, Request, Workload)
from parion import bundled


def profile(identifier, effort, revision="gpt-5.6-sol", **kwargs):
    execution = InferenceConfig("personal-codex", "gpt-5.6-sol", "model_reasoning_effort",
                                effort, generation_parameters=kwargs)
    return ModelProfile(identifier, revision, execution=execution)


def optimizer(**kwargs):
    arguments = dict(reference=profile("primary", "high"), candidates=[profile("candidate", "low")],
                     rubric="historical-upstream-tests-v1", workload_scope="private-real-code-token-units-v1")
    return InferenceOptimizer(**(arguments | kwargs))


class BundledEvidenceTests(unittest.TestCase):
    def test_automatic_discovery_and_immutable_diagnostics(self):
        opt = optimizer()
        d = opt.bundled_evidence
        self.assertEqual((d["version"], d["status"], d["historical_recommendation"]),
                         ("1", "informational", "candidate"))
        self.assertEqual(len(d["measurements"]), 4)
        self.assertEqual(d["reason"], "backend_revision_unattested")
        d["measurements"][0].clear()
        self.assertTrue(optimizer().bundled_evidence["measurements"][0])
        self.assertEqual(opt.select(Request("work")).profile.id, "primary")
        self.assertFalse(opt.export_evidence()["outcomes"])

    def test_report_is_not_authority_even_with_exploratory_adoption(self):
        opt = optimizer(policy=OptimizationPolicy(adoption_mode="exploratory", confidence=0))
        self.assertEqual(opt.bundled_evidence["historical_recommendation"], "candidate")
        self.assertEqual(opt.select(Request("work")).profile.id, "primary")
        self.assertFalse(opt.plan["activated"])

    def test_opt_out_never_reads_resources_including_on_restore(self):
        with patch.object(bundled, "_manifest", side_effect=AssertionError("unexpected read")):
            opt = optimizer(use_bundled_evidence=False)
            self.assertEqual(opt.bundled_evidence["status"], "disabled")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "plan.json"
                opt.save_plan(path)
                optimizer(use_bundled_evidence=False).load_plan(path)

    def test_direct_import_and_snapshots_remain_independent(self):
        opt = optimizer()
        opt.add_evidence([Workload("one", "local")], {("one","primary"):Outcome(True, 1, 2)},
                         header=opt.evidence_header(), source="local")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            opt.save_plan(path)
            self.assertNotIn("bundled_evidence", path.read_text())
            dst = optimizer(use_bundled_evidence=False)
            dst.load_plan(path)
            self.assertEqual(opt.plan, dst.plan)
            self.assertEqual(opt.export_evidence()["outcomes"], dst.export_evidence()["outcomes"])

    def test_request_compatibility_is_exact(self):
        for kwargs in [dict(workload_scope="another"), dict(rubric="another"),
                       dict(candidates=[profile("candidate", "low", revision="pinned-other")]),
                       dict(candidates=[profile("candidate", "low", temperature=1)]),
                       dict(candidates=[profile("candidate", "low"), profile("ambiguous", "low")]),
                       dict(reference=profile("ref", "low"), candidates=[profile("other", "high")])]:
            with self.subTest(kwargs=kwargs):
                self.assertIsNone(optimizer(**kwargs).bundled_evidence["historical_recommendation"])

    def test_missing_tampered_and_unknown_schema_fail_closed(self):
        original = bundled.resources.files("parion").joinpath("data", "base-evidence-v1.json")
        duplicate = json.loads(original.read_bytes())
        cells = duplicate["studies"][0]["cells"]
        cells.append(cells[0])
        synthetic = json.loads(original.read_bytes()) | {"classification": "synthetic"}
        for payload in [None, b"changed", b'{"schema":2}', json.dumps(duplicate).encode(),
                        json.dumps(synthetic).encode()]:
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory) / "data"
                folder.mkdir()
                if payload is not None:
                    (folder / "base-evidence-v1.json").write_bytes(payload)
                digest = hashlib.sha256(payload).hexdigest() if payload and payload != b"changed" else bundled._DIGEST
                bundled._manifest.cache_clear()
                try:
                    with patch.object(bundled.resources, "files", return_value=folder.parent), patch.object(bundled, "_DIGEST", digest):
                        opt = optimizer()
                        self.assertEqual(opt.bundled_evidence["status"], "invalid")
                        self.assertEqual(opt.select(Request("work")).profile.id, "primary")
                finally:
                    bundled._manifest.cache_clear()

    def test_manifest_preserves_phases_usage_and_admission_boundary(self):
        pack = bundled._manifest()
        self.assertEqual(pack['qualification'], 'informational_only')
        for study in pack['studies']:
            keys = [(r['split'],r['model'],r['effort']) for r in study['cells']]
            self.assertEqual(len(set(keys)),len(keys))
            self.assertEqual({k[0] for k in keys},{'calibration','holdout'})
        cells=[r for s in pack['studies'] for r in s['cells']]
        self.assertEqual(sum(r['submitted'] for r in cells),93)
        self.assertEqual(sum(r['known_usage'] for r in cells),92)
        self.assertTrue(any(r['accepted'] < r['submitted'] for r in cells))
