import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from parion import Request
from test_knowledge import profiles, setup


class HistoryReportTests(unittest.TestCase):
    def test_paired_losses_and_estimated_tariff_on_all_submissions(self):
        opt = setup(catalog=profiles("gpt-5.6-luna"))
        before = opt.report()
        report = opt.report(include_history=True)
        history = report.pop("history")
        self.assertEqual(report, before)
        pair = history["registration"]
        self.assertEqual((pair["cases"], pair["groups"], pair["losses"], pair["gains"]), (6, 2, 2, 0))
        low = pair["arms"]["low"]
        self.assertEqual(low["accepted"], 4)
        self.assertEqual(low["estimated_microusd_per_accept"], (22778 * 100 + 4486 * 300) / 4e6)
        self.assertIn("low lost 2", opt.report(text=True, include_history=True))
        self.assertEqual(opt.select(Request("patch")).profile.id, "high")
        self.assertEqual(opt.export_evidence()["outcomes"], {})

    def test_missing_or_ambiguous_tariff_and_unsupported_identity(self):
        high, low = profiles()
        for opt in (setup(catalog=(high, replace(low, cache_read_price=None))),
                    setup(candidates=[low, replace(low, id="duplicate")])):
            self.assertIsNone(opt.report(include_history=True)["history"]["registration"]
                              ["arms"]["low"]["estimated_microusd_per_accept"])
        self.assertIsNone(setup(catalog=profiles(provider="elsewhere")).report(
            include_history=True)["history"]["registration"])

    def test_opt_out_and_normal_report_isolation(self):
        with patch("parion.knowledge._local_report", side_effect=AssertionError("unexpected file read")):
            self.assertNotIn("history", setup().report())
            opt = setup(use_bundled_evidence=False)
            self.assertEqual(opt.report(include_history=True)["history"]["local_report"]["status"], "disabled")
            with self.assertRaises(ValueError):
                opt.report(include_history=1)

    def test_provisioned_report_is_lazy_isolated_and_read_only_in_every_mode(self):
        optimizers = [setup(mode) for mode in ("report_only", "conservative", "exploratory", "best_effort")]
        expected = ["high", "high", "high", "low"]
        catalog = {"schema": 1, "role": "report_only", "classification": "private",
                   "summary": ["Synthetic offline comparison."], "sections": {"sample": {"accepted": 3}}}
        with tempfile.TemporaryDirectory() as tmp, patch("parion.knowledge.files", return_value=Path(tmp)):
            data = Path(tmp) / "data"
            data.mkdir()
            def write(pack):
                raw = json.dumps(pack).encode()
                (data / "local-report-v1.json").write_bytes(raw)
                (data / "local-report-v1.sha256").write_text(hashlib.sha256(raw).hexdigest())
            self.assertEqual(optimizers[0].report(include_history=True)["history"]["local_report"]["status"], "absent")
            write(catalog)
            for opt, selected in zip(optimizers, expected):
                study = opt.report(include_history=True)["history"]["local_report"]
                self.assertEqual(study["catalog"], catalog)
                self.assertIn("Synthetic offline comparison.", opt.report(include_history=True, text=True))
                self.assertEqual(opt.select(Request("patch")).profile.id, selected)
                self.assertEqual(opt.export_evidence()["outcomes"], {})
            for invalid in (dict(catalog, schema=True), dict(catalog, role="execute"), []):
                write(invalid)
                self.assertEqual(optimizers[0].report(include_history=True)["history"]["local_report"]["status"], "invalid")
            write(catalog)
            (data / "local-report-v1.json").write_bytes(b"{}")
            self.assertEqual(optimizers[0].report(include_history=True)["history"]["local_report"]["status"], "invalid")
            (data / "local-report-v1.sha256").unlink()
            self.assertEqual(optimizers[0].report(include_history=True)["history"]["local_report"]["status"], "invalid")
