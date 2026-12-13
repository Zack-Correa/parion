import asyncio
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from parion import CandidateOutput, Catalog, Registry, Request, Router
from parion.probes import CASES, grade
from parion.profiling import main

calls = []


def candidate(model, revision, case):
    calls.append((model, revision, case.case_id))
    if case.task == "brainstorm":
        answer = "\n".join(f"{word} {case.reference}" for word in ("Moss", "Fern", "Leaf"))
    else:
        answer = case.reference
    return CandidateOutput(answer, cost_microusd=2, duration_ms=10)


class ProfilerTests(unittest.TestCase):
    def test_installed_runner_export_resume_and_register(self):
        with tempfile.TemporaryDirectory() as work:
            args = ["--model", "custom", "--revision", "r1", "--runner", f"{__name__}:candidate",
                    "--replay-safe", "--candidate-bound", "2", "--ledger", str(Path(work) / "eval.db")]
            calls.clear()
            with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(args + ["--budget", "3"]), 1)
                self.assertEqual(out.getvalue(), "")
                self.assertEqual(json.loads(err.getvalue())["evaluation"]["spent_microusd"], 2)
            for _ in range(2):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(main(args + ["--budget", "16"]), 0)
                model, = Catalog.from_json(out.getvalue()).models
                report = json.loads(out.getvalue())["evaluation"]
                self.assertEqual(report["spent_microusd"], 16)
                self.assertEqual(report["reserved_microusd"], 0)
                self.assertEqual(len(calls), len(CASES))
                self.assertEqual(set(model.measurements), {"analysis", "general", "implementation", "brainstorm"})
                self.assertEqual(model.capabilities, {"strict_json"})
                self.assertTrue(all(m.quality == 1 and m.samples == 2 for m in model.measurements.values()))
            reg = Registry(Path(work) / "catalog.db")
            asyncio.run(reg.register(model))
            routed = asyncio.run(Router(reg.catalog()).select(Request("Compare", output_contract="strict_json")))
            self.assertEqual((routed.model_id, routed.quality), ("custom", 1))

    def test_chat_probes_only_send_user_prompts_and_score_failure(self):
        seen = []
        async def service(client, system, data):
            seen.append(data)
            return {"choices": [{"message": {"content": "invalid"}}]}
        try:
            import httpx
        except ImportError:
            self.skipTest("optional HTTP transport")
        with tempfile.TemporaryDirectory() as work, patch("parion.adapters.ChatEndpoint._chat", service):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = main(["--endpoint", "http://localhost:8080/chat", "--model", "m", "--revision", "1",
                             "--ledger", str(Path(work) / "eval.db"), "--budget", "0",
                             "--input-price", "0", "--output-price", "0"])
            self.assertEqual(code, 0)
            self.assertEqual(seen, [c.prompt for c in CASES])
            model, = Catalog.from_json(out.getvalue()).models
            self.assertEqual(model.capabilities, set())
            self.assertTrue(all(m.quality == 0 for m in model.measurements.values()))

    def test_strict_json_rejects_wrong_types_and_duplicate_keys(self):
        case = CASES[-1]
        for text in ['{"archived":0,"tags":[]}', '{"archived":true,"archived":false,"tags":[]}', 'not json']:
            self.assertEqual(grade(case, text).score, 0)
