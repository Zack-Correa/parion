"""Replay a three-turn repair on a small Python program in a temporary workspace."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from parion import Catalog, ModelProfile, Policy, Request, Router

SOURCE = "def can_admit(used, limit):\n    return used <= limit\n"
# A fresh worker runs the trusted fixture and these host-authored boundary tests.
TESTS = """from quota import can_admit
assert can_admit(0, 1)
assert not can_admit(1, 1)
assert not can_admit(0, 0)
assert not can_admit(2, 1)
"""


def passes(workspace):
    result = subprocess.run([sys.executable, "-B", "test_quota.py"], cwd=workspace,
                            capture_output=True, timeout=5, check=False)
    return result.returncode == 0


# Synthetic responses indexed by the selected revision and the requested contract.
RESPONSES = {
    ("maintainer", "r1", "plan"): "Inspect the comparison, then run all boundary tests.",
    ("patch-worker", "r3", "operator-edit"): '{"operator": "<"}',
    ("maintainer", "r1", "review"): '{"file": "quota.py", "boundary": "deny at limit"}',
}


async def main():
    router = Router(Catalog([
        ModelProfile("maintainer", revision="r1", capabilities={"plan", "review"},
                     input_price=2_000_000, output_price=3_000_000,
                     max_input_tokens=4096, max_output_tokens=256),
        ModelProfile("patch-worker", revision="r3", capabilities={"operator-edit"},
                     input_price=1_000_000, output_price=2_000_000,
                     max_input_tokens=4096, max_output_tokens=256),
    ]))
    policy = Policy(objective="minimize_cost", require_token_bounds=True)
    with TemporaryDirectory() as folder:
        workspace = Path(folder)
        source = workspace / "quota.py"
        source.write_text(SOURCE)
        (workspace / "test_quota.py").write_text(TESTS)
        if passes(workspace):
            raise RuntimeError("fixture must reproduce the boundary regression")

        history = ["When used equals limit, deny admission.", SOURCE, TESTS, "Regression reproduced."]
        session = None

        async def select(prompt, task, contract, *, delegated=False):
            nonlocal session
            context = "\n".join(history)
            request = Request(prompt, task=task, output_contract=contract, routing_context=context,
                              input_tokens=len((context + prompt).encode()) + 64, max_output_tokens=256)
            turn = await router.select_turn(request, policy, session=session, subtask=delegated)
            session = turn.session
            print(contract, turn.decision.model_id, turn.decision.revision)
            return RESPONSES[turn.decision.model_id, turn.decision.revision, contract]

        plan = await select("Plan the boundary fix.", "brainstorm", "plan")
        history.append(plan)

        edit = await select("Implement the one-operator edit.", "implementation", "operator-edit", delegated=True)
        proposal = json.loads(edit)
        if proposal != {"operator": "<"} or source.read_text() != SOURCE:
            raise ValueError("edit outside the host-approved change")
        source.write_text(SOURCE.replace(" <= ", " < "))
        if not passes(workspace):
            raise RuntimeError("regression tests failed")
        history.extend([source.read_text(), "All four boundary cases passed."])

        review = await select("Review the change against the original request.", "analysis", "review")
        if json.loads(review) != {"file": "quota.py", "boundary": "deny at limit"}:
            raise ValueError("review did not account for the tested boundary")
        print("accepted after regression verification; delegated work preserved the parent revision")


if __name__ == "__main__":
    asyncio.run(main())
