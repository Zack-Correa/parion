"""Manually profile one immutable model revision and export a catalog manifest."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict, replace
from importlib import import_module

from .adapters import ChatEndpoint
from .evaluation import Evaluator
from .probes import starter_suite
from .profiles import ModelProfile
from .registry import _entry, _measurements


def _load(spec):
    module, sep, name = spec.partition(":")
    if not sep or not module or not name:
        raise ValueError("use an installed module:callable")
    fn = getattr(import_module(module), name)
    if not callable(fn):
        raise ValueError(f"{spec} must be callable")
    return fn


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    transport = parser.add_mutually_exclusive_group(required=True)
    transport.add_argument("--endpoint", help="complete chat completions URL (install the http extra)")
    transport.add_argument("--runner", help="installed module:callable returning CandidateOutput")
    parser.add_argument("--replay-safe", action="store_true",
                        help="attest that custom fixtures, runner and grader are safe to repeat")
    parser.add_argument("--suite", help="installed module:factory returning (EvaluationSuite, grader)")
    parser.add_argument("--ledger", default="model-profiles.sqlite")
    parser.add_argument("--budget", type=int, required=True, help="total micro-USD cap for this evaluation")
    parser.add_argument("--candidate-bound", type=int, help="per-call micro-USD bound for a custom runner")
    parser.add_argument("--grader-bound", type=int, help="per-call micro-USD bound for a custom grader")
    parser.add_argument("--input-price", type=int, help="micro-USD per million input tokens")
    parser.add_argument("--output-price", type=int, help="micro-USD per million output tokens")
    parser.add_argument("--max-input-tokens", type=int, help="provider-enforced billable input ceiling for chat")
    parser.add_argument("--max-output-tokens", type=int, default=256, help="requested chat output limit")
    return parser


async def profile(args):
    base = ModelProfile(args.model, args.revision, input_price=args.input_price, output_price=args.output_price)
    if (args.runner or args.suite) and not args.replay_safe:
        raise ValueError("custom profiling callbacks require --replay-safe")
    suite, grader = _load(args.suite)() if args.suite else starter_suite()
    grader_bound = args.grader_bound if args.suite else 0
    if grader_bound is None:
        raise ValueError("a custom suite requires --grader-bound")
    if args.endpoint:
        import_module("httpx")  # Check the optional dependency before reserving a call.

        endpoint = ChatEndpoint(args.endpoint, args.model, api_key=os.getenv("MODEL_PROFILE_API_KEY", ""),
                                max_output_tokens=args.max_output_tokens, max_input_tokens=args.max_input_tokens,
                                input_price=args.input_price, output_price=args.output_price)
        candidate_bound = endpoint.cost_bound
        if candidate_bound is None:
            raise ValueError("supply input/output rates and a provider-enforced input cap, or both rates zero for local use")
        runner = endpoint.run_case
        settings = dict(suite.inference_settings)
        settings.update(transport="chat-completions", max_output_tokens=args.max_output_tokens)
        suite = replace(suite, inference_settings=json.loads(json.dumps(settings, default=dict)),
                        grader_settings=json.loads(json.dumps(suite.grader_settings, default=dict)))
    else:
        runner = _load(args.runner)
        candidate_bound = args.candidate_bound
        if candidate_bound is None:
            raise ValueError("a custom runner requires --candidate-bound")

    report = await Evaluator(args.ledger).register(
        base.id, base.revision, suite, runner, grader, budget_microusd=args.budget,
        candidate_bound=candidate_bound, grader_bound=grader_bound, replay_safe=True)
    evaluation = dict(status=report.status, spent_microusd=report.spent_microusd,
                      reserved_microusd=report.reserved_microusd, cases=dict(report.case_states),
                      suite=suite.fingerprint)
    if report.status != "complete":
        return {"evaluation": evaluation}
    measurements = _measurements(report, base.measurements)
    capabilities = set()
    if not args.suite:
        # In the starter suite, the general cases are exactly the two raw JSON contract probes.
        json_checks = measurements["general"]
        evaluation["capability_scores"] = {"strict_json": asdict(json_checks)}
        if json_checks.quality == 1:
            capabilities.add("strict_json")
    measured = replace(base, measurements=measurements, capabilities=capabilities)
    return {"models": [json.loads(_entry(measured))], "evaluation": evaluation}


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(profile(args))
    except (AttributeError, ImportError, ValueError) as exc:
        parser.error(str(exc))
    if "models" not in result:
        print(json.dumps(result, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
