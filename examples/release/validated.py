"""Bounded Responses API execution. The default uses a deterministic offline client."""
import argparse
import asyncio
from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

from parion import (
    BudgetedRouter, Catalog, InferenceConfig, ModelProfile, NoCompatibleModel, Policy,
    PolicyUnsatisfied, Request, Router, SessionBudgetLedger,
)
from parion.recovery import after_validation


@dataclass(frozen=True)
class Settings:
    deployment: str
    model_input_limit: int   # Full deployment input capacity, a conservative reservation.
    output_limit: int
    input_rate: int          # All rates are micro-USD per million tokens.
    cached_input_rate: int
    output_rate: int
    budget: int              # Integer micro-USD for the shared purse.
    recovery_ms: int         # Measured generation + validation time on the recovery payload.
    deadline_s: float

    @property
    def bound(self):
        return (self.model_input_limit * self.input_rate + self.output_limit * self.output_rate + 999_999) // 1_000_000


def receipt_cost(response, settings):
    """Price a complete usage record under the host's single text-only tariff."""
    if response.model != settings.deployment or response.service_tier != "default":
        return None
    usage = response.usage
    inputs = getattr(usage, "input_tokens", None)
    outputs = getattr(usage, "output_tokens", None)
    cached = getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", None)
    if any(type(n) is not int or n < 0 for n in (inputs, outputs, cached)) or cached > inputs:
        return None
    charge = ((inputs - cached) * settings.input_rate + cached * settings.cached_input_rate
              + outputs * settings.output_rate)
    return (charge + 999_999) // 1_000_000


class OfflineResponses:
    def __init__(self, scenario):
        self.scenario = scenario

    async def create(self, *, model, reasoning, input, max_output_tokens, service_tier,
                     extra_headers, store):
        if self.scenario == "disconnect":
            raise ConnectionError("synthetic disconnect after dispatch")
        if self.scenario == "timeout":
            await asyncio.Future()
        if self.scenario == "cancel":
            raise asyncio.CancelledError
        answer = '{"sum": 42}' if reasoning["effort"] == "high" else '{"sum": 40}'
        usage = SimpleNamespace(input_tokens=60, output_tokens=16,
                                input_tokens_details=SimpleNamespace(cached_tokens=0))
        return SimpleNamespace(model=model, service_tier=service_tier, status="completed",
                               id="offline-" + reasoning["effort"], output_text=answer,
                               usage=None if self.scenario == "missing-usage" else usage)


def is_correct(response):
    if response.status != "completed":
        return False
    try:
        answer = json.loads(response.output_text)
    except (TypeError, ValueError):
        return False
    return (isinstance(answer, dict) and set(answer) == {"sum"}
            and type(answer["sum"]) is int and answer["sum"] == 19 + 23)


async def execute(responses, ledger, settings):
    profiles = []
    for stage, effort in [("initial", "low"), ("recovery", "high")]:
        profiles.append(ModelProfile(
            f"sum-{effort}", revision=settings.deployment, capabilities={"json", stage},
            execution=InferenceConfig("openai", settings.deployment, "reasoning.effort", effort),
            max_input_tokens=settings.model_input_limit, max_output_tokens=settings.output_limit,
            input_price=settings.input_rate, output_price=settings.output_rate,
            cache_read_price=settings.cached_input_rate,
        ))
    router = BudgetedRouter(Router(Catalog(profiles)), ledger)
    policy = Policy(objective="minimize_cost", require_token_bounds=True)
    purse = "validated-example"
    ledger.create_session(purse, settings.budget)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings.deadline_s
    prompt = 'Return a JSON object with one integer field "sum" equal to 19 + 23.'
    try:
        async with asyncio.timeout_at(deadline):
            for stage in ("initial", "recovery"):
                turn_id = str(uuid4())
                request = Request(prompt, task="general", required={stage}, output_contract="json",
                                  input_tokens=settings.model_input_limit, max_output_tokens=settings.output_limit)
                turn = await router.select_turn(request, policy, session_id=purse, turn_id=turn_id)
                config = turn.decision.execution
                if loop.time() >= deadline:
                    ledger.release(purse, turn_id)
                    return "abstain: deadline before dispatch"
                try:
                    # This single-workflow CLI performs short ledger writes synchronously.
                    ledger.begin_dispatch(purse, turn_id)
                except PolicyUnsatisfied:
                    ledger.release(purse, turn_id)
                    raise
                print("dispatch", turn_id, config.deployment, config.effort_value, flush=True)
                response = await responses.create(
                    model=config.deployment, reasoning={"effort": config.effort_value}, input=prompt,
                    max_output_tokens=request.max_output_tokens, store=False, service_tier="default",
                    extra_headers={"X-Client-Request-Id": turn_id},
                )
                print("receipt", turn_id, response.id, response.model, flush=True)
                charge = receipt_cost(response, settings)
                if charge is None:
                    return "abstain: incomplete tariff or usage, reconcile reservation"
                ledger.settle(purse, turn_id, inference_cost=charge)
                accepted = is_correct(response)
                remaining_ms = max(0, (deadline - loop.time()) * 1000)
                if not remaining_ms:
                    return "abstain: validation exceeded deadline"
                available = ledger.balance(purse).available
                recovery = after_validation(
                    side_effecting=False,  # Text-only arithmetic with tools disabled.
                    accepted=accepted, attempts_left=int(stage == "initial"), same_config=False,
                    remaining_ms=remaining_ms, next_attempt_ms=settings.recovery_ms,
                    available_microusd=max(0, available), next_bound_microusd=settings.bound,
                )
                print(stage, recovery.action, recovery.reason, "micro_usd", charge)
                if recovery.action != "escalate":
                    return recovery.action + ": " + recovery.reason
                prompt += ' The previous answer failed verification. Recalculate and return only the JSON.'
    except TimeoutError:
        return "abstain: workflow deadline elapsed"
    except NoCompatibleModel as error:
        return "abstain: " + str(error)
    finally:
        print("ledger", ledger.balance(purse), "unresolved", ledger.unresolved_turns(purse))


async def main(args):
    if args.live:
        from openai import AsyncOpenAI

        if not args.settings or not args.ledger:
            raise SystemExit("--live requires a settings JSON file and a durable ledger path")
        settings = Settings(**json.loads(args.settings.read_text()))
        positive = (settings.model_input_limit, settings.output_limit, settings.input_rate,
                    settings.output_rate, settings.budget, settings.recovery_ms)
        if (not isinstance(settings.deployment, str) or not settings.deployment.strip()
                or any(type(n) is not int or n <= 0 for n in positive)
                or type(settings.cached_input_rate) is not int
                or not 0 <= settings.cached_input_rate <= settings.input_rate
                or not math.isfinite(settings.deadline_s) or settings.deadline_s <= 0):
            raise SystemExit("invalid deployment, token limits, tariff, budget, or timing")
        ledger = SessionBudgetLedger(args.ledger)
        async with AsyncOpenAI(max_retries=0, timeout=settings.deadline_s) as client:
            print(await execute(client.responses, ledger, settings))
        return

    settings = Settings("demo-r1", 1024, 512, 1_000_000, 500_000, 2_000_000,
                        2048 if args.scenario == "budget" else 5000,
                        5000 if args.scenario == "time-gate" else 1,
                        .1 if args.scenario == "timeout" else 3)
    with TemporaryDirectory() as folder:
        ledger = SessionBudgetLedger(Path(folder) / "usage.sqlite")
        try:
            outcome = await execute(OfflineResponses(args.scenario), ledger, settings)
        except ConnectionError:
            outcome = "abstain: disconnected"
        except asyncio.CancelledError:
            if args.scenario != "cancel":
                raise
            outcome = "host observed cancellation"
        print(outcome)
        expected = {
            "repair": ("accept: validator_passed", 184, 0),
            "budget": ("abstain: insufficient_budget_evidence", 92, 0),
            "time-gate": ("abstain: insufficient_time", 92, 0),
            "missing-usage": ("abstain: incomplete tariff or usage, reconcile reservation", 0, 2048),
            "disconnect": ("abstain: disconnected", 0, 2048),
            "timeout": ("abstain: workflow deadline elapsed", 0, 2048),
            "cancel": ("host observed cancellation", 0, 2048),
        }
        balance = ledger.balance("validated-example")
        if (outcome, balance.spent, balance.reserved) != expected[args.scenario]:
            raise RuntimeError("unexpected offline outcome or accounting state")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="send paid requests using the provider SDK")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--scenario", default="repair", choices=(
        "repair", "budget", "time-gate", "missing-usage", "disconnect", "timeout", "cancel"))
    asyncio.run(main(parser.parse_args()))
