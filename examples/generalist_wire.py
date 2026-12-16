"""Verify both real async client serializers, with HTTP responses supplied in memory."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import anthropic
import httpx
import httpx2
from openai import AsyncOpenAI
from parion import (
    Deployment,
    GeneralistEngine,
    InferenceConfig,
    ModelProfile,
    NativeAdapter,
    Session,
    SessionBudgetLedger,
    Signal,
    ServingReceipt,
)


async def main(directory):
    observed = []

    def handle(request):
        body = json.loads(request.content)
        observed.append((request.url.path, body))
        if request.url.path == "/v1/messages":
            result = dict(
                id="msg_local",
                type="message",
                role="assistant",
                model=body["model"],
                content=[{"type": "text", "text": "ok"}],
                stop_reason="end_turn",
                stop_sequence=None,
                usage={"input_tokens": 12, "output_tokens": 2},
            )
        else:
            assert request.url.path == "/v1/responses"
            result = dict(
                id="resp_local",
                object="response",
                created_at=0,
                model=body["model"],
                status="completed",
                output=[],
                reasoning=body["reasoning"],
            )
        return (httpx2.Response if request.url.path == "/v1/messages" else httpx.Response)(
            200, json=result
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http_a,
        httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as http_b,
        AsyncOpenAI(
            api_key="local-fixture",
            base_url="https://parion.invalid/v1",
            http_client=http_a,
            max_retries=0,
        ) as first,
        anthropic.AsyncAnthropic(
            api_key="local-fixture", base_url="https://parion.invalid", http_client=http_b, max_retries=0
        ) as second,
    ):
        entries = []
        for name, create, key, value, rate in (
            ("responses", first.responses.create, "reasoning.effort", "high", 1000000),
            ("messages", second.messages.create, "thinking.budget_tokens", 1024, 100000),
        ):
            cfg = InferenceConfig(name, name + "-fixture", key, value)
            profile = ModelProfile(
                name,
                cfg.deployment,
                execution=cfg,
                max_input_tokens=100,
                max_output_tokens=2048,
                input_price=rate,
                output_price=rate,
            )
            transport = NativeAdapter(
                name,
                create,
                lambda r, p: ServingReceipt(r, 20, (p.id, p.revision)),
                lambda p, b: 100,
                {key: (value,)},
            )
            entries.append(Deployment(profile, transport, (Signal(0.99, 2, 100, samples=100),)))
        app = GeneralistEngine(entries, reference="responses", max_output_tokens=2048)
        ledger = SessionBudgetLedger(Path(directory) / "budget.sqlite")
        session = Session("wire")
        ledger.create_session(session.id, 100000)
        for i, allowed in enumerate(({"responses"}, {"responses", "messages"})):
            decision, receipt, session = await app.serve(
                "Implement an input check.",
                session=session,
                ledger=ledger,
                attempt_id=str(i),
                allowed=allowed,
            )
            assert receipt.value.model == decision.profile.execution.deployment
        assert [p for p, b in observed] == ["/v1/responses", "/v1/messages"]
        assert observed[0][1]["reasoning"] == {"effort": "high"}
        assert observed[1][1]["thinking"] == {"type": "enabled", "budget_tokens": 1024}
        assert observed[1][1]["messages"] == [{"role": "user", "content": "Implement an input check."}]
        assert ledger.balance(session.id).spent == 40
        print(
            f"Verified {len(observed)} serialized native requests using openai {__import__('openai').__version__}"
            f" and anthropic {anthropic.__version__}; HTTP responses were simulated."
        )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(main(tmp))
