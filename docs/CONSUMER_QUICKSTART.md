# Route your first agent request

Parion needs the configuration your agent normally uses, the alternatives it may use, their prices and a hard session budget. A configuration describes one concrete deployment, revision and native reasoning setting. Register them once. Send ordinary prompts or the full conversation as your agent works.

## Try a complete workflow offline

From the review checkout, run these commands with Python 3.11–3.14.

```sh
python -m pip install .
python examples/generalist_acceptance.py
```

The example runs a development session against two recording clients, prints every selection and checks the outgoing request bodies. It also demonstrates how cache reuse, an explicitly authorized spending premium and a failed result affect the next decision.

## Connect two real clients

The runnable live example accepts an OpenAI Responses deployment and an Anthropic Messages deployment. It reads credentials through their normal client libraries. Use deployment names available to your own accounts. Confirm that each model supports the selected native setting. [Live example](../examples/generalist_live.py) · [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create) · [Messages thinking settings](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)

```sh
python -m pip install '.[openai]' anthropic
```

Save the following as `catalog.json`. Replace both deployment names and revisions, the illustrative tariffs, token limits and the session budget. The live example quotes the **full provider-enforced input maximum** on each request. Set this field to the provider’s actual hard maximum. For tighter reservations, bind a local tokenizer that upper-bounds the entire prepared body for that exact revision. Include framing, tool definitions and any provider fees. Monetary values are integer microdollars, and tariffs are microdollars per million tokens.

```json
{
  "reference": "usual-high",
  "preference": "balanced",
  "session": "development-1",
  "budget_microusd": 1000000,
  "output_cap": 4096,
  "configurations": [
    {
      "dialect": "responses",
      "native_efforts": {"reasoning.effort": ["high"]},
      "compute_role": "full-reasoning",
      "profile": {
        "id": "usual-high", "revision": "PINNED_RESPONSES_REVISION",
        "max_input_tokens": 32768, "max_output_tokens": 4096,
        "input_price": 1000000, "max_input_price": 1500000, "output_price": 3000000,
        "execution": {"provider": "first", "deployment": "PINNED_RESPONSES_REVISION",
                      "effort_key": "reasoning.effort", "effort_value": "high"}
      }
    },
    {
      "dialect": "messages",
      "native_efforts": {"thinking.budget_tokens": [1024]},
      "compute_role": "intermediate-compute",
      "profile": {
        "id": "bounded-thinking", "revision": "PINNED_MESSAGES_REVISION",
        "max_input_tokens": 32768, "max_output_tokens": 4096,
        "input_price": 600000, "max_input_price": 900000, "output_price": 1800000,
        "execution": {"provider": "second", "deployment": "PINNED_MESSAGES_REVISION",
                      "effort_key": "thinking.budget_tokens", "effort_value": 1024}
      }
    }
  ]
}
```

Set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` in the host environment. Use a stable attempt ID for this one authorized submission. The live command can incur a provider charge.

```sh
python examples/generalist_live.py --config catalog.json --attempt notifications-implementation-1 \
  --prompt 'Implement a function that normalizes notification names and preserves empty strings.'
```

The example prints the selected configuration, exclusion reasons and the original provider response. Both clients disable automatic retries. Their generic response objects do not include a final dollar charge, so this example retains the reservation. Reconcile it using the same ledger, session and attempt when billing confirms the total.

```python
from parion import SessionBudgetLedger
ledger = SessionBudgetLedger("parion-budget.sqlite")
ledger.settle("development-1", "notifications-implementation-1",
              inference_cost=confirmed_total_microusd)
```

## Keep a conversation intact

Pass the complete prior transcript as `Invocation.history` and carry forward the returned `Session`. A bare string sends a single user message. The session object carries execution identity and the last validation result. Your application owns conversation storage.

```python
from parion import Invocation, Session

session = Session("development-1")
history = (("user", "Design a notification queue."),
           ("assistant", "Use a durable queue with a deduplication key."))
decision, receipt, session = await engine.serve(
    Invocation("Where could two workers race?", history=history),
    session=session, ledger=ledger, attempt_id="notifications-review-2",
)
print(decision.profile.execution, decision.expected_utility_gain, decision.excluded)
```

Use `Invocation.native` for rich messages and provide the complete equivalent native body for each authorized provider. Declare required capabilities such as `tools` or `structured`. The built-in adapters exclude a provider with a missing transcript or contract. For a custom deployment, implement local `prepare(profile, invocation, output_limit)` returning `Prepared` and async `execute(prepared, profile, attempt_id)` returning `ServingReceipt`. The adapter owns native validation, token accounting and client configuration. [Executable rich-input example](../examples/generalist_acceptance.py)

## Choose the evidence and spending contract once

- A compute role is your declaration that a particular native configuration resembles a measured computation role. A host can also declare peer groups for configurations with comparable functional capability. Neither declaration needs a per-prompt annotation.
- Supply optional `Signal` values for known host or family performance, or sampled local observations. Keep samples, expectations and functional validators comparable. A model name alone can produce an explicit abstention.
- Use `Preferences("savings")`, `Preferences("balanced")` or `Preferences("speed", premium_microusd=500)`. The last example authorizes up to $0.0005 of expected additional cost per request. The ledger still reserves the complete upper bound.
- Pass `allowed` to narrow the registered catalog for a request. Include the reference for the baseline comparison. An unsupported or unaffordable submission can raise `PolicyUnsatisfied` before dispatch.
- Supply `accepted` to validate a response. An explicit follow-up is another authorized attempt and incurs its own charge. Recover an interrupted attempt through receipt reconciliation. [Decision semantics](DECISION_ENGINE.md) · [Ledger and recovery](serving.md)
