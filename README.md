![Parion. The right model and reasoning effort for a request.](docs/assets/hero.svg)

# Stop paying for reasoning your agent does not need

Most teams leave their coding agent on the most expensive model at maximum reasoning effort, because nobody
knows which tasks can safely run on less. Parion decides that from evidence. It compares every configuration
you authorize with the premium one you would otherwise always use, keeps the premium where the evidence says
it matters, and switches where a cheaper configuration delivers the same accepted work.

It ships **pretrained**: the measurements below are packaged with the library, so a clean install calibrates
on them in a fraction of a second, with no measurement campaign and no inference. It decides **locally**,
needs **no prompt labels**, and applies a **quality contract** and a **hard budget** on every call.

## Measured on 1,176 agent workflows

196 new software tasks in 14 projects, each run end to end by a tool-using coding agent on six
configurations, with acceptance by hidden tests. Same tasks, same agent, same tools for every configuration.

| Instead of always using | Cheaper configuration | Accepted work (95% CI of the difference) | **Cost** | **Model time per workflow** |
| --- | --- | ---: | ---: | ---: |
| Claude Opus 5.5, max effort | Opus 5.5, medium effort | 96.4% vs 96.9% (−4.1 to +2.0 pp) | **−95%** | **146 s → 10 s** |
| GPT-6.2 Sol, extra-high effort | Sol, medium effort | 92.9% vs 94.4% (−4.1 to +1.0 pp) | **−38%** | **9 s → 6 s** |

Both alternatives met the preregistered non-inferiority margin of 5 percentage points. Times are medians of
gateway time per workflow.

### What Parion chose by itself

Reproducible from the installed package with `python examples/pretrained_replay.py`: for each of the 14
projects, Parion calibrates on the packaged evidence of the other 13 and decides every task of the held-out
one, scored with what that configuration really did.

| Premium | Quality contract | What Parion learned | Accepted work vs premium | **Cost** | **Model time saved per 1,000 premium calls** |
| --- | --- | --- | ---: | ---: | ---: |
| Opus 5.5, max | 6 pp (library default) | One rule in 14 of 14 folds | −1.5 pp (−5.6 to +1.5) | **−96%** | **868 min** |
| Opus 5.5, max | 5 pp, strict | Keep the premium in 13 of 14 folds | −1.5 pp (−4.6 to 0.0) | −10% | 89 min |
| Sol, extra-high | 5 pp | One rule (Sol medium) in 12 of 14 folds | −2.0 pp (−4.6 to 0.0) | **−40%** | 21 min |

The one rule is the cheapest configuration that clears the contract on the training projects, so it can
differ between folds: at 6 pp it was Opus medium for 79% of tasks and Sonnet medium for 21%. Model time is
summed over all workflows before dividing by the premium's calls. Costs use the illustrative tariffs in the
example; same-model effort comparisons do not depend on them.

Parion is not told whether to route per task, settle on one configuration or keep the premium. It finds out,
and a fixed configuration chosen this way is a legitimate result. Per-task routing with a decision model was
tested too and did not beat one rule on these tasks. [Full results, method and limits](docs/results.md)

> These are offline results on synthetic, mostly easy tasks, and the method was tuned on the same population.
> A live, frozen-policy evaluation on new workloads is the next step. Measure on your own workload before
> relying on these numbers.

## How it works

```text
packaged or your own ──► ContextualEvidence ──► GeneralistEngine.calibrate ──► policy
measured workflows        paired outcomes,        decides held-out projects     reference | one rule | per task
                          repriced to your tariffs  with its own gates
task ──► decision model (only for per-task policies) ──► features ──► decide / serve ──► provider
```

1. **Evidence.** Each measured task records, per configuration, whether the work was accepted, the tokens it
   used and how long it took. Costs are recomputed with your tariffs. Evidence is bound to the exact model,
   revision and effort it was measured on, and tasks from the same project are grouped because they are not
   independent.
2. **Calibration.** The engine holds out one project at a time, decides those tasks exactly as it would in
   production, and scores each decision with what really happened. It compares keeping the premium, one rule
   for every task, and per-task neighborhoods, and serves the simplest policy that does as well.
3. **Decision.** For each task, every candidate must clear the quality contract against the premium:
   a cluster-robust upper bound on the net loss and on individual regressions. Among those that pass, Parion
   minimizes cost, failure value and, if you value it, time.
4. **Execution.** The engine reserves the worst-case charge in a durable ledger, dispatches through your
   own provider client, and settles the real charge.

## Quick start

```sh
python -m pip install parion
```

```python
from parion import GeneralistEngine, Preferences

# deployments: your ModelProfile + adapter for each configuration, with your tariffs
engine = GeneralistEngine.pretrained(deployments, reference="opus/max", max_output_tokens=64_000,
                                     preferences=Preferences(mode="savings"))
print(engine.calibration.policy)          # "global": one cheaper configuration for every task

choice, receipt, session = await engine.serve(task, session=session, ledger=ledger, attempt_id=attempt_id)
print(choice.profile.id, choice.reason)
```

The packaged evidence covers Claude Opus 5.5 (max, medium), Claude Sonnet 5.5 (medium), GPT-6.2 Sol
(extra-high, medium) and GPT-5.6 Luna (low), matched to your deployments by exact model and effort. For other
configurations, measure your own and pass them as `ContextualEvidence`.

**When the packaged evidence applies.** It was measured on small, mostly routine software tasks (defects,
features, tests, reviews) run by one tool-using coding agent. The default pretrained policy applies one rule to
every task, without reading the prompt, so using it is a decision to transfer that evidence to your workload.
It fits agentic coding work of similar difficulty; for much harder tasks, other domains or a different agent,
use a stricter `max_net_loss`, compare a sample against the premium, or measure your own evidence.
[Getting started](docs/getting-started.md) walks through deployments, adapters, the ledger and sessions.

## More kinds of work (0.3.1)

Parion also ships packs for single-turn verifiable tasks (stable), tool-using business workflows and open-ended
work (both experimental), measured on 29 configurations of models from six providers. `PackRouter` calibrates each
pack on its own and applies it only to the calls it describes, by whether a call requires tools and whether it
continues a conversation, so no prompt is classified. Experimental packs can veto a rule but never enable one,
unless you opt in; a vetoed rule is replaced by the best rule every pack admits.

```python
from parion import PackRouter

router = PackRouter.pretrained(deployments, reference="claude-opus-5-5", max_output_tokens=64_000)
print(router.preflight().shapes)        # what the installed policy serves for each kind of call, and why
choice = router.decide(invocation, session, budget=budget)
```

Since 0.3.1rc2 a configuration is chosen with bounds that hold for every candidate at once, so picking the
cheapest of many cannot reward a lucky estimate; 0.3.1rc1 kept the premium on held-back templates for that
reason. Register only one model's efforts and the same router chooses that model's reasoning effort
([`examples/effort_only.py`](examples/effort_only.py)). Evidence measured through one endpoint can serve a
deployment reached another way once a probe check demonstrates the equivalence
([portable evidence](docs/portable-evidence.md)). [Evidence packs](docs/evidence-packs.md)

In a frozen evaluation on 360 new synthetic tasks, the default router accepted 341 tasks versus 338 for Claude
Opus 5.5 at its default effort. Estimated cost fell 37% under the evaluation tariffs and recorded response time
fell 12%. The router recovered 12 tasks the reference missed and missed 9 the reference accepted. Results depend
on your model catalog, prices and workload; run `preflight()` to inspect the calibrated policy before sending a
request. [Results](docs/results.md#031-frozen-validation-on-new-templates)

## Built for production use

- **No required dependencies.** Python 3.11–3.14, standard library only. You bring the HTTP and provider clients.
- **Provider-neutral.** Native adapters for the Responses and Messages APIs, or your own `prepare`/`execute`.
  Any decision model that speaks the System One contract can describe tasks; vectors from different models
  or questionnaire versions are never mixed.
- **Durable budget.** A SQLite (WAL) ledger reserves the full upper bound before every dispatch, makes each
  attempt claimable once across processes, records unknown charges as outstanding and freezes a session after
  a provider overrun.
- **Explainable.** Every decision returns the estimates, the Pareto frontier, each excluded configuration with
  all its reasons, the reserved bound and the expected utility gain. Calibration returns every policy's score.
- **Safe by default.** No evidence, weak evidence or a failed check keeps the premium, with the reason.
  Evidence measured on another model, revision or effort is refused. Billed identities that differ from the
  selection are quarantined.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Getting started](docs/getting-started.md) | Install, configure deployments, decide and serve, sessions |
| [Contextual evidence](docs/contextual-evidence.md) | Questionnaires, decision models, neighborhoods, calibration, privacy |
| [Evidence packs](docs/evidence-packs.md) | Packaged packs, the router, guard packs, pooling, paired populations |
| [Decision engine](docs/decision-engine.md) | Quality gates, utility, preferences, exclusions, cold start |
| [Serving and budget](docs/serving-and-budget.md) | Ledger, reservations, reconciliation, attempt IDs |
| [Results](docs/results.md) | Experimental design, all configurations, replay, sensitivity, limits |
| [Compatibility](COMPATIBILITY.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md) | |

Licensed under [Apache 2.0](LICENSE).
