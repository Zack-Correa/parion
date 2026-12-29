# Evidence packs

An evidence pack is a set of measured tasks for one kind of work: per task, a cluster (a project or a task
template) and, per configuration, acceptance, calls, seconds and token counts. Packs hold no task text and no
prices; costs are recomputed from tokens with your tariffs. Since 0.3.1 Parion ships several versioned packs
and a router that applies each one only to the calls it describes.

## Packaged packs

| Pack | Status | Calls it describes | Tasks | Clusters | Configurations |
| --- | --- | --- | ---: | ---: | ---: |
| `agentic-coding-v1` | stable | tool-using coding agents | 196 | 14 projects | 6 (Messages and Responses APIs) |
| `single-turn-verifiable-v1` | stable | single-turn, no tools | 670 | 53 templates | 29 |
| `agentic-workflows-v1` | experimental | tool-using workflows | 55 | 5 templates | 28 |
| `open-ended-judged-v1` | experimental | single-turn, no tools | 77 | 7 templates | 29 |

- **single-turn-verifiable-v1**: programs, SQL, data transformation, reasoning, math, format rules, long-context
  retrieval and function-call choice, graded by code. Some configurations were measured on only part of the
  pack; see "Paired populations" below.
- **agentic-workflows-v1**: support refunds, calendars, inventory, expense files and SQL analysis on simulated
  services, graded on the final state of those services. Experimental: 5 templates, so a pack-alone calibration
  rarely leaves the reference.
- **open-ended-judged-v1**: diagnosis, document review, plans, architecture, briefs, decisions and strategy,
  accepted by a three-judge panel with deterministic checks. Experimental: the strongest configurations are
  saturated (most of them accept every task), so the pack shows where cheaper configurations fail more than it
  ranks the strong ones.

The three new packs were measured in December 2026 through one OpenAI-compatible chat-completions endpoint, with
`reasoning_effort` as the effort field. A deployment matches them when its identity is that model and that
effort field and value (`InferenceConfig("chat", "gpt-6.1-sol", "reasoning_effort", "low")`, or no effort for the
model's default). Seconds include that endpoint's overhead. A pack is never changed in place: a new measurement
gets a new version suffix, and every packaged file is pinned by its SHA-256.

```python
from parion import available_packs, compatible_packs, pack_info

available_packs()                          # stable packs; experimental=True lists all of them
pack_info("agentic-workflows-v1")          # status, calls described, coverage per configuration
compatible_packs(deployments, "opus")      # the packs that can calibrate your catalog, with what they keep
```

## The router

```python
from parion import PackRouter

router = PackRouter.pretrained(deployments, reference="opus", max_output_tokens=64_000)
choice = router.decide(invocation, session, budget=budget)
print(choice.profile.id, choice.reason, choice.packs)
choice, receipt, session = await router.serve(invocation, session=session, ledger=ledger, attempt_id="t1")
```

`PackRouter.pretrained` loads every packaged pack that can calibrate your catalog against your reference.
Each pack gets its own `GeneralistEngine`, calibrated on that pack alone with your preferences. A call is then
decided only by the packs that describe it, and no prompt is classified:

- The call's **shape** selects the packs: whether it requires tools (`Invocation.required`), and whether it
  continues a conversation (history, or an earlier turn in the session).
- Or the **host names the pack**, once per application or per call (`pack="single-turn-verifiable-v1"`). That is
  the right choice when an application's calls are all of one kind.
- When **no pack describes the call**, the reference is served (`no_pack_for_call`).
- When **several packs describe it**, their choices must agree, or the reference is served (`packs_disagree`).

### Deciding packs and guard packs

Stable packs decide. Experimental packs are loaded as **guards** by default: they can only veto. A rule is
served only if every pack that describes the call has measured it with enough clustered evidence and does not
see its acceptance fall below the reference's by more than `max_net_loss`. When a pack vetoes the deciding
pack's rule, the deciding engine chooses again among the configurations every describing pack admits, under the
same preferences and bounds (`vetoed_rule_replaced`); the reference is served only when none remains
(`pack_vetoes_rule`). A guard never adds a configuration the deciding pack did not consider. `experimental=True`
lets the experimental packs decide too; `guards=()` removes the guards.

Guards exist because two kinds of work can have the same shape. Verifiable single-turn tasks and open-ended
single-turn work look identical to the router. The rule the verifiable pack learns can lose quality on
open-ended work, and the open-ended pack is the one that can see it.

### One rule for every kind of work (`pool=True`)

```python
router = PackRouter.pretrained(deployments, reference="opus", max_output_tokens=64_000,
                               experimental=True, pool=True)
router.calibrations["pooled"].policy      # "global" or "reference"
```

With `pool=True` the deciding packs are pooled into one evidence set, each pack's clusters kept apart, and one
engine calibrates one rule on all of them. Pooling gives more clusters, so tighter bounds, and a rule that has to
hold on every kind of work at once. The rule is still applied only to calls some pack describes, and every pack
that describes a call can still veto it. With `experimental=True` and without `pool=True`, deciding packs that
disagree keep the reference (`packs_disagree`).

### How a rule is chosen (0.3.1rc2)

Each configuration's acceptance is compared with the reference's on the same tasks, with cluster-robust bounds.
With many candidates, "the cheapest configuration whose bound passes" tends to pick the one whose estimate was
lucky on this sample: in 0.3.1rc1 that choice was close to the contract and flipped with small changes in the
data, and the held-out check then kept the reference. Since 0.3.1rc2 the bounds hold for every candidate at
once (`Preferences(selection="simultaneous")`, a Sidak multiplier) and candidates are ranked with their
acceptance at its lower bound (`ranking="pessimistic"`). The quality contract itself is unchanged.
`selection="per_candidate", ranking="expected"` restores the earlier behaviour.

### Preflight

```python
report = router.preflight()
for shape, route in report.shapes.items():
    print(shape, route.profile_id, route.reason, route.vetoes)
for name, engine in report.engines.items():
    print(name, engine.policy, engine.coverage, engine.global_rule, engine.fold_divergence, engine.blocked)
```

`preflight()` decides one call of each kind with the installed policy and reports, per engine, the policy it
serves, the share of its evidence tasks that leave the reference, the global rule the evidence alone would pick,
how the calibration's held-out folds chose and how often they differ from the installed choice, and every reason
each other configuration is blocked. A policy that keeps the reference by construction says so
(`keeps_reference`, with `reasons`). Run it before spending a validation sample on a policy.

### Paired populations and `keep`

When some configurations were measured on only part of a pack (because they joined the measurement campaign
later), they would be compared to the reference on a different population than the others. Loading a pack
keeps the largest paired population. Configurations are dropped one at a time, only while that increases the
number of paired observations (tasks × configurations), and every kept configuration is measured on every kept
task. The choice looks only at which pairs exist, never at outcomes. `match_pack(...).sparse` lists what was
left out. `keep=("my-profile",)` keeps a configuration anyway, at the price of fewer paired tasks.

## What the benchmark showed

486 tasks from the three new packs plus 59 multi-turn conversations from MultiChallenge (Scale AI, CC BY 4.0),
on a catalog of 25 configurations, against Claude Opus 5.5 at its default effort as the reference. Each fold
holds out one template, one whole family, one pack or one measurement round; every learned policy sees only the
other folds, and every decision is scored with what the chosen configuration really did on that task.
Library-default preferences: balanced, `max_net_loss` 0.06. Cost uses illustrative list-price tiers. The table
shows the range over the four kinds of fold.

| Policy | Accepted vs reference, lowest bound over folds | Regressions | Cost | Time |
| --- | ---: | ---: | ---: | ---: |
| Opus 5.5 at max effort | −11.9 pp (−18.5 to −5.1) | 62 | +1023% | +1497% |
| Best fixed configuration from the training folds | −0.6 to −4.1 pp, lowest bound −7.7 | 16–33 | −45% to −66% | −6% to −35% |
| Router, defaults (0.3.1rc1) | −1.0 to −1.4 pp, lowest bound −4.1 | 5–7 | −2% to −17% | −1% to −11% |
| Router, defaults (0.3.1rc2) | −0.8 to −1.4 pp, lowest bound −4.3 | 6–11 | −17% to −56% | −11% to −13% |
| Router, `experimental=True, pool=True` (0.3.1rc1) | −0.6 to +0.8 pp, lowest bound −3.0 | 2–9 | −39% to −61% | +1% to −13% |
| Router, `experimental=True, pool=True` (0.3.1rc2) | −0.2 to +0.6 pp, lowest bound −2.1 | 4–8 | −39% to −80% | +1% to −22% |
| Hindsight best per task | +6.0 pp | 0 | −91% | −67% |

Reading it:

- **The folds understate the difference between rc1 and rc2.** Inside the folds both versions switch, because
  each fold sees a little less evidence. Calibrated on all the evidence, as installed, the rc1 policy with
  `pool=True` keeps the reference everywhere and the rc2 one switches; `preflight()` shows it before any traffic.
- **The defaults now switch.** A vetoed rule is replaced by an admitted one, so single-turn calls leave the
  reference; tool-using calls stay on it because no stable pack describes them.
- **A fixed configuration learned elsewhere is risky.** When one family was held out, a rule learned on the
  others lost far more on the held-out kind of work.
- **More reasoning is not safer.** Opus at max effort lost 12 pp, mostly answers that ran out of time or tokens.

Results by contract and mode, the effort-only study and their limits are in
[results](results.md#031rc2-the-decision-mechanism).

## Your own packs

`read_pack(path)` checks a pack file (`.json` or `.json.gz`) in the same layout. Pass it, or a dict, wherever a
pack ID is accepted. A pack may declare `"status"` (`stable` or `experimental`) and `"applies_to"` (`tools` and
`multi_turn`: `true`, `false` or `null`); without `applies_to` it describes every call. A pack without feature
vectors supports the reference and one global rule only.
