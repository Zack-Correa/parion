# Plan a local calibration from paired maintenance evidence

Start with the premium High configuration the application normally uses. Register
the Medium and Low profiles your host supports. Declare the workload once for
the application. Parion can use the bundled measurements to prepare the two
profiles worth comparing locally. The host can continue using High throughout
this process. [Runnable offline example](../examples/maintenance_calibration.py)

```python
comparison = optimizer.calibration_comparison(cache_write_prices=1_000_000)
planned = optimizer.prepare_calibration(cache_write_prices=1_000_000)
if planned is not None:
    quote = await planned.quote(cases, ledger=ledger, session_id=session_id,
                                upper_bound=quote_one_call)
```

The example uses an illustrative cache-write price per million tokens. The
catalog supplies ordinary input, cache-read and output prices. A mapping keyed
by profile ID can specify distinct total write prices. Reasoning tokens are
included in output. A missing necessary rate or receipt leaves the total and
cost per acceptance unknown. The known measured components still have a lower
bound. Zero is a valid explicit price. Metered failures count towards the cost
of all accepted work. Central acquisition costs belong to the developer.

## Matching and planning

The lookup requires the recorded public requested name, a high-effort reference,
the OpenAI-native host catalog namespace (`openai`),
the native effort description `reasoning.effort`, the 1,600-token output
contract and one unambiguous local profile per compared effort. The host maps
that effort description to its own transport. Matched profiles have the same
provider, requested deployment, revision label and generation arguments as
each other. The archived evidence identifies a requested model and returned
effort. The serving backend revision and cross-provider equivalence remain
unverified. A pinned different revision or different output contract abstains.

`workload_kind="maintenance_repair"` covers scoped implementation repairs.
`"regression_fixture"` covers writing expected fixture values. The
`"software_maintenance"` view covers both. Each uses its recorded development
population. Individual language and workload breakdowns, all registered tasks,
complete triples, pilot, representative and stress populations are available
for inspection with `parion.maintenance.maintenance_evidence()`. Supplying
another panel to `calibration_comparison(population=...)` creates a descriptive
scenario. Only the declared development population can nominate candidates.

For planning, Parion uses paired losses and gains, family counts and its existing
fixed-objective gain comparison. The displayed upper loss uses the configured
confidence and the number of alternative efforts in this single fixed comparison.
The local qualification routine retains its own multiplicity and holdout rules.
Each proposed alternative must improve both the objective and cost per acceptance.
The native study supplies cost, cost-per-acceptance and reasoning-token comparisons,
and a latency objective under its recorded 95-second failure penalty. Hard latency
ceilings, workflow-specific guarantees or additional setup/per-call fees require
local measurements before nominating a pair.

The ordinary `quote()` keeps the full catalog and can carry a
`historical_comparison`. Calling `prepare_calibration()` explicitly prepares a
fresh optimizer with the reference and one candidate. `None` means no supported
pair. This operation does not send a request or spend funds. It copies no grades
into the local optimizer. Calibration still needs host cases, authorization,
an executor, a validator and a budget. Evidence already collected by the
application takes precedence.

## Interpret the comparisons

The 536 development tasks have one measured output per effort. The repair
subset covers 268 tasks. High passed 215, Medium passed 225 and Low passed 227.
Low lost 19 cases that High passed and gained 31 cases where High failed. With
the example rates, the estimated costs are 3,814.74, 2,889.03 and 2,415.22
micro-USD per acceptance for High, Medium and Low respectively. Under the default
policy this fixture proposes comparing High and Low locally. On the combined
536-task scope the default policy retains High for planning. Application savings
depend on actual selection, outcomes, rates and any local qualification or recovery.

The representative study registered 300 tasks with 298 complete triples. Stress
registered 200 with 199 complete. The main registered contextual rule, fixed
efforts and secondary policies can be compared against always-high under host
rates. Complete-triple comparisons describe a different denominator from all
registered tasks. Cost-based diagnostics and a hindsight oracle have separate
roles. The corpus records a failed independent admission with an upper paired
loss of about 2.74% at a 2% margin. These records confer zero serving authority.

All four adoption modes can use the planning API. Best effort retains its
existing historical prerequisites, including compatible identity, complete
registration acceptance and zero observed paired losses. Conservative retains
independent qualification. Exploratory still needs admissible local evidence.
Report-only retains the reference. Runtime budget checks, capabilities, pins
and recovery remain in the normal serving path.
