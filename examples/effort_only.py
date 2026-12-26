"""Choose only the reasoning effort of a model you already picked, offline.

Register just that model's efforts: the packs then compare efforts of one model, and the router picks the effort
that best fits your preferences without changing model or provider. `preflight()` shows what the installed
policy does before any traffic. Tariffs are illustrative (micro-USD per million tokens: input, cache read,
output); replace them with yours.

    python examples/effort_only.py                       # GPT-6.1 Sol, reference extra-high
    python examples/effort_only.py --model claude-opus-5-5
"""

import argparse

from parion import Deployment, InferenceConfig, ModelProfile, PackRouter, Preferences, Prepared

MODELS = {   # model: (efforts as measured, reference effort, tariffs)
    "gpt-6.1-sol": (("low", "medium", "xhigh"), "xhigh", (1_250_000, 125_000, 10_000_000)),
    "claude-opus-5-5": (("low", None, "max"), None, (5_000_000, 500_000, 25_000_000)),
    "claude-sonnet-5-5": (("low", None), None, (3_000_000, 300_000, 15_000_000)),
    "gemini-3.8-flash": (("low", "medium"), "medium", (300_000, 30_000, 2_500_000)),
}


class Offline:
    def prepare(self, profile, call, limit):
        return Prepared({"model": profile.revision}, 2_000)


def pid(model, effort):
    return model + (f":{effort}" if effort else "")


def deployments(model):
    efforts, _, (inp, read, outp) = MODELS[model]
    out = []
    for effort in efforts:
        profile = ModelProfile(pid(model, effort), model, capabilities={"tools"}, max_input_tokens=1_000_000,
                               max_output_tokens=64_000, input_price=inp, cache_read_price=read, output_price=outp,
                               execution=InferenceConfig("chat", model, "reasoning_effort" if effort else None, effort))
        out.append(Deployment(profile, Offline()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), default="gpt-6.1-sol")
    parser.add_argument("--mode", choices=("savings", "balanced", "speed"), default="balanced")
    args = parser.parse_args()
    reference = pid(args.model, MODELS[args.model][1])
    router = PackRouter.pretrained(deployments(args.model), reference=reference, max_output_tokens=64_000,
                                   preferences=Preferences(mode=args.mode))
    report = router.preflight()
    print(f"{args.model}: reference {reference}, mode {args.mode}")
    for shape, route in report.shapes.items():
        print(f"  {shape:<24} -> {route.profile_id:<24} ({route.reason})")
    for name, engine in report.engines.items():
        blocked = {k: v[0] for k, v in engine.blocked.items()}
        print(f"  {name}: policy {engine.policy}, coverage {engine.coverage:.0%}, blocked {blocked or 'none'}")
    for name, why in report.skipped.items():
        print(f"  {name}: skipped ({why})")


if __name__ == "__main__":
    main()
