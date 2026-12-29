"""Several evidence packs behind one engine, applied only to the calls they describe.

A pack measures one kind of work (agentic coding, single-turn verifiable tasks, tool-using workflows...). A rule
that is safe on one kind of work can lose quality on another, so a pack's evidence is applied only to the calls
it describes:

- the host may name the pack (``pack=``), once per application or per call;
- otherwise the call's shape selects the packs: whether it requires tools, and whether it continues a
  conversation (history or an earlier turn in the session). No prompt is classified;
- when no deciding pack describes the call, the reference is served.

Packs play one of two roles. **Deciding** packs (stable packs by default, experimental ones too with
``experimental=True``) choose configurations. **Guard** packs (by default the experimental packs that are not
deciding) can only veto: a rule chosen for a call is served only if every pack that describes the call, deciding
or guard, measured it with enough clustered evidence and does not see its acceptance fall below the reference's
by more than ``max_net_loss``. A guard never makes the router switch; it can only keep the reference.

How the deciding packs choose:

- by default each deciding pack is calibrated on its own, with the host's preferences; when several describe a
  call, their choices must agree, or the reference is served;
- with ``pool=True`` the deciding packs are pooled into one evidence set, each pack's clusters kept apart, and
  one engine calibrates one rule on all of them: more clusters, so tighter bounds, for a rule that has to hold
  on every kind of work at once. Calls with the same shape cannot be told apart, so a rule that holds on all
  of them is what the evidence can support. The veto still applies per pack.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from .contextual import ContextualEvidence, Embedding, Neighborhood, PairedCase
from .generalist import GeneralistEngine
from .pretrained import NO_FEATURES, PACKAGED, available_packs, match_pack, read_pack
from .transports import Invocation

_KEPT = ("packs_disagree", "no_pack_for_call", "pack_vetoes_rule")
_REPLACED = "vetoed_rule_replaced"


@dataclass(frozen=True)
class Route:
    """How the router decided one call."""

    packs: tuple             # deciding packs that describe the call (or the one named)
    picks: MappingProxyType  # deciding pack (or "pooled") -> configuration its calibrated engine chose
    profile_id: str          # the configuration served
    reason: str              # "one_pack", "packs_agree", "pooled_rule", "vetoed_rule_replaced" (a pack vetoed
                             # the first rule and the best rule every pack admits is served), or why the
                             # reference is kept: "packs_disagree", "no_pack_for_call", "pack_vetoes_rule"
    vetoes: tuple = ()       # packs (deciding or guard) that vetoed the rule


@dataclass(frozen=True)
class RouterReport:
    """``PackRouter.preflight``: the route for each kind of call and each engine's ``PolicyReport``."""

    shapes: MappingProxyType     # "no tools, single turn", ... -> Route
    engines: MappingProxyType    # deciding pack (or "pooled") -> PolicyReport
    keeps_reference: bool        # every kind of call is served the reference
    skipped: MappingProxyType    # packs that could not calibrate this catalog, with the reason


def _shape(call, session):
    call = Invocation(call) if isinstance(call, str) else call
    return "tools" in call.required, bool(call.history) or session.last is not None


def _describes(applies, shape):
    tools, multi_turn = shape
    return applies["tools"] in (None, tools) and applies["multi_turn"] in (None, multi_turn)


class PackRouter:
    """Calibrated engines per evidence pack, sharing one catalog and one reference."""

    def __init__(self, engines, *, applies_to, skipped=None, pooled=None, guards=None):
        engines, guards = dict(engines), dict(guards or {})
        if not engines:
            raise ValueError("a router needs at least one calibrated engine")
        if set(engines) & set(guards):
            raise ValueError("a pack either decides or guards")
        every = {**engines, **guards}
        references = {e.reference for e in every.values()} | ({pooled.reference} if pooled else set())
        catalogs = {tuple(e.catalog) for e in every.values()} | ({tuple(pooled.catalog)} if pooled else set())
        if len(references) != 1 or len(catalogs) != 1:
            raise ValueError("every engine of a router must share the catalog and the reference")
        for name, engine in every.items():
            if not isinstance(engine, GeneralistEngine) or engine.calibration is None:
                raise ValueError(f"{name}: engines must be calibrated GeneralistEngine instances")
            if name not in applies_to:
                raise ValueError(f"{name}: say which calls the pack describes")
        if pooled is not None and (not isinstance(pooled, GeneralistEngine) or pooled.calibration is None):
            raise ValueError("the pooled engine must be a calibrated GeneralistEngine")
        self.engines = MappingProxyType(engines)
        self.guards = MappingProxyType(guards)
        self.applies_to = MappingProxyType({k: dict(applies_to[k]) for k in every})
        self.reference = references.pop()
        self.skipped = MappingProxyType(dict(skipped or {}))
        self.pooled = pooled
        self._domain = {}   # pack -> its global assessment, for vetoes

    @classmethod
    def pretrained(cls, deployments, *, reference, max_output_tokens, packs=None, experimental=False,
                   guards=None, pool=False, preferences=None, pack_options=None, keep=(), equivalences=(), **options):
        """A router calibrated on evidence packs, offline.

        ``packs`` lists the deciding packs (packaged IDs, paths or dicts); by default every packaged stable pack,
        and the experimental ones too with ``experimental``. ``guards`` lists packs that may only veto; by
        default the packaged experimental packs that are not deciding (``()`` for none). Packs that cannot
        calibrate your catalog (reference not measured, no alternative, fewer than 4 clusters) are listed in
        ``skipped`` with the reason. ``pool`` calibrates one rule on all deciding packs together.
        ``pack_options`` maps a pack ID to extra ``GeneralistEngine.pretrained`` arguments (e.g.
        ``decision_space``); ``keep`` lists profile IDs to keep in every pack that measured them, even on part
        of its tasks. ``equivalences`` (``parion.portability.Equivalence``) apply to every pack."""
        deployments = tuple(deployments)
        if packs is None:
            packs = list(available_packs(experimental=experimental))
        if guards is None:
            guards = [k for k, v in PACKAGED.items() if v.status == "experimental"]
        engines, guard_engines, applies, skipped = {}, {}, {}, {}

        def load(pack, role):
            data = read_pack(pack)
            name = data["id"]
            if name in engines or name in guard_engines or name in skipped:
                if role == "guard":
                    return          # already deciding (or skipped): a guard adds nothing
                raise ValueError(f"pack {name!r} is listed twice")
            found = match_pack(deployments, reference, data, equivalences=equivalences)
            pack_keep = tuple(k for k in keep if k in found.sparse)
            if pack_keep:
                found = match_pack(deployments, reference, data, keep=pack_keep, equivalences=equivalences)
            if not found.reference_matched:
                skipped[name] = f"the reference {reference!r} was not measured in this pack"
            elif len(found.configurations) < 2:
                skipped[name] = "no alternative to the reference was measured in this pack"
            elif found.clusters < 4:
                skipped[name] = f"{found.clusters} clusters measured on your catalog; calibration needs 4"
            if name in skipped:
                return
            extra = dict((pack_options or {}).get(name, {}))
            engine = GeneralistEngine.pretrained(deployments, reference=reference,
                                                 max_output_tokens=max_output_tokens, preferences=preferences,
                                                 pack=data, keep=pack_keep, equivalences=equivalences, **extra,
                                                 **options)
            (engines if role == "decide" else guard_engines)[name] = engine
            applies[name] = found.applies_to

        for pack in packs:
            load(pack, "decide")
        for pack in guards:
            load(pack, "guard")
        if not engines:
            raise ValueError(f"no evidence pack can calibrate this catalog: {skipped}")
        pooled = None
        if pool:
            pooled = GeneralistEngine(deployments, reference=reference, max_output_tokens=max_output_tokens,
                                      preferences=preferences, contextual=pooled_evidence(engines), **options)
            pooled.calibrate(neighborhoods=(Neighborhood(),))
        return cls(engines, applies_to=applies, skipped=skipped, pooled=pooled, guards=guard_engines)

    @property
    def calibrations(self):
        """The policy each deciding pack's engine serves (``ContextualCalibration``), plus "pooled" if any."""
        out = {k: e.calibration for k, e in self.engines.items()}
        if self.pooled is not None:
            out["pooled"] = self.pooled.calibration
        return MappingProxyType(out)

    def packs_for(self, call, session, pack=None):
        """The deciding packs for this call: the one named, or those whose kind of call matches its shape."""
        if pack is not None:
            known = {*self.engines, *self.guards, *self.skipped}
            name = pack if isinstance(pack, str) and (pack in known or pack in PACKAGED) else read_pack(pack)["id"]
            if name not in self.engines:
                reason = self.skipped.get(name, "guard only" if name in self.guards else "not loaded")
                raise ValueError(f"pack {name!r} does not decide on this router ({reason})")
            return (name,)
        shape = _shape(call, session)
        return tuple(k for k in self.engines if _describes(self.applies_to[k], shape))

    def guards_for(self, call, session, pack=None):
        """The guard packs that describe this call (none when a pack is named)."""
        if pack is not None:
            return ()
        shape = _shape(call, session)
        return tuple(k for k in self.guards if _describes(self.applies_to[k], shape))

    def admits(self, pack, profile_id):
        """Whether ``pack`` lets a rule use ``profile_id``: it measured it with enough clustered evidence,
        and its acceptance there is within ``max_net_loss`` of the reference's."""
        if profile_id == self.reference:
            return True
        engine = self.engines.get(pack) or self.guards[pack]
        if pack not in self._domain:
            self._domain[pack] = engine.contextual.assess(None)
        found = self._domain[pack]
        if profile_id not in found:
            return False
        return found[self.reference].quality - found[profile_id].quality <= engine.preferences.max_net_loss

    def _keep_reference(self, engine, call, session, budget, constraints, names, picks, reason, vetoes=()):
        allowed = {self.reference}
        if constraints.get("allowed") is not None and self.reference not in constraints["allowed"]:
            allowed = set()
        kept = engine.decide(call, session, budget=budget, **{**constraints, "allowed": allowed})
        warnings = kept.warnings + (reason,) + tuple(f"{k} chose {v}" for k, v in picks.items()) + tuple(
            f"{k} vetoed" for k in vetoes)
        choice = replace(kept, reason=reason, warnings=warnings, packs=names)
        return Route(names, picks, choice.profile.id, reason, tuple(vetoes)), choice, engine

    def _route(self, call, session, *, budget, pack=None, **constraints):
        names = self.packs_for(call, session, pack)
        if not names:
            return self._keep_reference(self.pooled or next(iter(self.engines.values())), call, session, budget,
                                        constraints, names, MappingProxyType({}), "no_pack_for_call")
        if self.pooled is not None:
            engine = self.pooled
            choice = engine.decide(call, session, budget=budget, **constraints)
            picks = MappingProxyType({"pooled": choice.profile.id})
            reason = "pooled_rule"
        else:
            choices = {k: self.engines[k].decide(call, session, budget=budget, **constraints) for k in names}
            picks = MappingProxyType({k: c.profile.id for k, c in choices.items()})
            engine = self.engines[names[0]]
            if len(set(picks.values())) != 1:
                return self._keep_reference(engine, call, session, budget, constraints, names, picks,
                                            "packs_disagree")
            choice = choices[names[0]]
            reason = "one_pack" if len(names) == 1 else "packs_agree"
        describing = names + self.guards_for(call, session, pack)
        vetoes = [k for k in describing if not self.admits(k, choice.profile.id)]
        if vetoes:
            # The vetoed rule is not the only candidate: the deciding engine chooses again among the
            # configurations every describing pack admits, under the same preferences and bounds.
            admitted = {k for k in engine.catalog if all(self.admits(p, k) for p in describing)}
            if constraints.get("allowed") is not None:
                admitted &= set(constraints["allowed"])
            if admitted - {self.reference}:
                alt = engine.decide(call, session, budget=budget, **{**constraints, "allowed": admitted})
                if alt.profile.id != self.reference:
                    warnings = alt.warnings + (_REPLACED,) + tuple(f"{k} chose {v}" for k, v in picks.items()) + tuple(
                        f"{k} vetoed {choice.profile.id}" for k in vetoes)
                    alt = replace(alt, reason=_REPLACED, warnings=warnings, packs=names)
                    return Route(names, picks, alt.profile.id, _REPLACED, tuple(vetoes)), alt, engine
            return self._keep_reference(engine, call, session, budget, constraints, names, picks,
                                        "pack_vetoes_rule", vetoes)
        choice = replace(choice, packs=names)
        return Route(names, picks, choice.profile.id, reason), choice, engine

    def preflight(self):
        """What the installed router does for every kind of call, before any traffic (``RouterReport``)."""
        from .generalist import Session
        shapes = {}
        for tools in (False, True):
            for multi in (False, True):
                call = Invocation("Complete the task.", required={"tools"} if tools else frozenset(),
                                  history=(("user", "Earlier turn."), ("assistant", "Earlier answer.")) if multi else ())
                label_ = ("tools" if tools else "no tools") + (", multi-turn" if multi else ", single turn")
                shapes[label_] = self.route(call, Session("preflight"), budget=2 ** 62)
        engines = {k: e.preflight() for k, e in self.engines.items()}
        if self.pooled is not None:
            engines["pooled"] = self.pooled.preflight()
        keeps = all(r.profile_id == self.reference for r in shapes.values())
        return RouterReport(MappingProxyType(shapes), MappingProxyType(engines), keeps, MappingProxyType(dict(self.skipped)))

    def route(self, call, session, *, budget, pack=None, **constraints):
        """How the router decides this call, with every deciding pack's own choice and any veto."""
        return self._route(call, session, budget=budget, pack=pack, **constraints)[0]

    def decide(self, call, session, *, budget, pack=None, **constraints):
        """The choice for one call (``Choice.packs`` names the deciding packs behind it)."""
        return self._route(call, session, budget=budget, pack=pack, **constraints)[1]

    async def serve(self, call, *, session, ledger, attempt_id, budget=None, accepted=None, pack=None,
                    **constraints):
        """One authorized dispatch through the engine that decided the call."""
        bound = 2 ** 62 if budget is None else budget   # the engine applies the ledger's balance when serving
        route, _, engine = self._route(call, session, budget=bound, pack=pack, **constraints)
        allowed = {route.profile_id, self.reference}
        if constraints.get("allowed") is not None:
            allowed &= set(constraints["allowed"])
        if route.profile_id == self.reference:
            allowed &= {self.reference}
        choice, receipt, session = await engine.serve(call, session=session, ledger=ledger, attempt_id=attempt_id,
                                                      budget=budget, accepted=accepted,
                                                      **{**constraints, "allowed": allowed})
        if route.reason in _KEPT:
            choice = replace(choice, reason=route.reason, warnings=choice.warnings + (route.reason,))
        return replace(choice, packs=route.packs), receipt, session


def pooled_evidence(engines):
    """One evidence set from several calibrated engines' evidence (same catalog and reference), each pack's
    cases and clusters prefixed with its name so that clusters of different packs stay apart."""
    engines = dict(engines)
    first = next(iter(engines.values())).contextual
    cases, identities = [], {}
    for name, engine in engines.items():
        evidence = engine.contextual
        identities.update(evidence.identities)
        cases += [PairedCase(f"{name}:{c.case_id}", f"{name}:{c.cluster}", None, c.outcomes) for c in evidence.cases]
    vectors = {c.case_id: Embedding(NO_FEATURES, (1.0,)) for c in cases}
    return ContextualEvidence(cases, first.reference, vectors, identities=identities, **first._options)


__all__ = ["PackRouter", "Route", "RouterReport", "PACKAGED", "pooled_evidence"]
