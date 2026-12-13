import asyncio
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import sqlite3
import tempfile
import unittest

from parion import (
    BrainstormSession, Catalog, Classifier, Judgment, Measurement, ModelProfile,
    NoCompatibleModel, Policy, PolicyUnsatisfied, Registry, Request, Router,
)


class RevisionSessions(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "catalog.db"
        self.registry = Registry(self.path)
        await self.registry.register(ModelProfile(
            "writer", "one", capabilities={"tools"}, max_input_tokens=5,
            measurements={"brainstorm": Measurement("original", .8, 3, 20)}))
        self.session = BrainstormSession("writer", "one")

    async def test_refresh_separates_new_conversations_from_existing_sessions(self):
        await self.registry.register(ModelProfile(
            "writer", "two", measurements={"brainstorm": Measurement("new", 1, 3, 5)}))
        router = Router(Registry(self.path).catalog())
        self.assertEqual([m.revision for m in router.catalog.models], ["two"])
        fresh = await router.select_turn(Request("brainstorm"))
        self.assertEqual((fresh.decision.revision, fresh.session.revision), ("two", "two"))

        restored = BrainstormSession(**asdict(self.session))
        request = Request("continue", required={"tools"}, input_tokens=4)
        result = await router.select_turn(request, Policy(max_total_ms=30), session=restored)
        self.assertEqual((result.decision.revision, result.decision.p95_ms, result.session),
                         ("one", 20, restored))
        with self.assertRaises(PolicyUnsatisfied):
            await router.select_turn(request, Policy(max_total_ms=10), session=restored)
        with self.assertRaises(NoCompatibleModel):
            await router.select_turn(Request("continue", input_tokens=6), session=restored)
        with self.assertRaises(NoCompatibleModel):
            await router.select_turn(request, subtask=True, session=restored)
        subtask = await router.select_turn(Request("compare"), session=restored, subtask=True)
        self.assertEqual((subtask.decision.revision, subtask.session), ("two", restored))

    async def test_decommission_is_durable_and_keeps_snapshots_consistent(self):
        await self.registry.register(ModelProfile("writer", "two"))
        before = Router(self.registry.catalog())
        self.registry.decommission("writer", "one")
        self.registry.decommission("writer", "one")
        await self.registry.register(before.catalog.resolve_revision("writer", "one"))
        after = Router(Registry(self.path).catalog())
        with self.assertRaisesRegex(NoCompatibleModel, "unavailable"):
            await after.select_turn(Request("continue"), session=self.session)
        self.assertEqual((await after.select(Request("compare"))).revision, "two")
        self.assertEqual((await before.select_turn(Request("continue"),
                                                   session=self.session)).decision.revision, "one")

    async def test_decommissioning_latest_does_not_promote_a_superseded_revision(self):
        await self.registry.register(ModelProfile("writer", "two"))
        self.registry.decommission("writer", "two")
        router = Router(self.registry.catalog())
        with self.assertRaises(NoCompatibleModel):
            await router.select_turn(Request("brainstorm"))
        self.assertEqual((await router.select_turn(Request("continue"),
                                                   session=self.session)).decision.revision, "one")
        with self.assertRaises(KeyError):
            self.registry.decommission("writer", "unknown")

    async def test_upgrade_of_existing_registry_preserves_revisions(self):
        # Reproduce the schema before revision availability tracking.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP TABLE decommissioned_revisions")
        upgraded = Registry(self.path)
        await upgraded.register(ModelProfile("writer", "two"))
        upgraded.decommission("writer", "one")
        catalog = upgraded.catalog()
        self.assertIsNone(catalog.resolve_revision("writer", "one"))
        self.assertEqual(catalog.models[0].revision, "two")

    async def test_refresh_during_classification_pins_the_revision_that_was_selected(self):
        started, resume = asyncio.Event(), asyncio.Event()

        async def classify(*_):
            started.set()
            await resume.wait()
            return Judgment("brainstorm", "writer")

        writer = ModelProfile("writer", "one", strengths={"brainstorm": 1})
        worker = ModelProfile("worker", strengths={"implementation": 1})
        router = Router(Catalog([writer, worker]), classifier=Classifier(classify))
        selection = asyncio.create_task(router.select_turn(Request("hello")))
        await asyncio.wait_for(started.wait(), 1)
        router.catalog = Catalog([ModelProfile("writer", "two"), worker], retained=[writer])
        resume.set()
        turn = await selection
        self.assertEqual((turn.decision.revision, turn.session), ("one", self.session))
