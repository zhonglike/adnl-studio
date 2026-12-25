#!/usr/bin/env python3
"""Phase 1 Studio acceptance tests: observer + command gateway.

Run: python3 studio/test_studio.py   (exit 0 = all pass)
Covers: six zones present, real Gate C numbers present, illegal commands
rejected, legal commands logged as events, read-only path never mutates store.
"""
import hashlib
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "entity"))

import observer  # noqa: E402
from command_gateway import CommandGateway, GatewayError  # noqa: E402
from adnl_entity import EntityStore  # noqa: E402

DEMO_STORE = os.path.join(HERE, "demo_store")
ZONES = ["Project", "Entity", "Neural", "Body", "Simulation Monitor", "Experiment Viewer"]


def store_hash(root):
    h = hashlib.sha256()
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            path = os.path.join(dirpath, name)
            h.update(os.path.relpath(path, root).encode())
            h.update(open(path, "rb").read())
    return h.hexdigest()


class ObserverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="adnl-studio-test-")
        cls.out = os.path.join(cls.tmp, "observer.html")
        cls.before = store_hash(DEMO_STORE)
        cls.data = observer.build(DEMO_STORE, cls.out)
        cls.page = open(cls.out, encoding="utf-8").read()

    def test_six_zones_present(self):
        for zone in ZONES:
            self.assertIn(f"<h2>{zone}</h2>", self.page, zone)

    def test_real_gate_c_numbers(self):
        for needle in ["10.7%", "CI[3.9, 25.5]", "18/20", "15/20", "22/400",
                       "PARTIAL", "0.304", "0.2715"]:
            self.assertIn(needle, self.page, needle)
        g = self.data["gate_c"]
        self.assertEqual(g["n"], 20)
        self.assertEqual(g["failing_seeds"], [100, 107, 109, 113, 115])

    def test_real_store_data(self):
        for needle in ["Alpha", "Beta", "LIF-dev-1", "two_joint_arm"]:
            self.assertIn(needle, self.page, needle)

    def test_observer_readonly_store_unchanged(self):
        self.assertEqual(self.before, store_hash(DEMO_STORE))


class GatewayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="adnl-gateway-test-")
        self.store = EntityStore(os.path.join(self.tmp, "store"))
        self.log = os.path.join(self.tmp, "events.jsonl")
        self.ui = CommandGateway(self.store, self.log)  # read-only UI channel
        self.editor = CommandGateway(self.store, self.log, allow_write=True)

    def test_illegal_commands_rejected(self):
        with self.assertRaises(GatewayError):      # not on whitelist
            self.editor.execute("DeleteEverything", {})
        with self.assertRaises(GatewayError):      # missing required param
            self.editor.execute("CreateModel", {"name": "x"})
        with self.assertRaises(GatewayError):      # wrong type
            self.editor.execute("CreateModel", {"name": 1, "architecture": "snn-lif"})
        with self.assertRaises(GatewayError):      # undeclared param
            self.editor.execute("CreateModel",
                                {"name": "x", "architecture": "snn-lif", "evil": 1})
        with self.assertRaises(GatewayError):      # bad enum
            self.editor.execute("CreateEntity",
                                {"name": "x", "model_id": "m", "mode": "flying"})
        with self.assertRaises(GatewayError):      # write on read-only UI channel
            self.ui.execute("CreateModel", {"name": "x", "architecture": "snn-lif"})
        with self.assertRaises(GatewayError):      # write via readonly entry point
            self.editor.execute_readonly("CreateModel",
                                         {"name": "x", "architecture": "snn-lif"})
        self.assertEqual(self.store.models, {})    # nothing slipped through

    def test_legal_commands_logged_as_events(self):
        r = self.editor.execute("CreateModel",
                                {"name": "LIF-dev-1", "architecture": "snn-lif",
                                 "brain_config": {"neurons": 448, "inputs": 160}})
        self.assertIn("model_id", r)
        snap = self.ui.execute_readonly("GetSnapshot")
        self.assertEqual(len(snap["models"]), 1)
        events = [json.loads(line) for line in open(self.log, encoding="utf-8")]
        accepted = [e for e in events if e["status"] == "accepted"]
        self.assertEqual([e["command"] for e in accepted], ["CreateModel", "GetSnapshot"])
        self.assertEqual([e["kind"] for e in accepted], ["write", "read"])

    def test_readonly_does_not_change_store(self):
        self.editor.execute("CreateModel", {"name": "m", "architecture": "snn-lif"})
        before = store_hash(self.store.root)
        self.ui.execute_readonly("ListEntities")
        self.ui.execute_readonly("ListModels")
        self.ui.execute("GetSnapshot")
        with self.assertRaises(GatewayError):
            self.ui.execute("CreateEntity", {"name": "x", "model_id": "m"})
        self.assertEqual(before, store_hash(self.store.root))


if __name__ == "__main__":
    unittest.main(verbosity=2)
