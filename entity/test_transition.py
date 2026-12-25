#!/usr/bin/env python3
"""Transition acceptance: ID stable, classification explicit, rollback exact."""
import os, shutil, sys
sys.path.insert(0, os.path.dirname(__file__))
from adnl_entity import EntityStore
from adnl_transition import transition

ROOT = "/tmp/adnl_transition_test"
shutil.rmtree(ROOT, ignore_errors=True)
s = EntityStore(ROOT)
m = s.execute({"command": "CreateModel", "name": "LIF-dev-1", "architecture": "snn-lif"})["model_id"]
e = s.execute({"command": "CreateEntity", "name": "Gamma", "model_id": m,
               "mode": "non_embodied", "interfaces": ["text"]})["entity_id"]
s.execute({"command": "RecordExperience", "entity_id": e, "summary": "learned via text"})

# non-embodied -> embodied
r = transition(s, e, {"type": "two_joint_arm"})
assert r["result"] == "committed" and s.entities[e].entity_id == e
assert s.entities[e].body_binding["type"] == "two_joint_arm"
assert s.entities[e].cognitive_state["experience_count"] == 1  # memory preserved
assert any("new_motor:shoulder" in x for x in r["transformed"])

# embodied A -> embodied B: arm channels inaccessible (not lost), shared preserved
r = transition(s, e, {"type": "mobile_base"})
assert r["result"] == "committed"
assert "motor:shoulder" in r["inaccessible"] and "sensor:vision_error" in r["preserved"]
assert r["lost"] == []

# embodied -> non-embodied: identity/history intact
r = transition(s, e, None)
assert r["result"] == "committed" and s.entities[e].body_binding is None
assert s.entities[e].cognitive_state["experience_count"] == 1
assert len(s.entities[e].development_state["embodiment_history"]) == 3

# failure rollback: exact state restored, id unchanged
before = s.state_hash(e)
r = transition(s, e, {"type": "two_joint_arm"}, fail_at="validation")
assert r["result"] == "rolled_back" and s.state_hash(e) == before
assert s.entities[e].body_binding is None

# unknown body rejected with rollback
r = transition(s, e, {"type": "dragon"})
assert r["result"] == "rolled_back" and s.state_hash(e) == before

# persistence of transition history
s2 = EntityStore(ROOT)
assert s2.entities[e].development_state["embodiment_history"]
print("ALL PASS: attach/detach/switch, preserved/inaccessible classification,",
      "rollback exact, identity stable, reports written")
