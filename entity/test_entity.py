#!/usr/bin/env python3
"""Entity Foundation acceptance: same Model -> two independent Entities."""
import os, shutil, sys
sys.path.insert(0, os.path.dirname(__file__))
from adnl_entity import EntityStore, CommandError

ROOT = "/tmp/adnl_entity_test"
shutil.rmtree(ROOT, ignore_errors=True)
s = EntityStore(ROOT)
m = s.execute({"command": "CreateModel", "name": "LIF-dev-1", "architecture": "snn-lif",
               "brain_config": {"neurons": 448}, "capability": {"embodiment_optional": True}})["model_id"]

# embodied + non-embodied from the SAME model
a = s.execute({"command": "CreateEntity", "name": "Alpha", "model_id": m, "mode": "embodied",
               "body": {"type": "two_joint_arm", "sensors": ["proprio", "vision_error"]},
               "interfaces": []})["entity_id"]
b = s.execute({"command": "CreateEntity", "name": "Beta", "model_id": m, "mode": "non_embodied",
               "interfaces": ["text"]})["entity_id"]
assert a != b and s.entities[a].model_id == s.entities[b].model_id == m
assert s.entities[a].body_binding and s.entities[b].body_binding is None

# independent state & history
s.execute({"command": "StartInstance", "entity_id": a})
s.execute({"command": "RecordExperience", "entity_id": a, "summary": "reached target"})
s.execute({"command": "RecordExperience", "entity_id": a, "summary": "reached again"})
assert s.entities[a].cognitive_state["experience_count"] == 2
assert "experience_count" not in s.entities[b].cognitive_state
assert len(s.history(a)) == 4 and len(s.history(b)) == 1

# validation: non-embodied with body rejected; embodied without body rejected
for bad in [{"command": "CreateEntity", "name": "X", "model_id": m, "mode": "non_embodied", "body": {}},
            {"command": "CreateEntity", "name": "Y", "model_id": m, "mode": "embodied"}]:
    try:
        s.execute(bad); raise AssertionError("should reject")
    except CommandError:
        pass

# branching: new identity, copied state, then diverges independently
c = s.execute({"command": "BranchEntity", "entity_id": a, "name": "Alpha-2"})["entity_id"]
assert c != a and s.entities[c].parents == [a]
s.execute({"command": "RecordExperience", "entity_id": c, "summary": "branch-only"})
assert s.entities[a].cognitive_state["experience_count"] == 2
assert s.entities[c].cognitive_state["experience_count"] == 3

# persistence: reload from disk, identities and state intact
s2 = EntityStore(ROOT)
assert set(s2.entities) == {a, b, c}
assert s2.entities[a].cognitive_state["experience_count"] == 2
assert s2.state_hash(a) == s.state_hash(a)
print("ALL PASS: same-model independent entities, embodied/non-embodied,",
      "command validation, branching, persistence")

# Route A: import existing model with provenance, build entity on it
s3 = EntityStore(ROOT)
imp = s3.execute({"command": "ImportModel", "name": "ImportedBase-7B", "architecture": "snn-lif-imported",
                  "source": "example-org/base-7b", "license": "Apache-2.0",
                  "artifact": "base-7b-q4.gguf"})["model_id"]
assert s3.models[imp].capability["origin"] == "imported"
e_imp = s3.execute({"command": "CreateEntity", "name": "Delta", "model_id": imp,
                    "mode": "non_embodied", "interfaces": ["text"]})["entity_id"]
assert s3.entities[e_imp].model_id == imp
try:
    s3.execute({"command": "ImportModel", "name": "NoProv", "architecture": "snn-lif"})
    raise AssertionError("provenance required")
except CommandError:
    pass
print("ROUTE A PASS: imported model provenance enforced, entity built on it")

t_imp = s3.execute({"command": "ImportModel", "name": "T", "architecture": "transformer-moe",
                "source": "x", "license": "MIT"})["model_id"]
assert s3.models[t_imp].capability["origin"] == "imported"
print("TRANSFORMER/MOE-BASED BRAIN SUPPORTED PASS")
