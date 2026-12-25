#!/usr/bin/env python3
"""ADNL Entity Foundation prototype (GPT Step 1).

Four independent objects: Model / Entity / Instance / Version.
Entity is NOT an instance of a Model: one model can serve many entities,
each with its own identity, state, history and instances.
Creation goes through Commands validated by the store (Core stand-in);
AI Architect proposals would arrive as command sequences for review.
Persistence: one folder per entity (entity.json + history.jsonl + state.json).
Identity continuity is an engineering record rule, not proof of consciousness.
"""
import json, os, time, uuid, hashlib
from dataclasses import dataclass, field, asdict

def _id(prefix): return f"{prefix}_{uuid.uuid4().hex[:12]}"
def _now(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

@dataclass
class Model:
    model_id: str; name: str; architecture: str  # e.g. 'snn-lif', 'hybrid', 'transformer'
    brain_config: dict = field(default_factory=dict)
    capability: dict = field(default_factory=dict)  # includes origin: native|imported
    version: int = 1

@dataclass
class Version:
    version_id: str; entity_id: str; kind: str  # model|definition|development|config
    ref: str; created_at: str; note: str = ""

@dataclass
class Instance:
    instance_id: str; entity_id: str; state: str = "created"  # created|running|paused|migrated|terminated
    runtime: dict = field(default_factory=dict)

@dataclass
class Entity:
    entity_id: str; name: str; created_at: str; origin: str  # created|branched|offspring|imported
    model_id: str; model_version: int
    identity: dict = field(default_factory=dict)       # permanent record
    cognitive_state: dict = field(default_factory=dict)
    development_state: dict = field(default_factory=lambda: {"stage": "initial"})
    body_binding: dict | None = None                   # None = non-embodied
    interface_bindings: list = field(default_factory=list)
    lifecycle: str = "created"                         # created|active|paused|terminated
    parents: list = field(default_factory=list)

class CommandError(Exception): pass

class EntityStore:
    """Core stand-in: validates commands, owns entity truth, persists to disk."""
    def __init__(self, root):
        self.root = root; os.makedirs(root, exist_ok=True)
        self.models = {}; self.entities = {}; self.instances = {}; self.versions = []
        self._load_index()

    # ---------- persistence ----------
    def _index_path(self): return os.path.join(self.root, "index.json")
    def _load_index(self):
        if os.path.exists(self._index_path()):
            d = json.load(open(self._index_path()))
            self.models = {k: Model(**v) for k, v in d["models"].items()}
            self.entities = {k: Entity(**v) for k, v in d["entities"].items()}
            self.instances = {k: Instance(**v) for k, v in d["instances"].items()}
            self.versions = [Version(**v) for v in d["versions"]]
    def _save(self):
        d = {"models": {k: asdict(v) for k, v in self.models.items()},
             "entities": {k: asdict(v) for k, v in self.entities.items()},
             "instances": {k: asdict(v) for k, v in self.instances.items()},
             "versions": [asdict(v) for v in self.versions]}
        json.dump(d, open(self._index_path(), "w"), indent=1, ensure_ascii=False)
        for e in self.entities.values():
            edir = os.path.join(self.root, "entities", e.entity_id)
            os.makedirs(edir, exist_ok=True)
            json.dump(asdict(e), open(os.path.join(edir, "entity.json"), "w"), indent=1, ensure_ascii=False)
    def _history(self, entity_id, event):
        edir = os.path.join(self.root, "entities", entity_id); os.makedirs(edir, exist_ok=True)
        with open(os.path.join(edir, "history.jsonl"), "a") as f:
            f.write(json.dumps({"at": _now(), **event}, ensure_ascii=False) + "\n")
    def history(self, entity_id):
        p = os.path.join(self.root, "entities", entity_id, "history.jsonl")
        return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

    # ---------- commands ----------
    def execute(self, cmd):
        kind = cmd.get("command")
        handler = getattr(self, f"cmd_{kind}", None)
        if handler is None: raise CommandError(f"unknown command {kind}")
        result = handler(cmd)
        self._save()
        return result

    def cmd_CreateModel(self, cmd):
        m = Model(_id("model"), cmd["name"], cmd["architecture"],
                  cmd.get("brain_config", {}), cmd.get("capability", {}))
        self.models[m.model_id] = m
        return {"event": "ModelCreated", "model_id": m.model_id}

    def cmd_ImportModel(self, cmd):
        # Route A: existing model as foundation. Provenance is mandatory:
        # imported models must never be presented as native/from-scratch.
        for field in ("name", "architecture", "source", "license"):
            if not cmd.get(field):
                raise CommandError(f"import requires {field} (provenance)")
        m = Model(_id("model"), cmd["name"], cmd["architecture"],
                  cmd.get("brain_config", {}),
                  {**cmd.get("capability", {}), "origin": "imported",
                   "source": cmd["source"], "license": cmd["license"],
                   "artifact": cmd.get("artifact")})
        self.models[m.model_id] = m
        return {"event": "ModelImported", "model_id": m.model_id, "origin": "imported"}

    def cmd_CreateEntity(self, cmd):
        model = self.models.get(cmd["model_id"])
        if model is None: raise CommandError("model not found")
        mode = cmd.get("mode", "non_embodied")
        if mode not in ("embodied", "non_embodied"): raise CommandError("bad mode")
        if mode == "embodied" and not cmd.get("body"):
            raise CommandError("embodied creation requires body definition")
        if mode == "non_embodied" and cmd.get("body") is not None:
            raise CommandError("non-embodied creation must not carry a body; attach later via transition")
        e = Entity(_id("entity"), cmd["name"], _now(), cmd.get("origin", "created"),
                   model.model_id, model.version,
                   identity={"permanent_id": None, "source": cmd.get("source", "user")},
                   body_binding=cmd.get("body"),
                   interface_bindings=cmd.get("interfaces", []),
                   parents=cmd.get("parents", []))
        e.identity["permanent_id"] = e.entity_id
        self.entities[e.entity_id] = e
        self.versions.append(Version(_id("ver"), e.entity_id, "definition", model.model_id, _now(), "created"))
        self._history(e.entity_id, {"event": "EntityCreated", "mode": mode, "model_id": model.model_id})
        return {"event": "EntityCreated", "entity_id": e.entity_id}

    def cmd_StartInstance(self, cmd):
        e = self._entity(cmd["entity_id"])
        if e.lifecycle == "terminated": raise CommandError("entity terminated")
        inst = Instance(_id("inst"), e.entity_id, "running", cmd.get("runtime", {}))
        self.instances[inst.instance_id] = inst
        e.lifecycle = "active"
        self._history(e.entity_id, {"event": "InstanceStarted", "instance_id": inst.instance_id})
        return {"event": "InstanceStarted", "instance_id": inst.instance_id}

    def cmd_PauseInstance(self, cmd):
        inst = self.instances.get(cmd["instance_id"])
        if inst is None or inst.state != "running": raise CommandError("instance not running")
        inst.state = "paused"
        self._history(inst.entity_id, {"event": "InstancePaused", "instance_id": inst.instance_id})
        return {"event": "InstancePaused"}

    def cmd_RecordExperience(self, cmd):
        e = self._entity(cmd["entity_id"])
        e.cognitive_state.setdefault("experience_count", 0)
        e.cognitive_state["experience_count"] += 1
        e.cognitive_state["last_experience"] = cmd["summary"]
        self._history(e.entity_id, {"event": "Experience", "summary": cmd["summary"],
                                     "source": cmd.get("source", "entity_development")})
        return {"event": "ExperienceRecorded"}

    def cmd_BranchEntity(self, cmd):
        src = self._entity(cmd["entity_id"])
        import copy
        e = copy.deepcopy(src)
        e.entity_id = _id("entity"); e.name = cmd["name"]; e.origin = "branched"
        e.created_at = _now(); e.parents = [src.entity_id]; e.lifecycle = "created"
        e.identity = {"permanent_id": e.entity_id, "source": "branch", "branched_from": src.entity_id}
        self.entities[e.entity_id] = e
        self.versions.append(Version(_id("ver"), e.entity_id, "definition", src.model_id, _now(), "branched"))
        self._history(e.entity_id, {"event": "EntityBranched", "from": src.entity_id})
        return {"event": "EntityBranched", "entity_id": e.entity_id}

    def _entity(self, entity_id):
        e = self.entities.get(entity_id)
        if e is None: raise CommandError("entity not found")
        return e

    def state_hash(self, entity_id):
        e = self._entity(entity_id)
        return hashlib.sha256(json.dumps(asdict(e), sort_keys=True).encode()).hexdigest()[:16]
