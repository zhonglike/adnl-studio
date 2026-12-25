#!/usr/bin/env python3
"""Embodiment Transition System prototype (GPT Step 2).

Five-step protocol: Snapshot -> Compatibility Analysis -> State Mapping ->
Validation -> Commit or Rollback. State classified Preserved / Transformed /
Inaccessible / Lost (Inaccessible != Lost: data kept, current body cannot
use it; may recover with a compatible body). Every transition emits a
report with State Preservation and Behavioral Continuity kept separate.
Entity ID never resets; original checkpoint never overwritten.
"""
import copy, json, os
from adnl_entity import EntityStore, CommandError, _now, _id

# sensor/motor channels each body type provides
BODY_CHANNELS = {
    "two_joint_arm": {"sensors": ["proprio_q", "proprio_qvel", "vision_error"],
                      "motors": ["shoulder", "elbow"]},
    "mobile_base": {"sensors": ["proprio_q", "lidar", "vision_error"],
                    "motors": ["wheel_l", "wheel_r"]},
    None: {"sensors": [], "motors": []},
}

class TransitionError(Exception): pass

def transition(store: EntityStore, entity_id: str, target_body: dict | None,
               fail_at: str | None = None) -> dict:
    e = store._entity(entity_id)
    source_body = e.body_binding
    # 1. Snapshot (never overwrite original)
    snap_dir = os.path.join(store.root, "entities", entity_id, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    snap_id = _id("snap")
    snap_path = os.path.join(snap_dir, snap_id + ".json")
    snapshot = copy.deepcopy(e.__dict__)
    json.dump(snapshot, open(snap_path, "w"), indent=1, ensure_ascii=False)

    report = {"report": "EMBODIMENT_TRANSITION_REPORT", "entity_id": entity_id,
              "at": _now(), "source_body": source_body, "target_body": target_body,
              "snapshot": snap_id, "preserved": [], "transformed": [],
              "inaccessible": [], "lost": [], "failures": []}
    try:
        # 2. Compatibility analysis
        if target_body is not None and target_body.get("type") not in BODY_CHANNELS:
            raise TransitionError(f"unknown body type {target_body.get('type')}")
        if fail_at == "compatibility":
            raise TransitionError("injected compatibility failure")
        src_ch = BODY_CHANNELS[source_body["type"]] if source_body else BODY_CHANNELS[None]
        tgt_ch = BODY_CHANNELS[target_body["type"]] if target_body else BODY_CHANNELS[None]

        # 3. State mapping / classification
        report["preserved"] += ["entity_id", "identity", "history",
                                "cognitive_state", "development_state", "model_binding"]
        shared_s = set(src_ch["sensors"]) & set(tgt_ch["sensors"])
        only_src_s = set(src_ch["sensors"]) - set(tgt_ch["sensors"])
        shared_m = set(src_ch["motors"]) & set(tgt_ch["motors"])
        only_src_m = set(src_ch["motors"]) - set(tgt_ch["motors"])
        report["preserved"] += [f"sensor:{c}" for c in sorted(shared_s)]
        report["preserved"] += [f"motor:{c}" for c in sorted(shared_m)]
        # body-specific experience stays in history; channels become inaccessible, not lost
        report["inaccessible"] += [f"sensor:{c}" for c in sorted(only_src_s)]
        report["inaccessible"] += [f"motor:{c}" for c in sorted(only_src_m)]
        new_s = set(tgt_ch["sensors"]) - set(src_ch["sensors"])
        new_m = set(tgt_ch["motors"]) - set(src_ch["motors"])
        report["transformed"] += [f"new_sensor:{c} (requires adaptation)" for c in sorted(new_s)]
        report["transformed"] += [f"new_motor:{c} (requires adaptation)" for c in sorted(new_m)]
        if source_body and target_body and source_body["type"] != target_body["type"]:
            report["transformed"].append("body_schema: remapped")
        # nothing is silently lost in this prototype; lost stays explicit-empty
        if fail_at == "mapping":
            raise TransitionError("injected mapping failure")

        # 4. Validation
        assert e.entity_id == entity_id
        if fail_at == "validation":
            raise TransitionError("injected validation failure")

        # 5. Commit
        e.body_binding = target_body
        e.development_state.setdefault("embodiment_history", []).append(
            {"at": _now(), "from": source_body, "to": target_body, "snapshot": snap_id})
        store._history(entity_id, {"event": "EmbodimentTransition",
                                   "from": source_body, "to": target_body})
        store._save()
        report["result"] = "committed"
    except Exception as ex:
        # Rollback: restore snapshot exactly, entity id unchanged
        restored = copy.deepcopy(snapshot)
        e.__dict__.clear(); e.__dict__.update(restored)
        store._history(entity_id, {"event": "EmbodimentTransitionRolledBack",
                                   "reason": str(ex), "snapshot": snap_id})
        store._save()
        report["result"] = "rolled_back"
        report["failures"].append(str(ex))

    total = sum(len(report[k]) for k in ("preserved", "transformed", "inaccessible", "lost"))
    report["state_preservation"] = {
        k: (len(report[k]) / total if total else 1.0)
        for k in ("preserved", "transformed", "inaccessible", "lost")}
    report["behavioral_continuity"] = "NOT_MEASURED (requires task revalidation)"
    rdir = os.path.join(store.root, "entities", entity_id, "transitions")
    os.makedirs(rdir, exist_ok=True)
    json.dump(report, open(os.path.join(rdir, _id("trep") + ".json"), "w"),
              indent=1, ensure_ascii=False)
    return report
