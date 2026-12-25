#!/usr/bin/env python3
"""Command Gateway prototype — the only door between UI and Core truth.

UI read-only isolation (Phase 1, GPT v0.3/v0.4 approved scope):
  * The Observer UI (observer.py) holds NO simulation/entity truth and has
    NO write path at all: it renders a snapshot from Query data only.
  * Any future interactive UI must talk to Core exclusively through this
    gateway. It may never import EntityStore and call execute() directly,
    never write store files, and never keep its own mutable copy of truth.
  * Read commands and write commands are separate whitelists with separate
    entry points. A gateway constructed for the UI is read-only by default
    (allow_write=False): write commands sent to it are rejected before any
    validation of their payload reaches the store, and the store is untouched.
  * Write access requires an explicitly constructed allow_write=True gateway
    (a separate, auditable channel — e.g. a future editor session), never a
    flag the UI can flip per-request.
  * Every command attempt (accepted or rejected) is appended to a JSONL
    event log, so UI/Core traffic is replayable and auditable.

Validation layers, in order: (1) command name must be on the whitelist for
the channel used; (2) parameters must match the declared schema (required
fields, types, enums, no undeclared fields); (3) only then is the command
handed to EntityStore, which applies its own domain rules.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "entity"))
from adnl_entity import EntityStore, CommandError  # noqa: E402


class GatewayError(Exception):
    """Raised for any command the gateway refuses (whitelist/schema/channel)."""


# Schema format: field -> {"type": type|tuple, "required": bool, "enum": [...]}
READ_COMMANDS = {
    "ListEntities": {},
    "ListModels": {},
    "GetEntity": {"entity_id": {"type": str, "required": True}},
    "GetSnapshot": {},
}

WRITE_COMMANDS = {
    "CreateModel": {
        "name": {"type": str, "required": True},
        "architecture": {"type": str, "required": True},
        "brain_config": {"type": dict, "required": False},
        "capability": {"type": dict, "required": False},
    },
    "ImportModel": {
        "name": {"type": str, "required": True},
        "architecture": {"type": str, "required": True},
        "source": {"type": str, "required": True},
        "license": {"type": str, "required": True},
        "brain_config": {"type": dict, "required": False},
        "capability": {"type": dict, "required": False},
        "artifact": {"type": (str, type(None)), "required": False},
    },
    "CreateEntity": {
        "name": {"type": str, "required": True},
        "model_id": {"type": str, "required": True},
        "mode": {"type": str, "required": False, "enum": ["embodied", "non_embodied"]},
        "body": {"type": (dict, type(None)), "required": False},
        "interfaces": {"type": list, "required": False},
        "origin": {"type": str, "required": False},
        "source": {"type": str, "required": False},
        "parents": {"type": list, "required": False},
    },
    "StartInstance": {
        "entity_id": {"type": str, "required": True},
        "runtime": {"type": dict, "required": False},
    },
    "PauseInstance": {
        "instance_id": {"type": str, "required": True},
    },
    "RecordExperience": {
        "entity_id": {"type": str, "required": True},
        "summary": {"type": str, "required": True},
        "source": {"type": str, "required": False},
    },
    "BranchEntity": {
        "entity_id": {"type": str, "required": True},
        "name": {"type": str, "required": True},
    },
}


def _validate_params(command, params, schema):
    if not isinstance(params, dict):
        raise GatewayError(f"{command}: params must be an object")
    unknown = sorted(set(params) - set(schema))
    if unknown:
        raise GatewayError(f"{command}: undeclared parameter(s) {unknown}")
    for field, rule in schema.items():
        if field not in params:
            if rule.get("required"):
                raise GatewayError(f"{command}: missing required parameter '{field}'")
            continue
        value = params[field]
        expected = rule["type"]
        # bool is a subclass of int; never let it pass as a number/str substitute.
        if isinstance(value, bool) and expected is not bool:
            raise GatewayError(f"{command}: parameter '{field}' has wrong type bool")
        if not isinstance(value, expected):
            raise GatewayError(
                f"{command}: parameter '{field}' must be {expected}, got {type(value).__name__}")
        if "enum" in rule and value not in rule["enum"]:
            raise GatewayError(f"{command}: parameter '{field}' must be one of {rule['enum']}")


class CommandGateway:
    """Whitelist + schema + event-log front door to an EntityStore.

    allow_write=False (default) is the UI channel: read commands only.
    allow_write=True is a separate editor/Core channel; the UI never gets one.
    """

    def __init__(self, store, event_log_path, allow_write=False):
        self.store = store
        self.event_log_path = event_log_path
        self.allow_write = allow_write

    # ---------- event log ----------
    def _log(self, command, kind, status, detail):
        event = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "command": command,
            "kind": kind,          # read | write | unknown
            "status": status,      # accepted | rejected
            "detail": detail,
        }
        parent = os.path.dirname(os.path.abspath(self.event_log_path))
        os.makedirs(parent, exist_ok=True)
        with open(self.event_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def events(self):
        if not os.path.exists(self.event_log_path):
            return []
        with open(self.event_log_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    # ---------- dispatch ----------
    def execute(self, command, params=None):
        """Dispatch one command. Write commands require allow_write=True."""
        params = params or {}
        if command in READ_COMMANDS:
            return self._execute_read(command, params)
        if command in WRITE_COMMANDS:
            if not self.allow_write:
                self._log(command, "write", "rejected",
                          "write command on read-only (UI) channel")
                raise GatewayError(
                    f"{command}: write commands are not available on the read-only UI channel")
            return self._execute_write(command, params)
        self._log(command, "unknown", "rejected", "command not on whitelist")
        raise GatewayError(f"unknown command {command!r}: not on whitelist")

    def execute_readonly(self, command, params=None):
        """UI entry point: read whitelist only, regardless of allow_write."""
        params = params or {}
        if command not in READ_COMMANDS:
            kind = "write" if command in WRITE_COMMANDS else "unknown"
            self._log(command, kind, "rejected", "not a read command")
            raise GatewayError(f"{command!r} is not a read command")
        return self._execute_read(command, params)

    def _execute_read(self, command, params):
        try:
            _validate_params(command, params, READ_COMMANDS[command])
            result = self._run_read(command, params)
        except GatewayError as e:
            self._log(command, "read", "rejected", str(e))
            raise
        self._log(command, "read", "accepted", {"result_keys": sorted(result)})
        return result

    def _execute_write(self, command, params):
        try:
            _validate_params(command, params, WRITE_COMMANDS[command])
            result = self.store.execute({"command": command, **params})
        except (GatewayError, CommandError, KeyError) as e:
            self._log(command, "write", "rejected", str(e))
            if isinstance(e, GatewayError):
                raise
            raise GatewayError(f"{command}: {e}") from e
        self._log(command, "write", "accepted", result)
        return result

    def _run_read(self, command, params):
        from dataclasses import asdict
        store = self.store
        if command == "ListEntities":
            return {"entities": [asdict(e) for e in store.entities.values()]}
        if command == "ListModels":
            return {"models": [asdict(m) for m in store.models.values()]}
        if command == "GetEntity":
            entity = store.entities.get(params["entity_id"])
            if entity is None:
                raise GatewayError(f"entity not found: {params['entity_id']}")
            return {"entity": asdict(entity), "history": store.history(entity.entity_id)}
        if command == "GetSnapshot":
            return {
                "entities": [asdict(e) for e in store.entities.values()],
                "models": [asdict(m) for m in store.models.values()],
                "instances": [asdict(i) for i in store.instances.values()],
                "versions": [asdict(v) for v in store.versions],
            }
        raise GatewayError(f"unimplemented read command {command}")  # unreachable via whitelist
