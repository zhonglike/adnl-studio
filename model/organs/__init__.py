"""ADNL 多模态器官抽象层 (纯标准库, 懒加载具体器官)。

原则见 docs/11 §15「多模态器官与能力来源原则」(GPT 裁决 2026-12-18):
器官非大脑 / 基座不冒充发育 / 经内部表征 / 产物来源账本 /
器官可替换身份连续 / 能力状态诚实 / 资源约束 / 声音形象伦理 /
记忆筛选 / 发育证据可迁移。

具体器官在子模块: organs.asr (faster-whisper), organs.tts (piper-tts)。
本模块只放抽象: AvailabilityStatus / Provenance / OrganManifest /
CapabilityEntry / CapabilityLedger / Organ / OrganError。
导入本模块不加载任何模型权重、不要求第三方库。
"""
import json
import os
import re
import time
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "AvailabilityStatus", "Provenance", "OrganManifest",
    "CapabilityEntry", "CapabilityLedger", "Organ", "OrganError",
    "structured_error",
]

# provenance.origin: 器官/模型工件的来源类别
PROVENANCE_ORIGINS = ("imported", "native", "external")
# 能力账本 origin: 基座能力 / ADNL 增量 / 外部服务, 分开记账不混账
CAPABILITY_ORIGINS = ("base", "adnl_increment", "external")

# provenance.origin -> 对外能力来源口径 (docs/11 §15 第 2 条)。
# 导入的预训练器官能力一律 pretrained_external, 不冒充个体发育。
_CAPABILITY_ORIGIN_BY_PROVENANCE = {
    "imported": "pretrained_external",
    "native": "native",
    "external": "external",
}

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class AvailabilityStatus(Enum):
    """能力状态诚实标记 (docs/11 §15 第 6 条), 恰四值。"""

    AVAILABLE = "available"
    EXPERIMENTAL = "experimental"
    UNAVAILABLE = "unavailable"
    EXTERNAL_ONLY = "external_only"

    @property
    def usable_locally(self):
        return self in (AvailabilityStatus.AVAILABLE,
                        AvailabilityStatus.EXPERIMENTAL)

    @classmethod
    def coerce(cls, value):
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value))
        except ValueError:
            raise ValueError(
                f"非法 availability {value!r}, 须为 "
                f"{[s.value for s in cls]} 之一") from None


def _require_nonempty(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空字符串, 收到 {value!r}")
    return value


@dataclass(frozen=True)
class Provenance:
    """来源强制记账: 无 source/license/origin 不许登记 (防冒充原生)。"""

    source: str
    license: str
    origin: str  # imported | native | external

    def __post_init__(self):
        _require_nonempty(self.source, "provenance.source")
        _require_nonempty(self.license, "provenance.license")
        if self.origin not in PROVENANCE_ORIGINS:
            raise ValueError(
                f"provenance.origin 须为 {PROVENANCE_ORIGINS} 之一, "
                f"收到 {self.origin!r}")

    def to_dict(self):
        return {"source": self.source, "license": self.license,
                "origin": self.origin}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError(f"provenance 须为 dict, 收到 {type(data).__name__}")
        missing = [k for k in ("source", "license", "origin") if k not in data]
        if missing:
            raise ValueError(f"provenance 缺字段 {missing}")
        return cls(source=data["source"], license=data["license"],
                   origin=data["origin"])


@dataclass
class OrganManifest:
    """器官身份卡。默认 unavailable: 未证明可用前不宣称可用。

    to_dict 同时给出登记口径 (kind/provenance) 与对外口径
    (type/base_model/license/capability_origin), 两者同源不矛盾。
    """

    organ_id: str
    kind: str
    name: str
    version: str
    provenance: object  # Provenance 或等价 dict
    availability: object = AvailabilityStatus.UNAVAILABLE

    def __post_init__(self):
        _require_nonempty(self.organ_id, "organ_id")
        if not _SLUG_RE.match(self.organ_id):
            raise ValueError(
                f"organ_id 须为小写 slug ([a-z0-9_-]), 收到 {self.organ_id!r}")
        _require_nonempty(self.kind, "kind")
        _require_nonempty(self.name, "name")
        _require_nonempty(self.version, "version")
        if self.provenance is None:
            raise ValueError("provenance 必填: 器官必须记来源/许可证, 不许无账接入")
        if isinstance(self.provenance, dict):
            self.provenance = Provenance.from_dict(self.provenance)
        elif not isinstance(self.provenance, Provenance):
            raise ValueError("provenance 须为 Provenance 或 dict")
        self.availability = AvailabilityStatus.coerce(self.availability)

    @property
    def capability_origin(self):
        return _CAPABILITY_ORIGIN_BY_PROVENANCE[self.provenance.origin]

    def to_dict(self):
        return {
            "organ_id": self.organ_id,
            "kind": self.kind,
            "type": self.kind,
            "name": self.name,
            "version": self.version,
            "provenance": self.provenance.to_dict(),
            "base_model": self.provenance.source,
            "license": self.provenance.license,
            "capability_origin": self.capability_origin,
            "availability": self.availability.value,
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError(f"OrganManifest 须为 dict, 收到 {type(data).__name__}")
        return cls(
            organ_id=data.get("organ_id"),
            kind=data.get("kind") or data.get("type"),
            name=data.get("name"),
            version=data.get("version"),
            provenance=data.get("provenance"),
            availability=data.get("availability",
                                  AvailabilityStatus.UNAVAILABLE),
        )


@dataclass
class CapabilityEntry:
    """一条能力账: 能力 + 来源类别 + 证据。无证据不许记账。"""

    capability: str
    origin: str  # base | adnl_increment | external
    evidence: str
    organ_id: str = None
    recorded_at: str = None

    def __post_init__(self):
        _require_nonempty(self.capability, "capability")
        _require_nonempty(self.evidence, "evidence")
        if self.origin not in CAPABILITY_ORIGINS:
            raise ValueError(
                f"capability origin 须为 {CAPABILITY_ORIGINS} 之一, "
                f"收到 {self.origin!r}")
        if self.organ_id is not None:
            _require_nonempty(self.organ_id, "organ_id")

    def to_dict(self):
        return {
            "capability": self.capability,
            "origin": self.origin,
            "evidence": self.evidence,
            "organ_id": self.organ_id,
            "recorded_at": self.recorded_at,
        }


class CapabilityLedger:
    """append-only jsonl 能力账本 (docs/11 §15 第 4 条产物/能力来源账本)。"""

    def __init__(self, path):
        self.path = os.fspath(path)

    def append(self, entry=None, **kwargs):
        """append(entry=CapabilityEntry(...)) 或 append(capability=..., ...)。
        返回落盘的 dict (含 recorded_at)。校验失败抛 ValueError 且不落盘。"""
        if entry is None:
            entry = CapabilityEntry(**kwargs)
        elif kwargs:
            raise ValueError("append: entry 与关键字参数只能给一种")
        if not isinstance(entry, CapabilityEntry):
            raise ValueError("append: entry 须为 CapabilityEntry")
        if not entry.recorded_at:
            entry.recorded_at = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record = entry.to_dict()
        parent = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(parent, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def entries(self, origin=None, organ_id=None):
        if origin is not None and origin not in CAPABILITY_ORIGINS:
            raise ValueError(
                f"origin 过滤须为 {CAPABILITY_ORIGINS} 之一, 收到 {origin!r}")
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if origin is not None and record.get("origin") != origin:
                    continue
                if organ_id is not None and record.get("organ_id") != organ_id:
                    continue
                out.append(record)
        return out

    def __len__(self):
        return len(self.entries())


class Organ:
    """器官基类: 只提供身份/状态/健康诚实默认, 具体能力在子类。

    health 诚实默认: unavailable/external_only -> healthy=False;
    experimental/available 但基类未探活 -> healthy=None (未知),
    不假装健康。子类真探活后可覆盖。
    """

    def __init__(self, manifest):
        if manifest is None:
            raise ValueError("Organ 必须带 OrganManifest (无账器官不许接入)")
        if isinstance(manifest, dict):
            manifest = OrganManifest.from_dict(manifest)
        if not isinstance(manifest, OrganManifest):
            raise ValueError("manifest 须为 OrganManifest 或 dict")
        self.manifest = manifest

    @property
    def organ_id(self):
        return self.manifest.organ_id

    @property
    def kind(self):
        return self.manifest.kind

    def status(self):
        return self.manifest.availability

    def health(self):
        status = self.status()
        if status in (AvailabilityStatus.UNAVAILABLE,
                      AvailabilityStatus.EXTERNAL_ONLY):
            healthy = False
        else:
            healthy = None  # 未探活, 未知
        return {"organ_id": self.organ_id, "status": status.value,
                "healthy": healthy}

    def describe(self):
        described = self.manifest.to_dict()
        described["status"] = self.status().value
        return described


class OrganError(Exception):
    """结构化器官错误: 缺库/缺权重/输入问题时抛出或转 dict, 不崩主流程。"""

    def __init__(self, error_type, message, organ_id=None, hint=None):
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.organ_id = organ_id
        self.hint = hint

    def to_dict(self):
        return {"error_type": self.error_type, "message": self.message,
                "organ_id": self.organ_id, "hint": self.hint}


def structured_error(error_type, message, organ_id=None, hint=None,
                     manifest=None):
    """统一失败结果 dict: {ok: False, error: {...}, manifest: ...}。"""
    result = {"ok": False,
              "error": OrganError(error_type, message, organ_id, hint).to_dict()}
    if manifest is not None:
        result["manifest"] = manifest
    return result
