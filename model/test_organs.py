#!/usr/bin/env python3
"""ADNL 器官抽象层验收 (纯标准库, 无权重/无网络)。

覆盖: Provenance 强制校验、OrganManifest 校验与往返、
AvailabilityStatus 诚实标记、CapabilityLedger append 落盘 jsonl
与分账过滤、Organ 基类 status/health 诚实默认。
运行: model/.venv/bin/python test_organs.py
"""
import json
import os
import shutil
import sys
import tempfile

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)
from organs import (  # noqa: E402
    AvailabilityStatus,
    CapabilityEntry,
    CapabilityLedger,
    Organ,
    OrganManifest,
    Provenance,
)

TMP = tempfile.mkdtemp(prefix="adnl_organs_test_")


def expect_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{label} should raise ValueError")


def test_provenance():
    p = Provenance(source="openai/whisper-tiny", license="MIT",
                   origin="imported")
    assert p.to_dict() == {"source": "openai/whisper-tiny", "license": "MIT",
                           "origin": "imported"}
    assert Provenance.from_dict(p.to_dict()) == p
    for origin in ("imported", "native", "external"):
        assert Provenance("s", "MIT", origin).origin == origin
    # 强制字段: 缺 source/license/origin 或非法 origin 一律拒绝
    expect_value_error(lambda: Provenance("", "MIT", "imported"), "empty source")
    expect_value_error(lambda: Provenance("s", "", "imported"), "empty license")
    expect_value_error(lambda: Provenance("s", "MIT", ""), "empty origin")
    expect_value_error(lambda: Provenance("s", "MIT", "stolen"), "bad origin")
    expect_value_error(lambda: Provenance(None, "MIT", "imported"), "None source")
    expect_value_error(lambda: Provenance.from_dict({"source": "s"}),
                       "incomplete dict")
    print("PASS provenance: source/license/origin 强制校验, imported/native/external")


def test_manifest_and_availability():
    # 可用性枚举恰为四值, 诚实标记
    assert [s.value for s in AvailabilityStatus] == [
        "available", "experimental", "unavailable", "external_only"]
    assert AvailabilityStatus.AVAILABLE.usable_locally
    assert AvailabilityStatus.EXPERIMENTAL.usable_locally
    assert not AvailabilityStatus.UNAVAILABLE.usable_locally
    assert not AvailabilityStatus.EXTERNAL_ONLY.usable_locally

    m = OrganManifest(
        organ_id="asr-whisper-tiny", kind="asr", name="Whisper tiny ASR",
        version="0.1.0",
        provenance=Provenance("openai/whisper-tiny", "MIT", "imported"))
    # 默认 unavailable: 未证明可用前不宣称可用
    assert m.availability is AvailabilityStatus.UNAVAILABLE
    assert OrganManifest.from_dict(m.to_dict()) == m
    assert m.to_dict()["availability"] == "unavailable"

    # dict provenance / 字符串 availability 可往返 (登记文件口径)
    m2 = OrganManifest.from_dict({
        "organ_id": "video-gen", "kind": "video_generation",
        "name": "文生视频 (预留)", "version": "0.0.0",
        "provenance": {"source": "undecided", "license": "undecided",
                       "origin": "external"},
        "availability": "external_only"})
    assert m2.availability is AvailabilityStatus.EXTERNAL_ONLY

    expect_value_error(
        lambda: OrganManifest("", "asr", "n", "1",
                              Provenance("s", "MIT", "imported")),
        "empty organ_id")
    expect_value_error(
        lambda: OrganManifest("Bad ID!", "asr", "n", "1",
                              Provenance("s", "MIT", "imported")),
        "non-slug organ_id")
    expect_value_error(
        lambda: OrganManifest("ok-id", "asr", "n", "",
                              Provenance("s", "MIT", "imported")),
        "empty version")
    expect_value_error(
        lambda: OrganManifest("ok-id", "asr", "n", "1", None),
        "missing provenance")
    expect_value_error(
        lambda: OrganManifest("ok-id", "asr", "n", "1",
                              Provenance("s", "MIT", "imported"),
                              availability="ready"),
        "bad availability")
    print("PASS manifest: 身份卡校验/往返, 默认 unavailable, 四值诚实标记")


def test_capability_ledger():
    path = os.path.join(TMP, "ledger", "capabilities.jsonl")
    ledger = CapabilityLedger(path)
    assert ledger.entries() == [] and len(ledger) == 0

    r1 = ledger.append(capability="中文语音识别", origin="base",
                       evidence="Whisper tiny 预训练 (上游模型卡)",
                       organ_id="asr-whisper-tiny")
    r2 = ledger.append(entry=CapabilityEntry(
        capability="识别结果写入分层记忆", origin="adnl_increment",
        evidence="model/memory.py 接线测试", organ_id="asr-whisper-tiny"))
    r3 = ledger.append(capability="云端文生视频", origin="external",
                       evidence="外部服务, 本地未实现")
    assert r1["recorded_at"] and r2["origin"] == "adnl_increment"

    # 落盘 jsonl: 三行, 逐行可解析, 重开账本读回一致 (append-only)
    lines = open(path, encoding="utf-8").read().strip().splitlines()
    assert len(lines) == 3 and all(json.loads(l) for l in lines)
    reopened = CapabilityLedger(path)
    assert [e["capability"] for e in reopened.entries()] == [
        "中文语音识别", "识别结果写入分层记忆", "云端文生视频"]
    # 分账过滤: 基座/增量/外部分开, 不混账
    assert [e["capability"] for e in reopened.entries(origin="base")] == [
        "中文语音识别"]
    assert len(reopened.entries(organ_id="asr-whisper-tiny")) == 2
    assert len(reopened) == 3

    # 无 evidence / 非法 origin 不许记账 (无证据不宣称能力)
    expect_value_error(
        lambda: ledger.append(capability="x", origin="base", evidence=""),
        "empty evidence")
    expect_value_error(
        lambda: ledger.append(capability="x", origin="developed",
                              evidence="y"),
        "bad capability origin")
    expect_value_error(lambda: ledger.entries(origin="developed"),
                       "bad filter origin")
    assert len(ledger) == 3  # 拒绝的条目未落盘
    print("PASS ledger: append jsonl 落盘/重开一致/base·adnl_increment·external 分账")


def test_organ_base():
    manifest = OrganManifest(
        organ_id="tts-piper", kind="tts", name="Piper TTS (预留)",
        version="0.0.0",
        provenance={"source": "rhasspy/piper", "license": "MIT",
                    "origin": "imported"})
    organ = Organ(manifest)
    assert organ.organ_id == "tts-piper" and organ.kind == "tts"
    assert organ.status() is AvailabilityStatus.UNAVAILABLE
    health = organ.health()
    assert health["healthy"] is False and health["status"] == "unavailable"
    described = organ.describe()
    assert described["provenance"]["license"] == "MIT"
    assert described["status"] == "unavailable"

    # experimental/available 基类未探活: healthy=None (未知), 不假装健康
    for availability in ("experimental", "available"):
        o = Organ(OrganManifest(
            organ_id="img-sd15", kind="image_generation", name="SD1.5",
            version="0.1.0",
            provenance=Provenance("runwayml/stable-diffusion-v1-5",
                                  "CreativeML-OpenRAIL-M", "imported"),
            availability=availability))
        assert o.health()["healthy"] is None, availability
        assert o.status().usable_locally

    external = Organ(OrganManifest(
        organ_id="video-ext", kind="video_generation", name="外部视频",
        version="0.0.0",
        provenance=Provenance("external-service", "proprietary", "external"),
        availability="external_only"))
    assert external.health()["healthy"] is False
    expect_value_error(lambda: Organ(None), "missing manifest")
    print("PASS organ: status/health 诚实默认 (unavailable/external=False, 未探活=None)")


if __name__ == "__main__":
    try:
        test_provenance()
        test_manifest_and_availability()
        test_capability_ledger()
        test_organ_base()
        print("ALL PASS: ADNL 器官抽象层验收 (纯标准库)")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
