"""ASR 器官: faster-whisper (MIT) 本地语音转写。

器官非大脑 (docs/11 §15): 转写能力来自 Whisper 预训练基座,
capability_origin=pretrained_external, 不算个体学习/发育。
转写文本是内部表征, 由调用方决定是否进记忆; 低置信 (<0.5)
标记 memory_candidate=False (记忆筛选, §15 第 9 条)。

懒加载: 导入本模块不 import faster_whisper、不下载权重。
缺库/缺模型/输入不存在时返回结构化失败 dict (ok=False), 不抛异常崩主流程。

模型名可配 (默认 base): 传本地目录路径则用本地权重; 传名字
(tiny/base/small/...) 时 faster-whisper 首次加载可能联网下载权重,
离线环境请预置权重并传路径, 或 local_files_only=True。
"""
import importlib.util
import math
import os

from . import OrganManifest, Provenance, structured_error

ORGAN_ID = "asr-faster-whisper"
DEFAULT_MODEL = "base"
LOW_CONFIDENCE_THRESHOLD = 0.5
# faster-whisper 与 Whisper 权重均为 MIT (此前器官第一期已核, STATUS.md)
LICENSE = "MIT"


def _library_present():
    try:
        return importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ValueError):
        return False


def manifest_dict(model_name=DEFAULT_MODEL):
    """OrganManifest 字典 (对外口径字段齐全)。

    availability 诚实标注: 库不在 -> unavailable; 库在但本进程
    未真加载权重实测 -> experimental (不宣称 available)。
    """
    manifest = OrganManifest(
        organ_id=ORGAN_ID, kind="asr",
        name=f"faster-whisper ASR ({model_name})", version="0.1.0",
        provenance=Provenance(
            source=f"openai/whisper-{model_name} via faster-whisper",
            license=LICENSE, origin="imported"),
        availability="experimental" if _library_present() else "unavailable",
    )
    return manifest.to_dict()


class FasterWhisperASR:
    """faster-whisper 转写器官。transcribe() 永远返回 dict, 不抛异常。"""

    def __init__(self, model_name=DEFAULT_MODEL, device="cpu",
                 compute_type="int8", language="zh",
                 local_files_only=False):
        # model_name: 名字 (tiny/base/...) 或本地权重目录路径;
        # 环境变量 ADNL_ASR_MODEL 可覆盖默认值 (本地路径优先场景)
        self.model_name = model_name or os.environ.get(
            "ADNL_ASR_MODEL", DEFAULT_MODEL)
        self.device = device
        self.compute_type = compute_type
        self.language = language  # None = 自动检测
        self.local_files_only = local_files_only
        self._model = None  # 懒加载缓存

    @property
    def manifest(self):
        return manifest_dict(self.model_name)

    def _load(self):
        """懒加载模型; 失败抛 OrganError 风格的结构化信息 (由调用方转 dict)。"""
        if self._model is not None:
            return self._model
        # 传的是路径但不存在: 直接报错, 不让库去猜/下载
        if os.sep in str(self.model_name) and not os.path.exists(self.model_name):
            raise _LoadFailed(
                "model_not_found",
                f"ASR 模型路径不存在: {self.model_name}",
                hint="预置 faster-whisper 权重目录后传路径, "
                     "或传模型名 (tiny/base) 并允许首次下载")
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise _LoadFailed(
                "dependency_missing",
                f"faster-whisper 未安装 ({e.name or e})",
                hint="pip install faster-whisper (MIT); "
                     "权重另行预置, 本代码不自动装包") from e
        kwargs = {"device": self.device, "compute_type": self.compute_type}
        if self.local_files_only:
            kwargs["local_files_only"] = True
        try:
            self._model = WhisperModel(self.model_name, **kwargs)
        except TypeError:
            # 旧版 faster-whisper 不支持 local_files_only 参数
            if not self.local_files_only:
                raise
            kwargs.pop("local_files_only", None)
            try:
                self._model = WhisperModel(self.model_name, **kwargs)
            except Exception as e:  # noqa: BLE001 - 结构化上报
                raise _LoadFailed("model_load_failed",
                                  f"ASR 模型加载失败: {e}",
                                  hint="检查权重完整性/磁盘/网络") from e
        except Exception as e:  # noqa: BLE001 - 缺模型/下载失败等统一结构化
            raise _LoadFailed(
                "model_load_failed", f"ASR 模型加载失败: {e}",
                hint="检查权重是否已预置 (离线时传本地路径), "
                     "或允许首次联网下载") from e
        return self._model

    def transcribe(self, wav_path, source="real"):
        """转写 wav -> dict。

        成功: {ok, text, segments:[{start,end,text,confidence}],
               confidence, memory_candidate, source, language,
               duration_seconds, manifest}
        confidence 由各段 avg_logprob 换算 (exp, 钳制 0..1) 按时长加权;
        无段/空文本时 confidence=0。memory_candidate 仅当
        confidence>=0.5 且文本非空 (低置信不进记忆)。
        source: "real" 真实语音 | "synthetic" 合成语音 (来源记账)。
        失败: {ok: False, error: {error_type, message, organ_id, hint},
               manifest}
        """
        manifest = self.manifest
        if source not in ("real", "synthetic"):
            return structured_error(
                "bad_source", f"source 须为 real|synthetic, 收到 {source!r}",
                organ_id=ORGAN_ID, manifest=manifest)
        if not wav_path or not os.path.isfile(wav_path):
            return structured_error(
                "input_not_found", f"输入音频不存在: {wav_path}",
                organ_id=ORGAN_ID, hint="传存在的 wav 路径",
                manifest=manifest)
        try:
            model = self._load()
        except _LoadFailed as e:
            return structured_error(e.error_type, e.message,
                                    organ_id=ORGAN_ID, hint=e.hint,
                                    manifest=manifest)
        try:
            segments_iter, info = model.transcribe(
                wav_path, language=self.language, vad_filter=False)
            segments = []
            weighted, total_dur = 0.0, 0.0
            for seg in segments_iter:
                text = (seg.text or "").strip()
                conf = _segment_confidence(seg)
                dur = max(0.0, float(seg.end) - float(seg.start))
                segments.append({"start": round(float(seg.start), 3),
                                 "end": round(float(seg.end), 3),
                                 "text": text,
                                 "confidence": round(conf, 4)})
                weighted += conf * dur
                total_dur += dur
        except Exception as e:  # noqa: BLE001 - 转写失败结构化上报
            return structured_error(
                "transcribe_failed", f"ASR 转写失败: {e}",
                organ_id=ORGAN_ID, hint="检查 wav 格式 (建议 16kHz 单声道)",
                manifest=manifest)
        text = "".join(s["text"] for s in segments).strip()
        confidence = (weighted / total_dur) if total_dur > 0 else 0.0
        if not text:
            confidence = 0.0
        return {
            "ok": True,
            "text": text,
            "segments": segments,
            "confidence": round(confidence, 4),
            "memory_candidate": bool(
                text and confidence >= LOW_CONFIDENCE_THRESHOLD),
            "source": source,
            "language": getattr(info, "language", self.language),
            "duration_seconds": getattr(info, "duration", None),
            "manifest": manifest,
        }


def _segment_confidence(seg):
    """avg_logprob -> 0..1 置信度; 缺字段时退化为 0 (诚实, 不编造)。"""
    avg_logprob = getattr(seg, "avg_logprob", None)
    if avg_logprob is None:
        return 0.0
    try:
        return min(1.0, max(0.0, math.exp(float(avg_logprob))))
    except (OverflowError, ValueError):
        return 0.0


class _LoadFailed(Exception):
    def __init__(self, error_type, message, hint=None):
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.hint = hint


def transcribe(wav_path, model_name=DEFAULT_MODEL, source="real", **kwargs):
    """便捷函数: 一次性转写 (每次新建器官; 长驻进程请用类复用模型)。"""
    return FasterWhisperASR(model_name=model_name, **kwargs).transcribe(
        wav_path, source=source)
