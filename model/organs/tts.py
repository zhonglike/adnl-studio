"""TTS 器官: piper-tts 中文语音合成 (默认声音 zh_CN-chaowen-medium)。

器官非大脑 (docs/11 §15): 合成能力来自 Piper 预训练声音基座,
capability_origin=pretrained_external; 合成语音须标注合成来源,
不宣称是个体天生的嗓音 (§15 第 8 条)。

许可证: 此前器官第一期记录为 Piper 程序 MIT / chaowen 数据集 CC0
(STATUS.md), 但声音许可证须逐个核 —— 正式分发/商用前必须复核
piper-tts 与 zh_CN-chaowen-medium 声音模型的当期许可证文本,
本代码不构成许可证核实结论。

懒加载: 导入本模块不 import piper、不下载声音模型。
缺库/缺声音/空文本时返回结构化失败 dict (ok=False), 不抛异常崩主流程。
声音模型 (.onnx + .onnx.json) 须预置: 传 voice_path, 或设环境变量
ADNL_TTS_VOICE_PATH, 或放到 model/organs/voices/ / model/voices/ 下。
预置方式示例: python -m piper.download_voices zh_CN-chaowen-medium
(由部署方执行, 本代码不自动下载)。
"""
import importlib.util
import os
import wave

from . import OrganManifest, Provenance, structured_error

ORGAN_ID = "tts-piper"
DEFAULT_VOICE = "zh_CN-chaowen-medium"
# 需核: 程序 MIT / 数据集 CC0 为此前记录, 分发前复核当期文本 (见模块 docstring)
LICENSE = "MIT (piper) / CC0 (chaowen dataset, 需核)"

_MODEL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SEARCH_DIRS = (
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices"),
    os.path.join(_MODEL_DIR, "voices"),
    os.getcwd(),
)


def _library_present():
    try:
        return importlib.util.find_spec("piper") is not None
    except (ImportError, ValueError):
        return False


def find_voice_model(voice=DEFAULT_VOICE, voice_path=None):
    """定位声音 .onnx: 显式路径 > 环境变量 > 搜索目录。找不到返回 None。"""
    candidates = []
    if voice_path:
        candidates.append(voice_path)
    env_path = os.environ.get("ADNL_TTS_VOICE_PATH")
    if env_path:
        candidates.append(env_path)
    for directory in _SEARCH_DIRS:
        candidates.append(os.path.join(directory, f"{voice}.onnx"))
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def manifest_dict(voice=DEFAULT_VOICE, voice_path=None):
    """OrganManifest 字典。availability 诚实标注: 库或声音缺一 ->
    unavailable; 齐备但本进程未真合成实测 -> experimental。"""
    ready = _library_present() and find_voice_model(voice, voice_path)
    manifest = OrganManifest(
        organ_id=ORGAN_ID, kind="tts",
        name=f"Piper TTS ({voice})", version="0.1.0",
        provenance=Provenance(
            source=f"piper-tts voice {voice}",
            license=LICENSE, origin="imported"),
        availability="experimental" if ready else "unavailable",
    )
    return manifest.to_dict()


class PiperTTS:
    """piper-tts 合成器官。synthesize() 永远返回 dict, 不抛异常。"""

    def __init__(self, voice=DEFAULT_VOICE, voice_path=None,
                 config_path=None):
        self.voice = voice or DEFAULT_VOICE
        self.voice_path = voice_path
        self.config_path = config_path  # 默认 <voice>.onnx.json 同目录
        self._piper_voice = None  # 懒加载缓存

    @property
    def manifest(self):
        return manifest_dict(self.voice, self.voice_path)

    def _load(self):
        if self._piper_voice is not None:
            return self._piper_voice
        model_path = find_voice_model(self.voice, self.voice_path)
        if model_path is None:
            raise _LoadFailed(
                "voice_model_not_found",
                f"Piper 声音模型未预置: {self.voice}.onnx",
                hint="部署方预置声音模型后传 --tts-voice-path / "
                     "设 ADNL_TTS_VOICE_PATH / 放 model/voices/; "
                     f"下载示例: python -m piper.download_voices {self.voice}")
        try:
            from piper import PiperVoice
        except ImportError as e:
            raise _LoadFailed(
                "dependency_missing",
                f"piper-tts 未安装 ({e.name or e})",
                hint="pip install piper-tts; 声音模型另行预置, "
                     "本代码不自动装包/下载") from e
        config_path = self.config_path or (model_path + ".json")
        try:
            if os.path.isfile(config_path):
                self._piper_voice = PiperVoice.load(
                    model_path, config_path=config_path)
            else:
                self._piper_voice = PiperVoice.load(model_path)
        except Exception as e:  # noqa: BLE001 - 结构化上报
            raise _LoadFailed(
                "voice_load_failed", f"Piper 声音加载失败: {e}",
                hint="检查 .onnx 与 .onnx.json 是否配对完整") from e
        return self._piper_voice

    def synthesize(self, text, out_path):
        """合成 text -> out_path wav。

        成功: {ok, wav_path(绝对路径), duration_seconds, sample_rate,
               text, synthetic: True, manifest}
        失败: {ok: False, error: {error_type, message, organ_id, hint},
               manifest}
        """
        manifest = self.manifest
        if not text or not str(text).strip():
            return structured_error(
                "empty_text", "TTS 输入文本为空", organ_id=ORGAN_ID,
                manifest=manifest)
        if not out_path:
            return structured_error(
                "bad_output_path", "TTS 输出路径为空", organ_id=ORGAN_ID,
                manifest=manifest)
        try:
            piper_voice = self._load()
        except _LoadFailed as e:
            return structured_error(e.error_type, e.message,
                                    organ_id=ORGAN_ID, hint=e.hint,
                                    manifest=manifest)
        out_path = os.path.abspath(out_path)
        try:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with wave.open(out_path, "wb") as wav_file:
                # piper-tts 新版 synthesize_wav(text, wav_file);
                # 旧版 synthesize(text, wav_file)。两者都写 wav 头。
                synthesize_wav = getattr(piper_voice, "synthesize_wav", None)
                if callable(synthesize_wav):
                    synthesize_wav(str(text).strip(), wav_file)
                else:
                    piper_voice.synthesize(str(text).strip(), wav_file)
        except Exception as e:  # noqa: BLE001 - 结构化上报
            return structured_error(
                "synthesize_failed", f"TTS 合成失败: {e}",
                organ_id=ORGAN_ID, hint="检查文本长度与输出目录可写性",
                manifest=manifest)
        duration, sample_rate = _wav_duration(out_path)
        return {
            "ok": True,
            "wav_path": out_path,
            "duration_seconds": duration,
            "sample_rate": sample_rate,
            "text": str(text).strip(),
            "synthetic": True,  # 合成语音标注 (§15 第 8 条)
            "manifest": manifest,
        }


def _wav_duration(path):
    """读 wav 头算时长; 读不出返回 (None, None), 不编造。"""
    try:
        with wave.open(path, "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
        if rate:
            return round(frames / rate, 3), rate
    except (wave.Error, EOFError, OSError):
        pass
    return None, None


class _LoadFailed(Exception):
    def __init__(self, error_type, message, hint=None):
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.hint = hint


def synthesize(text, out_path, voice=DEFAULT_VOICE, voice_path=None):
    """便捷函数: 一次性合成 (长驻进程请用 PiperTTS 类复用声音)。"""
    return PiperTTS(voice=voice, voice_path=voice_path).synthesize(
        text, out_path)
