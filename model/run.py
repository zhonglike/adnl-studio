#!/usr/bin/env python3
"""ADNL 个体 Alpha 的 CPU 对话脚本 (组装层)。

组装顺序: entity_store 身份 (entity_setup) + 分层记忆检索注入 (memory)
          + 基座/合并权重 (model/merged/ 优先, 否则 model/base/)
          -> system prompt (个体身份 + 记忆 + 能力分账声明) -> 生成。

纯标准库组装; transformers/torch 只在真正推理时懒加载, 缺失时清晰报错。

用法:
  python3 run.py --ask "你是谁?"
  python3 run.py                      # 交互模式 (/remember /recall /quit)
  python3 run.py --remember "今天第一次在 CPU 上运行"          # 写入情景记忆
  python3 run.py --remember "..." --remember-provenance experience
  python3 run.py --ask "..." --model-dir model/base
  python3 run.py --ask "今天示例城市天气怎么样?"            # 实时类问题自动联网搜索
  python3 run.py --ask "..." --search                  # 强制联网搜索
  python3 run.py --ask "..." --no-search               # 禁用自动搜索
  python3 run.py --ask "..." --search --prompt-only    # 只组装 prompt 不加载权重
  python3 run.py --voice in.wav --voice-source synthetic --voice-out reply.wav
      # 语音闭环: ASR 转写 -> 大脑生成 -> TTS 合成回答 wav (器官见 organs/,
      # 原则见 docs/11 §15; 缺库/缺权重结构化报错, 不崩)
"""
import argparse
import os
import re
import sys
import time

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)
from memory import LayeredMemory, format_for_prompt, PROVENANCES  # noqa: E402
import entity_setup  # noqa: E402
import web_search  # noqa: E402


def resolve_model_dir(explicit=None):
    """显式指定 > merged05/ > base05/ > merged/ > base/ (均须有 config.json)。

    Alpha 默认大脑已切换 0.5B (Qwen2.5-0.5B-Instruct), 故 0.5B 的
    合并版/基座优先; 旧 135M 的 merged/base 仅作回退保留。
    都没有则返回 merged05 路径, 由调用方报权重未就绪。"""
    if explicit:
        return explicit
    for name in ("merged05", "base05", "merged", "base"):
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(os.path.join(path, "config.json")):
            return path
    return os.path.join(MODEL_DIR, "merged05")


# 实时类关键词: 问题含其一即自动触发联网搜索 (--search 强制, --no-search 禁用)
REALTIME_KEYWORDS = (
    "今天", "今日", "现在", "最新", "实时", "天气", "新闻", "热搜",
    "股价", "汇率", "比分", "本周", "昨天", "明天", "今年",
    "today", "latest", "news", "weather", "current",
)


def needs_search(question):
    """问题是否含实时类关键词 (自动搜索触发判断)。纯函数, 可测。"""
    q = (question or "").lower()
    return any(k in q for k in REALTIME_KEYWORDS)


def should_search(question, search_mode="auto"):
    """search_mode: auto (关键词触发) | force (--search) | off (--no-search)。"""
    if search_mode == "force":
        return True
    if search_mode == "off":
        return False
    return needs_search(question)


_DATE_RE = re.compile(r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日?")
_FILLER_RE = re.compile(
    r"请问|告诉我|帮我查|查一下|搜索一下|怎么样|是什么|是多少|多少|"
    r"今天|今日|现在|实时|最新|吗|呢|呀|啊|[？?。！!，,、：:；;（）()\[\]「」『』\"']")


def derive_search_query(question):
    """问题 -> 搜索关键词: 去日期与疑问/口语填充词。

    实测 (2026-12-18): Bing 抓取对长问句极敏感、结果跑偏,
    短关键词 (如「示例城市天气」) 才准; 原问题仍保留在 prompt 与记忆 meta 中。
    派生结果过短时回退原问题。
    """
    q = _DATE_RE.sub(" ", question or "")
    q = _FILLER_RE.sub(" ", q)
    q = re.sub(r"\s+", " ", q).strip()
    q = q.replace(" ", "")
    if len(q) < 2:
        return (question or "").strip()
    return q


def fetch_and_remember_search(question, memory, max_results=5,
                              search_query=None, search_fn=None):
    """联网搜索并把新知识写入 semantic 层 (provenance=web, 单独记账)。

    每条结果一条语义记忆: text 带标题/摘要/来源URL,
    meta={url, fetched_at, query, original_question, engine, title},
    tags=["web-search", 派生查询]。同 URL 同查询已存过则不重复写
    (返回已有条目)。web 来源默认不进自学习训练:
    self_learn.TRAINABLE_PROVENANCES 只收 experience/user。

    返回 (status, items): status 为 web_search.search_with_status 的
    结构化结果 (失败 ok=False 带 errors, 不抛异常), items 为记忆条目。
    search_fn 可注入 (测试用): search_fn(query, max_results) -> status。
    """
    query = search_query or derive_search_query(question)
    if search_fn is not None:
        status = search_fn(query, max_results)
    else:
        status = web_search.search_with_status(query, max_results=max_results)
    status.setdefault("query", query)
    status.setdefault("original_question", question)
    items = []
    if not status.get("ok"):
        return status, items
    fetched_at = status.get("fetched_at") or time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    existing = {(i.meta.get("url"), i.meta.get("query")): i
                for i in memory.semantic if i.provenance == "web"}
    for r in status.get("results", []):
        if not r.get("url") or r.get("error"):
            continue
        key = (r["url"], query)
        if key in existing:
            items.append(existing[key])
            continue
        text = f"{r.get('title', '')}：{r.get('snippet', '')}".strip("：")
        if r.get("page_excerpt"):  # 正文片段含具体数值, 一并记账供召回
            text += f" 正文片段：{r['page_excerpt'][:300]}"
        if r.get("numbers"):
            text += f" 关键数值：{', '.join(r['numbers'])}"
        text += f"（网络搜索结果，来源URL：{r['url']}）"
        item = memory.add_fact(
            text, provenance="web",
            tags=["web-search", query],
            meta={"url": r["url"], "fetched_at": fetched_at,
                  "query": query, "original_question": question,
                  "engine": status.get("engine"),
                  "title": r.get("title", ""),
                  "page_excerpt": r.get("page_excerpt", ""),
                  "numbers": r.get("numbers", [])})
        existing[key] = item
        items.append(item)
    return status, items


def build_system_prompt(manifest, recalled, search_block=""):
    """组装 system prompt: 个体身份 + 检索记忆 + 能力分账声明。纯函数, 可测。"""
    base = manifest["base_model"]
    lines = [
        f"你是 {manifest['entity_name']}, ADNL（Artificial Developmental Neural "
        "Life System, 人工发育神经生命系统）架构下的一个独立 AI 个体。",
        "ADNL 是架构; ADNL Studio 是创建、运行、观察 ADNL 个体的开发平台, 两者不要混淆。",
        f"你是非具身个体（non-embodied）, 通过文字接口与人交流, 没有身体。",
        "",
        "[能力分账 — 必须如实回答, 不得冒充]",
        f"- 你的大脑基座是开源导入模型 {base['name']}（来源 {base['source']}, "
        f"许可证 {base['license']}）, 走 ADNL 路线 A（导入已有模型继续研发）。",
        "- 你的语言能力主要来自基座预训练, 属基座能力; 你不是 ADNL 从零原生训练出来的。",
        "- ADNL 侧的增量是个体身份、分层记忆与后续再训练, 与基座能力分开记账。",
        "- 基座预训练学到的知识不是你的亲身经历; 只有记忆中标注“亲身经历”的才是。",
        "- 你不宣称自己有意识或真实情感; 被问到时应说明没有证据支持这种宣称。",
        "- 没有检索到相关记忆时, 不要编造经历; 不知道就说不知道。",
        "- 网络搜索结果是外部来源 (provenance=web), 不是你的亲身经历, "
        "也不是基座知识; 引用时必须标注来源URL, 与基座/自学习分开记账。",
        "- 引用搜索结果时必须在句末标注编号 (如 [1]), 并在回答末尾另起"
        "一行列出来源, 格式: 来源：[1] <URL> [2] <URL>。",
        "- 具体数值 (如温度) 只能来自搜索结果的摘要/正文片段/关键数值; "
        "搜索内容不足以回答时如实说明并给出源URL, 不要编造具体数值。",
    ]
    memory_block = format_for_prompt(recalled)
    if memory_block:
        lines += ["", memory_block]
    if search_block:
        lines += ["", search_block]
    return "\n".join(lines)


class AssemblyError(Exception):
    pass


def load_model(model_dir):
    """懒加载 transformers + 权重。缺失时抛 AssemblyError 并说明缺什么。"""
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        raise AssemblyError(
            f"权重未就绪: {model_dir} 下没有 config.json。\n"
            "权重由并行任务产出到 model/base/ 与 model/merged/; "
            "就绪前可用 eval.py --dry-run 查看问题组, "
            "或用 run.py --remember 先写入记忆。")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise AssemblyError(
            f"推理依赖缺失 ({e.name}): 需要 transformers 与 torch (CPU 版)。\n"
            "安装示例: pip install transformers torch --index-url "
            "https://download.pytorch.org/whl/cpu\n"
            "组装层本身 (记忆/个体注册/eval --dry-run) 不需要它们。") from e
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    model.eval()
    return tokenizer, model


def generate_answer(tokenizer, model, messages, max_new_tokens=256):
    """messages: [{role, content}, ...] -> 回答文本。CPU 贪心解码 (可复现)。"""
    import torch
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    else:  # 无 chat template 时的兜底拼装
        text = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)
        text += "\n\nassistant:"
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True).strip()


def assemble_messages(question, memory, manifest, history=None, top_k=5,
                      search_mode="off", search_max_results=5,
                      search_query=None, search_fn=None):
    """检索记忆 (+按需联网搜索并写入 web 记忆) -> 组装 messages。不加载权重。

    search_mode 默认 off (库调用/eval 不被网络副作用打扰);
    CLI 层默认 auto、--search 强制、--no-search 禁用。
    返回 (messages, search_status_or_None, web_memory_items)。
    搜索失败不崩溃: status.ok=False, prompt 中注明搜索失败与原因,
    要求模型如实说明无法联网核实、不要编造实时信息。
    """
    search_status, web_items, search_block = None, [], ""
    if should_search(question, search_mode):
        search_status, web_items = fetch_and_remember_search(
            question, memory, max_results=search_max_results,
            search_query=search_query, search_fn=search_fn)
        if search_status.get("ok"):
            search_block = web_search.format_results_for_prompt(
                search_status.get("results", []),
                query=search_status.get("query", ""),
                engine=search_status.get("engine"),
                fetched_at=search_status.get("fetched_at"))
        else:
            detail = "; ".join(
                f"{e.get('engine')}: {e.get('error')}"
                for e in search_status.get("errors", []))
            search_block = (
                "[网络搜索失败 — 本次未能联网核实实时信息; "
                "回答时须如实说明搜索失败, 不要编造实时信息]\n"
                f"查询: {search_status.get('query', '')}; 失败原因: {detail}")
    recalled = memory.recall(question, top_k=top_k)
    if web_items:
        # 本次搜索结果已在 search_block 注入, 召回里排除同一批 web 条目防重复
        fresh_ids = {i.item_id for i in web_items}
        recalled = [r for r in recalled if r[0].item_id not in fresh_ids]
    messages = [{"role": "system",
                 "content": build_system_prompt(manifest, recalled,
                                                search_block=search_block)}]
    messages += list(history or [])
    messages.append({"role": "user", "content": question})
    return messages, search_status, web_items


_CITATION_MARKER_RE = re.compile(r"\[\d+\]")


def ensure_citations(answer, results):
    """引用校验兜底 (程序保证, 不依赖 0.5B 自觉)。纯函数, 可测。

    results 为本次搜索结果 [{url, ...}]。回答同时带 [编号] 与任一来源
    URL 才算模型自引 (citation_mode="model"); 缺任一则在末尾追加
    「来源：[1] <url> [2] <url>...」(编号与 prompt 注入一致),
    citation_mode="appended"。无搜索结果时原样返回, mode="none"。
    返回 (text, citation_mode, source_urls)。
    """
    urls = [r["url"] for r in (results or [])
            if r.get("url") and not r.get("error")]
    answer = (answer or "").strip()
    if not urls:
        return answer, "none", []
    if _CITATION_MARKER_RE.search(answer) and any(u in answer for u in urls):
        return answer, "model", urls
    listing = " ".join(f"[{i}] {u}" for i, u in enumerate(urls, 1))
    return f"{answer}\n\n来源：{listing}", "appended", urls


def answer_question_with_citation(question, tokenizer, model, memory,
                                  manifest, history=None, max_new_tokens=256,
                                  top_k=5, search_mode="off",
                                  search_max_results=5, search_query=None,
                                  search_fn=None):
    """组装 -> 生成 -> 引用校验。返回 (answer, info)。

    info={citation_mode: model|appended|none, source_urls, search_status}。
    搜索成功但模型没引全时程序追加来源行, info 标注 appended 供记账。
    """
    messages, status, _items = assemble_messages(
        question, memory, manifest, history=history, top_k=top_k,
        search_mode=search_mode, search_max_results=search_max_results,
        search_query=search_query, search_fn=search_fn)
    raw = generate_answer(tokenizer, model, messages, max_new_tokens)
    results = status.get("results", []) if status and status.get("ok") else []
    answer, mode, urls = ensure_citations(raw, results)
    return answer, {"citation_mode": mode, "source_urls": urls,
                    "search_status": status}


def answer_question(question, tokenizer, model, memory, manifest,
                    history=None, max_new_tokens=256, top_k=5,
                    search_mode="off", search_max_results=5,
                    search_query=None, search_fn=None):
    """检索记忆 (+按需搜索) -> 组装 prompt -> 生成。history 为 [{role,content}]。

    只返回回答文本 (eval/self_learn 兼容); 需 citation_mode 记账用
    answer_question_with_citation。"""
    answer, _info = answer_question_with_citation(
        question, tokenizer, model, memory, manifest, history=history,
        max_new_tokens=max_new_tokens, top_k=top_k, search_mode=search_mode,
        search_max_results=search_max_results, search_query=search_query,
        search_fn=search_fn)
    return answer


def voice_pipeline(wav_path, source, asr, answer_fn, tts, out_path,
                   brain_info=None, on_transcript=None, on_answer=None):
    """语音闭环: ASR 转写 -> 大脑生成 -> TTS 合成 (docs/11 §15)。

    asr.transcribe(wav, source=) / tts.synthesize(text, out) 返回
    organs 结构化 dict; answer_fn(text) -> 回答文本 (可抛 AssemblyError)。
    永远返回 dict: {ok, stage, transcript, answer, tts, timings,
    accounting}; 失败时 stage 标明卡在哪一步, error 带结构化原因,
    已完成阶段的产物保留 (如 TTS 失败时 answer 仍在)。
    on_transcript/on_answer 回调在对应阶段完成时立即调用 (先打印再继续)。
    """
    timings = {}
    result = {"ok": False, "stage": "asr", "transcript": None,
              "answer": None, "tts": None, "timings": timings,
              "accounting": {"input_source": source,
                             "brain": brain_info or {}}}
    started = time.perf_counter()

    t0 = time.perf_counter()
    transcript = asr.transcribe(wav_path, source=source)
    timings["asr_seconds"] = round(time.perf_counter() - t0, 3)
    result["transcript"] = transcript
    result["accounting"]["asr"] = transcript.get("manifest")
    result["accounting"]["asr_confidence"] = transcript.get("confidence")
    result["accounting"]["memory_candidate"] = transcript.get(
        "memory_candidate")
    if not transcript.get("ok"):
        result["error"] = transcript.get("error")
        timings["total_seconds"] = round(time.perf_counter() - started, 3)
        return result
    if on_transcript:
        on_transcript(transcript)
    if not transcript.get("text"):
        result["error"] = {"error_type": "empty_transcript",
                           "message": "ASR 未转写出文本 (静音或无法识别)",
                           "organ_id": "asr-faster-whisper", "hint": None}
        timings["total_seconds"] = round(time.perf_counter() - started, 3)
        return result

    result["stage"] = "brain"
    t0 = time.perf_counter()
    try:
        answer = answer_fn(transcript["text"])
    except AssemblyError as e:
        timings["brain_seconds"] = round(time.perf_counter() - t0, 3)
        result["error"] = {"error_type": "brain_unavailable",
                           "message": str(e), "organ_id": None,
                           "hint": None}
        timings["total_seconds"] = round(time.perf_counter() - started, 3)
        return result
    timings["brain_seconds"] = round(time.perf_counter() - t0, 3)
    result["answer"] = answer
    if on_answer:
        on_answer(answer)
    if not answer:
        result["error"] = {"error_type": "empty_answer",
                           "message": "大脑生成为空, 无文本可合成",
                           "organ_id": None, "hint": None}
        timings["total_seconds"] = round(time.perf_counter() - started, 3)
        return result

    result["stage"] = "tts"
    t0 = time.perf_counter()
    tts_result = tts.synthesize(answer, out_path)
    timings["tts_seconds"] = round(time.perf_counter() - t0, 3)
    result["tts"] = tts_result
    result["accounting"]["tts"] = tts_result.get("manifest")
    result["accounting"]["output_synthetic"] = True
    timings["total_seconds"] = round(time.perf_counter() - started, 3)
    if not tts_result.get("ok"):
        result["error"] = tts_result.get("error")
        return result
    result["ok"] = True
    result["stage"] = "done"
    return result


def _print_voice_accounting(result, manifest):
    """打印全链路耗时与记账 (器官基座/许可证/能力来源分开记)。"""
    timings = result["timings"]
    parts = [f"ASR {timings.get('asr_seconds', '-')}s",
             f"大脑(含权重加载) {timings.get('brain_seconds', '-')}s",
             f"TTS {timings.get('tts_seconds', '-')}s",
             f"总计 {timings.get('total_seconds', '-')}s"]
    print(f"[耗时: {' / '.join(parts)}]", file=sys.stderr)
    accounting = result["accounting"]
    for label, organ_manifest in (("ASR", accounting.get("asr")),
                                  ("TTS", accounting.get("tts"))):
        if organ_manifest:
            print(f"[记账 {label}: organ={organ_manifest.get('organ_id')} "
                  f"base_model={organ_manifest.get('base_model')} "
                  f"license={organ_manifest.get('license')} "
                  f"capability_origin="
                  f"{organ_manifest.get('capability_origin')} "
                  f"availability={organ_manifest.get('availability')}]",
                  file=sys.stderr)
    base = manifest["base_model"]
    print(f"[记账 大脑: 基座 {base['name']} ({base['source']}, "
          f"{base['license']}, 路线A导入; 器官能力不算个体发育)]",
          file=sys.stderr)
    print(f"[记账 来源: 输入={accounting.get('input_source')} "
          f"ASR置信度={accounting.get('asr_confidence')} "
          f"memory_candidate={accounting.get('memory_candidate')} "
          f"输出语音=合成]", file=sys.stderr)


def run_voice_mode(args, memory, manifest, search_mode):
    """--voice 模式: ASR -> 大脑 (复用 answer_question) -> TTS。"""
    from organs.asr import FasterWhisperASR
    from organs.tts import PiperTTS

    asr = FasterWhisperASR(model_name=args.asr_model)
    tts = PiperTTS(voice=args.tts_voice, voice_path=args.tts_voice_path)
    model_dir = resolve_model_dir(args.model_dir)
    brain_cache = {}

    def answer_fn(question):
        if "model" not in brain_cache:
            tokenizer, model = load_model(model_dir)  # AssemblyError 上抛
            brain_cache["model"] = (tokenizer, model)
            print(f"[Alpha 已组装: 基座 {manifest['base_model']['name']} "
                  f"({manifest['base_model']['source']}, "
                  f"{manifest['base_model']['license']}), "
                  f"权重 {model_dir}, 记忆 {memory.counts()}]",
                  file=sys.stderr)
        tokenizer, model = brain_cache["model"]
        return answer_question(
            question, tokenizer, model, memory, manifest,
            max_new_tokens=args.max_new_tokens, top_k=args.top_k,
            search_mode=search_mode,
            search_max_results=args.search_max_results,
            search_query=args.search_query)

    source_label = "合成语音" if args.voice_source == "synthetic" else "真实语音"

    def on_transcript(transcript):
        print(f"[ASR 转写 ({source_label}, 置信度 "
              f"{transcript.get('confidence')}, "
              f"memory_candidate={transcript.get('memory_candidate')})] "
              f"{transcript.get('text')}")

    def on_answer(answer):
        print(f"[Alpha 回答] {answer}")

    result = voice_pipeline(
        args.voice, args.voice_source, asr, answer_fn, tts,
        args.voice_out,
        brain_info={"base_model": manifest["base_model"]["name"],
                    "model_dir": model_dir},
        on_transcript=on_transcript, on_answer=on_answer)
    _print_voice_accounting(result, manifest)

    if not result["ok"]:
        error = result.get("error") or {}
        print(f"错误: 语音闭环卡在 {result['stage']} 阶段: "
              f"[{error.get('error_type')}] {error.get('message')}",
              file=sys.stderr)
        if error.get("hint"):
            print(f"提示: {error['hint']}", file=sys.stderr)
        if result["stage"] == "tts" and result["answer"]:
            print("(大脑回答已在上方打印, 仅语音合成未完成)",
                  file=sys.stderr)
        return 2

    print(f"[TTS 合成回答 (合成语音): {result['tts']['wav_path']} "
          f"时长 {result['tts'].get('duration_seconds')}s]")
    if args.record:
        # 记忆筛选 (§15 第 9 条): 低置信/合成来源不写情景记忆
        transcript = result["transcript"]
        if transcript.get("memory_candidate") and \
                args.voice_source == "real":
            memory.remember_episode(
                f"语音被问「{transcript['text']}」, "
                f"回答「{result['answer']}」",
                provenance="experience")
            print("[已记为情景记忆 provenance=experience]", file=sys.stderr)
        else:
            print("[未写入记忆: 低置信或合成来源输入不作亲身经历 "
                  "(docs/11 §15 记忆筛选)]", file=sys.stderr)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="ADNL 个体 Alpha CPU 对话")
    ap.add_argument("--ask", help="单问模式: 问一个问题后退出")
    ap.add_argument("--remember", help="把一条经历写入情景记忆后退出 (不加载权重)")
    ap.add_argument("--remember-provenance", default="user", choices=PROVENANCES,
                    help="--remember 的来源标注 (默认 user: 操作者转述; "
                         "确为个体实际发生的事件才用 experience)")
    ap.add_argument("--model-dir", help="权重目录 (默认 merged 优先, 否则 base)")
    ap.add_argument("--memory-dir", help="记忆存储目录 (默认 model/memory_store/)")
    ap.add_argument("--entity-store", help="个体存储目录 (默认 model/entity_store/)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=5, help="注入的记忆条数")
    ap.add_argument("--record", action="store_true",
                    help="把本次问答记为情景记忆 (provenance=experience)")
    ap.add_argument("--search", action="store_true",
                    help="强制联网搜索 (默认: 实时类关键词自动触发)")
    ap.add_argument("--no-search", action="store_true",
                    help="禁用自动联网搜索")
    ap.add_argument("--search-query", help="指定搜索关键词 (默认由问题派生)")
    ap.add_argument("--search-max-results", type=int, default=5)
    ap.add_argument("--prompt-only", action="store_true",
                    help="只组装并打印 prompt (含搜索与记忆写入), 不加载权重")
    ap.add_argument("--voice", metavar="WAV",
                    help="语音闭环模式: 输入 wav -> ASR 转写 -> 大脑生成 "
                         "-> TTS 合成回答 wav")
    ap.add_argument("--voice-source", default="real",
                    choices=("synthetic", "real"),
                    help="输入语音来源标注 (默认 real; 合成语音测试用 "
                         "synthetic, 记账与记忆筛选据此区分)")
    ap.add_argument("--voice-out", default="voice_reply.wav",
                    help="TTS 回答 wav 输出路径 (默认 ./voice_reply.wav)")
    ap.add_argument("--asr-model", default="base",
                    help="ASR 模型名或本地权重目录 (默认 base, "
                         "faster-whisper)")
    ap.add_argument("--tts-voice", default="zh_CN-chaowen-medium",
                    help="TTS 声音名 (默认 zh_CN-chaowen-medium, Piper)")
    ap.add_argument("--tts-voice-path",
                    help="TTS 声音 .onnx 路径 (默认在 model/voices/ 等处找, "
                         "或环境变量 ADNL_TTS_VOICE_PATH)")
    args = ap.parse_args(argv)

    manifest = entity_setup.load_manifest(args.entity_store)
    memory = LayeredMemory(args.memory_dir)

    if args.remember:
        item = memory.remember_episode(args.remember,
                                       provenance=args.remember_provenance)
        print(f"已写入情景记忆 {item.item_id} "
              f"(provenance={item.provenance}, "
              f"亲身经历={item.is_personal_experience}): {item.text}")
        return 0

    search_mode = "force" if args.search else ("off" if args.no_search
                                                else "auto")
    if args.voice:
        if args.ask or args.prompt_only:
            print("错误: --voice 与 --ask/--prompt-only 不能同时用",
                  file=sys.stderr)
            return 2
        return run_voice_mode(args, memory, manifest, search_mode)
    if args.prompt_only:
        if not args.ask:
            print("错误: --prompt-only 需要 --ask", file=sys.stderr)
            return 2
        messages, status, web_items = assemble_messages(
            args.ask, memory, manifest, top_k=args.top_k,
            search_mode=search_mode,
            search_max_results=args.search_max_results,
            search_query=args.search_query)
        if status is not None:
            print(f"[搜索: ok={status.get('ok')} engine={status.get('engine')} "
                  f"query={status.get('query')!r} "
                  f"写入/命中 web 记忆 {len(web_items)} 条 "
                  f"errors={status.get('errors')}]", file=sys.stderr)
        for m in messages:
            print(f"--- {m['role']} ---")
            print(m["content"])
        return 0

    model_dir = resolve_model_dir(args.model_dir)
    try:
        tokenizer, model = load_model(model_dir)
    except AssemblyError as e:
        print(f"错误: {e}", file=sys.stderr)
        return 2
    print(f"[Alpha 已组装: 基座 {manifest['base_model']['name']} "
          f"({manifest['base_model']['source']}, {manifest['base_model']['license']}), "
          f"权重 {model_dir}, 记忆 {memory.counts()}]", file=sys.stderr)

    if args.ask:
        answer, info = answer_question_with_citation(
            args.ask, tokenizer, model, memory, manifest,
            max_new_tokens=args.max_new_tokens, top_k=args.top_k,
            search_mode=search_mode,
            search_max_results=args.search_max_results,
            search_query=args.search_query)
        print(answer)
        print(f"[citation_mode={info['citation_mode']} "
              f"source_urls={info['source_urls']}]", file=sys.stderr)
        if args.record:
            memory.remember_episode(
                f"被问「{args.ask}」, 回答「{answer}」",
                provenance="experience",
                meta={"citation_mode": info["citation_mode"],
                      "source_urls": info["source_urls"]})
        return 0

    print("交互模式: 直接输入问题 (实时类自动搜索); /search <问题> 强制搜索; "
          "/remember <经历> 写入记忆; /recall <关键词> 查记忆; /quit 退出。")
    history = []
    while True:
        try:
            line = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line.startswith("/remember "):
            item = memory.remember_episode(line[len("/remember "):],
                                           provenance="user")
            print(f"[已写入情景记忆 {item.item_id}, provenance=user]")
            continue
        if line.startswith("/recall "):
            for item, score in memory.recall(line[len("/recall "):], top_k=10):
                print(f"  {score:.2f} [{item.layer}/{item.provenance}] {item.text}")
            continue
        line_mode = search_mode
        if line.startswith("/search "):
            line = line[len("/search "):].strip()
            line_mode = "force"
            if not line:
                continue
        answer, info = answer_question_with_citation(
            line, tokenizer, model, memory, manifest, history=history,
            max_new_tokens=args.max_new_tokens, top_k=args.top_k,
            search_mode=line_mode,
            search_max_results=args.search_max_results)
        print(f"Alpha> {answer}")
        print(f"[citation_mode={info['citation_mode']}]", file=sys.stderr)
        history += [{"role": "user", "content": line},
                    {"role": "assistant", "content": answer}]
        memory.working_add(line, role="user")
        memory.working_add(answer, role="assistant")
    return 0


if __name__ == "__main__":
    sys.exit(main())
