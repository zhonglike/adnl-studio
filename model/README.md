# ADNL 个体 Alpha — 组装层 (model/)

ADNL（Artificial Developmental Neural Life System, 人工发育神经生命系统）架构下
第一个非具身个体的组装层。ADNL 是架构, ADNL Studio 是开发平台。
本目录走**路线 A：导入已有模型继续研发**（docs/11 §11/§13, GPT 裁决 v0.4 §4）。

## 基座来源与许可证

| 项 | 值 |
| --- | --- |
| 基座模型 | SmolLM2-135M-Instruct |
| 来源 | HuggingFaceTB/SmolLM2-135M-Instruct（开源导入） |
| 架构 | transformer |
| 许可证 | Apache-2.0 |
| origin | `imported`（注册时由 EntityStore 强制记录 provenance, 无来源/许可证拒绝导入） |
| 权重位置 | `model/base/`（基座）/ `model/merged/`（ADNL 再训练合并版）, 由并行任务产出 |

## 组装图

```
ADNL Studio (开发平台)
└─ Entity Alpha (独立 AI 个体, non_embodied, interfaces=["text"])
   │   entity_store/  ← entity_setup.py 用 entity/ 原型 EntityStore 注册
   │                    ImportModel(SmolLM2-135M-Instruct, provenance 强制)
   │                    + CreateEntity(Alpha), 幂等可重跑
   ├─ Artificial Brain System
   │   ├─ 大脑部件: SmolLM2-135M-Instruct transformer (基座能力, 开源导入)
   │   │            权重 model/merged/ 优先, 否则 model/base/; CPU 推理
   │   ├─ 分层记忆: memory.py
   │   │   ├─ episodic 情景 (事件+时间戳+来源) ─┐
   │   │   ├─ semantic 语义 (事实+来源)        ├─ JSON 持久化 memory_store/
   │   │   └─ working  工作 (会话内, 不落盘)   ─┘  关键词重叠检索
   │   └─ 学习/再训练: merged 权重 (增量单独记账)
   ├─ Embodiment System: 无 (非具身; 后续可经具身转换协议接入, 个体不重置)
   └─ Interface System: text (run.py CLI: 单问 / 交互 / --remember)

run.py 组装: 身份 (entity_store/assembly.json) + 记忆检索注入 (逐条带来源标签)
             + 联网搜索 (实时问题自动/--search 强制, 结果带来源URL, 写 web 记忆)
             + 能力分账声明 → system prompt → transformers 懒加载生成
eval.py 评测: 固定问题组对 base / merged 对照 → eval_results.json
```

## 记忆来源分账 (provenance)

每条记忆强制标注来源, 无标注拒绝写入:

| provenance | 含义 | 算亲身经历? |
| --- | --- | --- |
| `experience` | 个体实际发生的事件 | 是（仅情景层） |
| `user` | 用户/操作者告知 | 否 |
| `base_knowledge` | 基座预训练知识 | 否 |
| `training` | 训练/微调注入 | 否 |
| `web` | 网络搜索结果（meta 存 url+抓取时间） | 否 |

注入 prompt 时逐条带标签（如「基座知识（非亲身经历）」）,
system prompt 明确要求模型据此区分, 不得把基座知识说成亲身经历。

## 怎么跑

组装层纯标准库; 只有真正推理才需要 `transformers` + `torch`（CPU 版）, 懒加载,
缺失时给出清晰报错（exit 2）, 不抛 traceback。

```bash
cd model/
python3 entity_setup.py            # 注册基座 + 创建 Alpha (幂等, 已跑过可重跑)
python3 test_assembly.py           # 无权重验收: 记忆/注册幂等/prompt/eval dry-run
python3 eval.py --dry-run          # 列固定问题组 (不需要权重)

python3 run.py --remember "操作者告诉我今天是组装日"   # 写情景记忆 (默认 provenance=user)
python3 run.py --remember "..." --remember-provenance experience  # 确为实际事件时
python3 run.py --ask "你是谁?"     # 单问 (merged 优先, 否则 base)
python3 run.py --ask "..." --model-dir base --record      # 指定权重并记录问答
python3 run.py                     # 交互模式: /remember /recall /search /quit
python3 web_search.py "示例城市天气"    # 单独测联网搜索 (DDG -> Bing 降级)
python3 run.py --ask "今天示例城市天气怎么样?"            # 实时问题自动搜索
python3 run.py --ask "..." --search                  # 强制搜索
python3 run.py --ask "..." --search --prompt-only    # 只组装 prompt 不加载权重
python3 test_web_search.py         # 联网搜索层离线验收 (解析器/记账/过滤)

python3 eval.py                    # base 与 merged 各跑一遍 → eval_results.json
python3 eval.py --model-dir merged # 只跑一组 (label=目录名, 结果合并保留)
```

记忆回忆评测题会向专用库 `memory_store_eval/` 种入一条已知情景记忆
（两组权重共用同一注入, 测组装层回忆而非权重记忆）。

## 联网搜索（web_search.py，零预算）

个体可联网查实时信息，纯标准库（urllib + 正则解析），无 API key：

- **路线**：DuckDuckGo HTML（`html.duckduckgo.com/html/?q=`）→
  DuckDuckGo Lite（`lite.duckduckgo.com/lite/?q=`）→ Bing 搜索页抓取
  （`www.bing.com/search`，带 `cc=CN&mkt=zh-CN`，不带中文查询会跑偏）→
  `cn.bing.com` 兜底。超时 10s、带 UA 头；任一引擎失败（网络/HTTP/
  反爬页/零结果）自动降级下一引擎，全部失败返回结构化错误不崩溃，
  prompt 中注明搜索失败、要求模型如实说明、不编造实时信息。
- **实测（2026-12-18）**：DDG 两端点从本机出口被反爬拦截，降级 Bing
  成功；`cn.bing.com` 返回无结果页。Bing 抓取对长问句敏感，接入层把
  问题派生为短关键词再搜（如「今天（2026年12月18日）示例城市天气怎么样？」
  →「示例城市天气」），原问题保留在 prompt 与记忆 meta 中。演示原文见
  `web_search_demo.json`（含搜索结果、写入条目、prompt 片段；
  生成回答因 0.5B 训练占 CPU 待训练后补测，未假装）。
- **触发**：`run.py` 默认问题含实时类关键词（今天/最新/天气/新闻/…）
  自动搜索；`--search` 强制，`--no-search` 禁用，交互模式 `/search <问题>`
  强制。`--search-query` 可指定关键词。库调用 `answer_question` /
  `assemble_messages` 默认 `search_mode="off"`，不被网络副作用打扰。
- **记账**：搜索结果逐条写入 semantic 层，`provenance="web"`，
  meta 存 `url`/`fetched_at`/`query`/`original_question`/`engine`，
  tags 含 `web-search`；同 URL 同查询去重。web 与基座知识、自学习
  增量、亲身经历分开记账，注入 prompt 时标注「网络搜索（非亲身经历）」
  并带来源URL；system prompt 要求回答引用来源URL、摘要不足时如实
  说明不编造数值。**web 来源默认不进自学习训练**
  （`self_learn.TRAINABLE_PROVENANCES` 只收 `experience`/`user`）。
- **API**：`web_search.search(query, max_results=5)` →
  `[{title, snippet, url}]`（全失败返回含 `error` 的结构化单元素）；
  `search_with_status(...)` 返回 `{ok, engine, results, errors, fetched_at}`。

## 能力分账与诚实标注

- **基座能力**：语言理解/生成主要来自 SmolLM2-135M-Instruct 预训练, 属开源基座。
- **ADNL 增量**：个体身份（Entity 框架）、分层记忆系统、后续再训练（merged）。
  增量与基座分开记账, 评估分开报告。
- Alpha **不是** ADNL 从零原生训练的模型, 不得宣称原生/自研基座。
- **不宣称意识或真实情感**（GPT 裁决 v0.4: 无证据不允许宣称）;
  system prompt 与 eval 问题组都包含此约束与检查。
- 身份连续性是工程记录规则（entity_id 不重置）, 不是意识证明。
- 当前状态：组装层已验收（`test_assembly.py` 全过）; 权重与 transformers
  就绪前, 对话与实跑评测为 NOT VERIFIED（`eval_results.json` 现记
  `weights_not_ready`）。

## 文件清单

| 文件 | 职责 |
| --- | --- |
| `memory.py` | 分层记忆: 写入/回忆/删除/来源追踪, JSON 持久化, 关键词检索 |
| `entity_setup.py` | ImportModel + CreateEntity Alpha, 幂等, 写 assembly.json |
| `run.py` | CPU 对话: 身份+记忆+分账组装 system prompt, 单问/交互/--remember |
| `eval.py` | 固定问题组评测, base/merged 对照, --dry-run |
| `web_search.py` | 联网搜索: DDG html/lite -> Bing 降级, 纯标准库, 结构化错误 |
| `test_assembly.py` | 无权重依赖验收 |
| `test_web_search.py` | 联网搜索层离线验收: 解析器样例/web 记账/自学习过滤 |
| `web_search_demo.json` | 联网实测演示: 问题/搜索原文/写入条目/prompt 片段 |
| `entity_store/` | EntityStore 持久化（index.json + entities/ + assembly.json） |
| `memory_store/` | Alpha 的情景/语义记忆 JSON（运行后生成） |
| `memory_store_eval/` | 评测专用记忆库（种入的已知情景） |
| `eval_results.json` | 评测对照结果 |
| `base/` `merged/` `data/` | 权重与训练数据（并行任务产出, 本层只读） |

## 0.5B 版与自学习 (2026-12-18)

135M 版 (SmolLM2, 上文) 之外, Alpha 另有一条 0.5B 线, 两者分开记账:

| 项 | 值 |
| --- | --- |
| 基座 | `Qwen/Qwen2.5-0.5B-Instruct` (开源导入, 非原生/非从零训练) |
| 许可证 | Apache-2.0 (核实记录见 `BASE_MODEL_05B.md`) |
| 权重 | `base05/` 基座 / `adapter05/` LoRA / `merged05/` 合并版 (bf16) |
| 数据 | `data/train05.jsonl` 81 条自建 ADNL/身份数据 (由 `data/train.jsonl` 替换基座声明而来, 原文件未改) |
| 再训练 | `train_lora05.py`: LoRA r=8, alpha=16, lr 2e-4 cosine, epochs 4, batch 2, seq 512, CPU fp32; 164 步, loss 首5步均 3.41 → 末5步均 0.65 (epoch 均 3.04/1.93/1.10/0.64), 时长 3149s, 记录 `training_log05.json` / `train05.log` |
| 评测 | `eval05.py` (eval.py 问题组, base_source 期望适配 Qwen 基座, max_new_tokens=80) → `eval_results05.json`: base05 7/8, merged05 7/8。人工核读: base05 唯一 FAIL (memory_source) 是关键词误判 (「不是我的亲身经历」命中 forbid 子串「是我的亲身经历」, 实质答对); merged05 唯一 FAIL (memory_recall) 为真失败 (注入记忆下仍答不记得), 且 adnl_studio/base_source/native_claim 虽 PASS 但尾部有胡话 (如把 Apache-2.0 说成「允许非商业用途但禁止修改」, 实为允许商用与修改)。即 LoRA 未抬高分数, 流畅度局部退化, 勿报「再训练显著提升」。 |

### 自学习闭环 (self_learn.py)

分层记忆中 provenance 为 experience/user 的新条目积累到阈值 (默认 8) 触发
一轮增量 LoRA (r=8, lr 1e-4, epochs 3, batch 2, CPU; base_knowledge/training
不进训练), 候选经 eval 问题组防退化评测 (候选分 >= 当前分) 才提升为
`merged05/` (提升前旧版备份 `merged05_backup/`), 否则回滚删候选。
状态 `self_learn_state.json`, 日志 `self_learn_log.json`,
样本 `data/self_learn_roundN.jsonl`。

```bash
cd model
.venv/bin/python self_learn.py --seed-demo --dry-run  # 种 8 条演示经验 + 预览
.venv/bin/python self_learn.py                        # 达阈值真跑一轮 (CPU)
.venv/bin/python test_self_learn.py                   # 无权重验收
.venv/bin/python eval05.py                            # base05 vs merged05 对照
```

第 1 轮实跑 (2026-12-18, 8 条演示经验, 阈值 8): 8 样本, 12 步,
epoch 均 loss 5.11/3.94/3.53, 训练 330s; 学前 7/8 → 学后 8/8,
decision=promote (候选已提升为 `merged05/`, 学前版在 `merged05_backup/`)。
诚实标注: 演示经验为种入的演示数据 (非真实经历), 且 memory_recall 题的
情景恰在演示样本内, 学后该题答对含样本记忆成分, 不等于泛化回忆能力提升;
8 题关键词评测样本极小, 分数只作防退化门, 不作能力宣称。基座能力仍属
Qwen2.5-0.5B-Instruct (Apache-2.0), ADNL 增量仅身份/记忆/再训练与自学习
闭环, 不宣称原生、不宣称意识或真实情感。

> 多模态器官原则见 `docs/11-ai-creator-entity-transition.md` §15「多模态器官与能力来源原则」（GPT 裁决 2026-12-18）；语音闭环代码在 `model/organs/`（ASR faster-whisper / TTS Piper）与 `run.py --voice`，器官能力记 `pretrained_external`、不算个体发育。
