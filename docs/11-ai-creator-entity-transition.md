# 11 AI Creator、独立 AI 个体与双向具身转换（v0.2 架构修正）

来源：所有者 2026-12-18 补充（GPT 方案转述，经所有者确认方向）。本文件修正并扩展 v0.1：
ADNL Studio 的定位从"人工发育系统开发环境"升级为**人工智能个体创建与发育平台**。
v0.1 的三层架构、闭环纪律、规模分级、五条硬约束继续有效；本文件在其上增加
"个体"这一级抽象与 AI Creator 功能域。冲突处以本文件为准。

## 1. 定位修正：创建的是个体，不是模型

- **Independent AI Entity（独立 AI 个体）** 是第一创建对象：身份、状态、生命周期、
  发育历史、模型谱系。模型只是构成个体的技术部件；训练/发育是个体持续发展的过程。
- 必须区分四者：**模型**（架构+参数的工件）、**AI 个体**（有身份与历史的实体）、
  **个体实例**（某时刻运行中的一份状态）、**模型版本**（个体谱系上的一个节点）。
- 具身不是给现有 AI 装身体，也不是装饰：具身个体是架构中包含身体子系统的新个体；
  非具身个体同样是完整独立个体。没有身体 ≠ 没有输入输出（文字/语音/工具接口独立）；
  有身体 ≠ 有意识（硬约束 5 不变）。

## 2. 个体架构：大脑核心 + 两个可选扩展

```
Independent AI Entity（身份/状态/生命周期/谱系）
└─ Artificial Brain System（核心，必备）
│    Neural Architecture · Memory · Learning · Cognitive
│    Motivation · Decision
├─ Embodiment System（可选）身体/感官/运动/环境交互
└─ Interface System（可选）文字/语音/文件/工具接口
```

- 人工大脑实现可替换：仿生神经模拟（SNN/回路）、混合架构、Transformer 类、
  导入模型改造等；不强行要求每个个体模拟生物人脑。不同实现经统一 Brain 接口接入
  （感知输入端口、行动输出端口、调制端口、记忆读写、检查点/恢复、能力声明）。
- 混合型个体（语言模型+神经模拟+记忆+具身控制）是合法组合，但外部 LLM 参与必须
  显式标注、单独记账，不计入自主发育成绩（硬约束 2 不变）。

## 3. 两种创建模式（同一创建器，Create New AI Entity）

| | A. Embodied AI Creation | B. Non-Embodied AI Creation |
|---|---|---|
| 构成 | 人工大脑 + 虚拟身体 + 感官 + 运动 + 环境交互 | 人工大脑 + 记忆/认知/学习 + 可选语言/工具接口 |
| 典型 | 从零学习的人工个体、神经模拟实验体 | 语言/数学/逻辑/研究/规划型个体 |
| 共同 | 独立身份、持久记忆、检查点、训练/评估、版本、发育历史 | 同左 |

创建流程：选类型 → 选大脑架构（从零设计/仿生/SNN/混合/导入改造）→ 身体与感官
（具身时，可创建后由 AI 辅助细化）→ 输入输出接口 → 生成设计方案待审核 → 创建与验证。

个体类型谱系（可组合，不强制统一模板）：Non-Embodied / Virtual Embodied /
Neural Simulation-Based / Hybrid / Multi-Agent（群体）/ Developmental / Evolutionary。

## 4. AI Creator 功能域（新增核心系统）

AI 参与设计、创建、训练新个体；产出不是一段代码，而是**完整设计方案**：
神经系统结构、身体与感官、记忆与学习、动机与行为调节、训练环境、数据结构与
模型文件、资源需求、可执行训练计划。用户审核后才创建、测试、训练。

| 子系统 | 职责 |
|---|---|
| AI Architect | 自然语言→架构方案；神经拓扑生成；组件选择；依赖分析；资源估算；设计校验；多方案比较 |
| Model Builder | 神经网络/SNN/混合架构构建；记忆与学习系统构建；参数配置；导入导出（含 GGUF 适配） |
| Brain Builder | 人工神经系统与回路（承接 v0.1 Neural Construction） |
| Embodiment Builder | 身体/骨骼/肌肉/感官/运动（承接 Body+Sensory Studio） |
| Training Designer | 课程/任务/环境生成；RL/模仿/自监督/持续/发育学习编排；评估与复现实验 |
| Evolution Lab | 架构/参数变异与重组；种群实验；亲子继承；分支；回归检测；回滚 |

治理纪律（硬性）：
- AI 生成的修改必须可审核、可版本化、可回滚；高影响变更须人工批准。
- 不许只看综合分数宣布进化成功：独立测试集 + 可复现记录 + 基线对比。
- 沙箱执行、权限化工具访问、训练资源上限、数据溯源、实验隔离。
- 不宣称自动架构生成保证智能/意识/自我改进成功。AI 自动设计架构（已可做一部分）
  与自动生成具长期自主学习/稳定记忆/泛化的个体（远未解决）是两个研发阶段。

参考生态（借鉴不拼装，许可证逐项核）：MuJoCo（已采用）、LeRobot、Isaac Lab、
Genesis、ManiSkill3。**CPU 小规模实验是硬要求**，不得把 NVIDIA GPU 当启动条件。

## 5. 双向具身转换（底层架构原则）

> 具身状态不是身份的永久属性，而是可动态添加、移除、切换的系统配置。
> 身体可以改变，个体不应因此被重置。

### 5.1 Embodiment Transition System（新增独立模块）

- **Attachment**：为非具身个体创建/导入身体，配置感官与运动接口，建立闭环，
  训练感官运动适应；保留身份、记忆、学习历史、认知状态。
- **Detachment**：安全脱离身体，停用/重构具身依赖控制；保留大脑、身份、持久记忆、
  学习成果；身体经验转为可访问的历史/抽象表示（动作知识保留，不再要求执行
  不存在的肢体动作）；验证无身体状态下仍可运行。
- **Sensorimotor Adaptation / Memory Compatibility / Identity Preservation**：
  新接口适应训练；身体/空间/动作记忆兼容处理；身份与历史独立于身体配置管理。
- **Transition Checkpointing / Rollback / Capability Revalidation**：转换前后检查点、
  失败回滚、能力复验（记忆完整性、行为能力、稳定性量化对比）。
- 高级：Multiple Body Profiles、Body Switching、不同形态、Temporary Embodiment、
  Shared-Brain Multi-Body（并行同步问题单独处理，多身体 ≠ 多个体）、Embodiment History。

### 5.2 保留矩阵

| 系统 | 非具身→具身 | 具身→非具身 |
|---|---|---|
| 大脑/记忆/学习成果/身份历史 | 保留 | 保留 |
| 身体结构 | 新建 | 脱离或归档 |
| 感官/运动 | 新建并训练适应 | 停用或保留接口/归档 |
| 身体相关记忆 | 继续使用并适配 | 转为可访问历史记录 |

### 5.3 验证协议（量化，不假设完美保留）

创建非具身个体 → 接口训练 → 接入身体 → 验证感官运动适应 → 脱离身体 →
验证记忆/身份连续性 → 接入不同身体 → 验证适应与能力变化。
全程记录：保留了什么、转化了什么、什么变得不可访问、什么丢失了、恢复行为如何。

## 6. 数据模型增量（在 docs/04 之上）

```
AIEntity { entity_id, name, created_at, lineage{parents[], branch_of},
           brain_ref, embodiment_refs[] (可空/多身体配置), interface_refs[],
           identity_state, developmental_history_ref, capability_profile }
BrainInstance { architecture_type, model_refs[], memory_store_ref,
                learning_config, checkpoint_chain[] }
EmbodimentProfile { body_def_ref, sensor_channels[], motor_channels[],
                    adaptation_state, attached_periods[] }
TransitionRecord { entity_id, from_config, to_config, checkpoint_before/after,
                   preserved/transformed/inaccessible/lost 清单, validation_report }
```

项目布局增量：`entities/<entity-id>/`（brain/、embodiment/、interfaces/、
memory/、history/、transitions/），与 v0.1 的 organism/world/tasks/experiments 并存；
organism 视为具身个体的早期特例，逐步迁入 entities 模型。

## 7. 与 v0.1 路线的关系

- Phase 0 已建成的闭环 = 一个具身个体的最小原型（大脑=LIF 内核，身体=两关节臂），
  其检查点/对照/确定性机制直接服务于个体身份与转换验证。
- 新增里程碑（排期由主聊定）：Entity 数据模型与 Brain 接口 → 非具身个体最小原型
  （文字接口+记忆+学习）→ Attachment/Detachment 转换协议原型（同一内核接/脱两关节臂，
  量化记忆与能力保留）→ AI Architect 设计方案生成（模板+校验起步，不承诺自主发明架构）。
- GPT v0.1 裁决的十项整改（ADNL-01..10，见 docs/reviews/）与本修正合并推进。

## 8. AI Development Assistant 与治理清单（所有者任务书逐项落实）

AI 助手十项能力（受控操作面，不是自由代码执行）：
1 理解所需能力 → 2 提议架构 → 3 解释每组件必要性 → 4 生成架构与配置 →
5 估算硬件/存储 → 6 经受控命令构建（走 Command 接口，Core 校验）→
7 生成训练实验 → 8 运行验证测试 → 9 分析失败 → 10 提议并实施**经批准**的修改。
所有 AI 生成修改：可审查（diff 形式）、版本化、可逆（回滚到检查点/上一版本）。

独立身份与生命周期：Individual Identity、Persistent Memory、Checkpointing、
Architecture Versioning、Identity Migration、Individual Branching、
Parent-Offspring Creation、Knowledge Transfer、Developmental History、
Capability Tracking——全部挂在 entity_id 下，与身体配置解耦（§5）。

安全治理：Sandboxed Execution、Permission-Based Tool Access、Training Resource
Limits、Dataset Provenance、Model Lineage、Reproducible Evaluation、
Human Approval for High-Impact Changes、Experiment Isolation、Rollback/Recovery。

## 9. 首个设计交付九问（本文件即答卷要点）

1. **AI 如何创建另一个 AI**：AI Architect 把自然语言目标编译为结构化设计方案
   （组件清单+依赖+资源估算+训练计划），经校验与人工审核后，由受控命令在 Core
   中实例化为新 entity；AI 不直接写运行时代码进真相层。
2. **生成架构如何变可执行模型**：方案 → 模型定义（TOML/二进制，内容寻址）→
   Core 校验（接口兼容、资源预算、学习规则合法性）→ 实例化 Brain/Embodiment/
   Interface → 冒烟验证（闭环通断、确定性、检查点）→ 进入训练。
3. **不同 AI 类型**：§3 类型谱系，靠 Brain 实现可替换 + 两个可选扩展组合，
   不强制统一架构。
4. **可选具身**：§2 架构与 §5 转换系统；具身是配置不是身份。
5. **训练与进化**：Training Designer 编排课程与评估；Evolution Lab 做变异/重组/
   种群/分支，独立测试集+基线+复现记录才算进步，不看单一综合分数。
6. **AI 生成代码/配置验证**：沙箱运行、静态校验、资源配额、冒烟测试、diff 审核、
   版本化与回滚；未过验证的生成物不进 Core 真相层。
7. **CPU-only**：T1 档（约 10k 神经元/1M 突触）为普通电脑目标且实时性待实测
   （GPT 裁决 ADNL-08）；Phase 0 已在 VM CPU 约 5.5× 实时跑通小闭环。
8. **可集成开源**：MuJoCo（已用，Apache-2.0）；LeRobot/Isaac Lab/Genesis/
   ManiSkill3 仅作参考与可选适配，许可证与硬件要求逐项核，不拼装成本体；
   Brian2/NEST/NEURON 进程隔离离线对照（许可证义务不因隔离自动消失）。
9. **必须自研**：模拟真相层 Core、L1 神经内核、发育机制、Entity/身份/谱系模型、
   具身转换协议、实验与验证框架、AI Architect 的方案编译与校验。

现实边界：AI 自动设计架构已能做一部分；自动生成具长期自主学习、稳定记忆与
泛化能力的新个体远未解决。两者分研发阶段，不宣传一键造新人类。

## 10. 最终平台关系与 MVP 计划

```
ADNL Studio（统一 AI 创建、发育与研究平台）
├─ AI Creator        设计、生成和创建新 AI（Architect/Model Builder）
├─ Brain Builder     神经系统
├─ Body Builder      人工身体（Embodiment Builder）
├─ Mind Builder      记忆、认知、学习
├─ World Builder     环境与生态
├─ Training & Development  训练、发育、测试、持续学习
└─ Evolution Lab     迭代、分支、遗传、群体进化
```

与 v0.1 八大 Studio 的映射：Neural Construction→Brain Builder；
Body+Sensory→Body Builder；Environment→World Builder；
Training→Training & Development；Evolution 不变；Visualization 与
Model Construction 按 GPT 裁决降为横向工作空间；Mind Builder 为新增显式域
（原散在神经/训练中）；AI Creator 为新增核心系统。

MVP 原型计划（先架构后实现，排期主聊定）：
- MVP-1 Entity 数据模型 + Brain 接口 + 非具身个体最小原型（文字接口+持久记忆+检查点）。
- MVP-2 具身转换协议原型：同一 LIF 内核接/脱 Phase 0 两关节臂，量化保留/丢失，
  跑 §5.3 验证协议子集。
- MVP-3 AI Architect 模板化方案生成（规则模板+校验+资源估算），人工审核后
  受控创建；不承诺自主发明新架构。
- 与 Phase 0 整改（ADNL-01..10、五组对照）并行不冲突。

## 11. 两条研发路线：已有模型再研发 + 从头研发（2026-12-18 所有者定）

ADNL Studio 相当于一个基于新架构的 AI 大模型平台：核心不是某个固定模型，
而是"个体 + 大脑 + 可选具身 + 发育/训练"的架构。两条路线同等支持：

### 路线 A：基于已有模型继续研发
- 导入已有模型（GGUF/权重文件/架构定义）注册为 Model，记录来源、许可证、
  基座谱系（provenance），禁止冒充自研/原生。
- 以导入模型为大脑部件创建 Entity，在其上继续训练、微调、架构改造
  （加记忆系统、接感官运动、换学习规则）、具身化或非具身运行。
- 继续研发的增量单独记账：哪些能力来自基座、哪些来自 ADNL 内的训练/发育，
  评估时分开报告（与硬约束 2 同源：外部模型不冒充自主发育）。

### 路线 B：从头研发
- 从零设计神经架构（SNN/仿生/混合），随机初始化，靠发育与训练形成能力；
  Phase 0 的 LIF 个体即此路线的最小实例。
- 规模分级 T0–T3 与 CPU 小规模硬要求不变，不承诺人脑级。

### 两路线汇合点
同一 Entity 框架、同一检查点/谱系/转换协议：导入模型的个体可获得身体、
可分支、可进化；从头研发的个体可导出为模型工件供其他个体复用。
Model 记录必须带 origin 字段：imported（附来源/许可证）或 native。

## 12. 定位纠正：开发平台，非 Transformer/MoE 架构（2026-12-18 所有者定）

- ADNL Studio 是**新架构的 AI 开发平台**，不是一种模型架构（如 Transformer）。
  平台提供个体创建、发育、训练、具身、进化与观察的完整开发环境。
- **不用 Transformer，不用 MoE。** 个体大脑走发育式神经路线：
  脉冲神经网络（LIF/AdEx/Izhikevich）、可塑性学习、记忆与认知系统，
  能力靠发育与训练形成，不靠预训练权重堆叠。
- 路线 A（已有模型再研发）因此限定为非 Transformer/MoE 的已有模型与
  神经工件导入；Transformer/MoE 模型不作为个体大脑部件接入
  （至多作为外部工具经 Interface 调用并单独记账，不计入个体能力）。
- 此条覆盖此前文档中"Transformer/混合型大脑可替换接入"的表述，冲突以本节为准。

## 13. 再次纠正：可基于 Transformer/MoE（2026-12-18 所有者定，覆盖 §12 相关句）

- ADNL Studio 是开发平台，本身不是 Transformer 式模型架构；
  但平台**支持基于 Transformer 和 MoE 架构**的大脑部件：
  导入已有 Transformer/MoE 模型继续研发（路线 A），或以其为架构蓝本
  从头构建训练（路线 B 的架构选项之一）。
- 原生发育路线（SNN/可塑性）与 Transformer/MoE 路线并存于同一
  Entity 框架，能力来源分开记账：基座预训练能力不冒充自主发育成绩。
- §12 中"不用 Transformer/MoE、导入限定非 Transformer/MoE"作废，
  以本节为准。具体整合方式（记忆/学习/具身接口如何接 Transformer/MoE
  大脑）送 GPT 专属窗口咨询裁决。

## 14. 命名纠正：ADNL 是架构，ADNL Studio 是开发平台（2026-12-18 所有者定）

- **ADNL = 架构**（人工发育神经生命系统一类的新 AI 架构；全称以 GPT
  专属窗口确认结果为准，所有者已要求向 GPT 核实，确认前不写死全称）。
- **ADNL Studio = 该架构的开发平台**：创建/构建/训练/观察基于 ADNL
  架构的 AI 个体，支持基于 Transformer/MoE 的大脑部件与原生发育路线。
- 此前文档中"ADNL Studio 是架构/平台"混用处以本节为准。
- ADNL 论文：所有者要求向 GPT 索取 Markdown 格式论文，取回后导出
  PDF 导出。

## 15. 多模态器官与能力来源原则（GPT 裁决 2026-12-18 落地）

来源：GPT 多模态扩展裁决（2026-12-18，原文存
`docs/reviews/gpt-multimodal-2026-12-18.md`）。本节是该裁决十原则的
落地表述，后续多模态器官（ASR/TTS/文生图/视频等）的接入、记账与
对外宣称一律按本节执行；与早期文档冲突时以本节为准。

1. **器官非大脑。** 语音识别、语音合成、图像/视频生成等是挂在
   Embodiment/Interface 上的感知与表达器官，不是大脑本身；器官的
   增删与强弱不改变个体的大脑路线（§11/§13）与身份。
2. **基座不冒充发育。** 器官能力来自其预训练基座时，记账为
   `capability_origin=pretrained_external`，与大脑基座能力、ADNL
   增量、个体学习/发育分开报告；换更强的器官不算个体"长大了"。
3. **经内部表征。** 感知器官的输出须先落成个体内部表征（文本、
   结构化事件、记忆条目）再进大脑，表达器官只渲染大脑给出的
   意图/文本；禁止器官之间直连绕过大脑、再把流水线效果冒充
   个体的理解或表达能力。
4. **产物来源账本。** 每个器官产物（转写、合成语音、生成图等）
   须可追溯：器官 id、基座模型、许可证、输入来源（真实/合成）、
   置信度与生成时间随产物记账，查不到来源的产物不进记忆、
   不作能力证据。
5. **器官可替换、身份连续。** 更换 ASR/TTS 模型或声音只是换器官，
   `entity_id` 不变、记忆与谱系不重置；替换事件像大脑切换一样
   留痕（旧器官、新器官、时间、原因），不静默替换。
6. **能力状态诚实。** 每个器官标注
   `available`/`experimental`/`unavailable`/`external_only` 之一；
   缺库、缺权重、未在本机实测的，一律报 `unavailable` 或
   `experimental` 并结构化报错，不假装可用、不拿外部服务冒充本地能力。
7. **资源约束。** 器官选型服从普通电脑/CPU 小规模硬要求：优先
   小模型与懒加载，重型器官异步或默认关闭，内存/时长预算写进
   器官清单；资源不足时降级为纯文字并明说，不拖垮大脑运行。
8. **声音与形象伦理。** 不克隆真实人物的声音/形象冒充本人，
   未经同意不使用真人声纹/肖像数据；合成语音与生成形象须标注
   合成来源，个体不宣称那是自己天生的嗓音或长相。
9. **记忆筛选。** 器官输入不自动成为亲身经历：低置信转写
   （如 ASR 置信度 < 0.5）、合成来源输入、外部生成内容默认不写
   情景记忆、不进自学习训练；写入须带 provenance 并过筛选门槛。
10. **发育证据可迁移。** 声称个体因发育而变强，证据须在更换或
    冻结器官后仍成立（如同一器官下前后对照、held-out 任务复验）；
    仅由器官升级带来的分数提升记为器官账，不记为发育证据。

落地指针：器官抽象与语音闭环代码在 `model/organs/` 与
`model/run.py --voice`；器官清单（OrganManifest）字段口径与本节
第 2/4/6 条对应。
