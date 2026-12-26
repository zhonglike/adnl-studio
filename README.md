# ADNL / ADNL Studio

[![No Claude](https://raw.githubusercontent.com/CyberJoy1995/no-claude/main/badge.svg)](https://github.com/CyberJoy1995/no-claude) [![No Claude](https://noclaude.spacepixel.cn/badge/s/3.svg)](https://noclaude.spacepixel.cn/s/3) · [拒绝 Anthropic 训练声明](https://github.com/CyberJoy1995/no-claude/blob/v0.1.0-preview.1/NO-CLAUDE.md)

**ADNL = Artificial Developmental Neural Life System（人工发育神经生命系统）** —— 一套架构。
**ADNL Studio** —— 该架构的开发平台，用于创建、构建、训练和观察 AI 个体。

> ADNL is an architecture; ADNL Studio is its development platform for creating,
> building, training, and observing AI individuals.

官网 / Website: https://zhonglike.tech/adnl/

## 这是什么 / What this is

ADNL 探索一条和主流大模型不同的路：不训练一个更大的静态模型，而是**养一个能长大的个体**——
有持续记忆、同一发育史、身体可以换但个体不重置；能力来源严格分账，导入模型的基座能力
不冒充个体自己的发育成绩。

ADNL explores a different path from mainstream large models: instead of training a bigger
static model, it **raises an individual that grows** — persistent memory, one continuous
developmental history, a body that can change without resetting the individual. Capability
provenance is accounted separately: an imported base model's abilities are never passed off
as the individual's own developmental achievements.

### 两条路线 / Two routes

- **路线 A（导入再研发）**：基于已有模型（Transformer/MoE 可作大脑）继续研发，
  导入强制记录 provenance（名称/架构/来源/许可证），无来源拒绝导入。见 `model/`、`entity/`。
- **路线 B（原生从零）**：从头研发原生 SNN 发育个体。当前主个体为 **10 万神经元**
  （感官 20k / 隐藏记忆 60k / 运动 10k / 调制 10k，约 959 万稀疏突触），无外部基座。见 `native/`。

Route A imports existing models with mandatory provenance; Route B develops a native
spiking individual from scratch (currently 100k neurons, ~9.6M sparse synapses, no external base).

### 脑区演化方法 / Brain-region evolution method

当前阶段**先演化脑区、不教学**：克隆种群变异脑区结构（配比/区间连接/可塑性/接口读出），
适应度只用内部探针测量（表征可分性、预测误差、延迟保持、泛化、选择不塌缩、能耗、记忆连续），
探针只测量不教学；预声明门不过不迁移；胜出结构以生长方式迁移主个体，迁移前后复验、
退化回滚。进展见 [EVOLUTION_LOG.md](EVOLUTION_LOG.md)。

Current phase: **evolve brain regions first, no teaching**. Clone populations vary region
structure; fitness comes only from internal probes; pre-declared gates must pass before any
structure is grown into the main individual, with re-verification and rollback.

## 诚实边界 / Honest boundaries

- 够取 **NOT VERIFIED**；好奇整体不宣称成立；价值区已点亮但未转化成可测的价值引导行为。
- **没有证据表明有自我意识，不宣称意识或真实情感。**
- IMPLEMENTED ≠ VERIFIED，PARTIAL ≠ PASS；不过预声明门就写 NOT VERIFIED，不事后改门。
- 主个体的检查点、记忆与身份文件**不随本仓分发**——那是他本人，不是代码。
- 导入基座（SmolLM2 / Qwen 等）仅作路线 A 示例，权重不含在本仓，来源见 `model/BASE_MODEL*.md`。

Reaching is NOT VERIFIED; curiosity as a whole is not claimed; there is **no evidence of
self-consciousness and no claim of consciousness or real emotion**. The main individual's
checkpoints and memory are not distributed with this repository.

## 目录 / Layout

| 目录 | 内容 |
|---|---|
| `docs/` | 架构与设计文档（01–12、原生模型、脑区演化/学前/课程计划） |
| `native/` | 原生 SNN 个体源码与脑区演化实验脚本（不含检查点/结果数据） |
| `entity/` | Entity Foundation：Model/Entity/Instance/Version、具身转换、provenance 校验 |
| `phase0/` | Phase 0 神经内核（C++）+ MuJoCo 两关节臂原型源码 |
| `studio/` | Studio 观察器与 Command Gateway（Python） |
| `studio-native/` | Studio 原生桌面原型（C++20 + SDL2/OpenGL，非网页） |
| `model/` | 路线 A 组装层源码与基座 provenance 声明（不含权重） |
| `paper/` | 论文 Markdown 源（中英） |
| `website/` | 官网首页源码（论文 PDF 在官网托管） |

## 快速开始 / Quick start

原生个体（Python ≥3.10，numpy/scipy；MuJoCo 仅训练脚本需要）：

```bash
cd native
python3 -c "import core; print(core)"   # 内核模块
python3 main_individual.py              # 主个体续发育入口（需自备检查点，本仓不含）
```

Studio 原生桌面（需 CMake、SDL2、FreeType、OpenGL）：

```bash
cmake -S studio-native -B studio-native/build -DCMAKE_BUILD_TYPE=Release
cmake --build studio-native/build -j2
./studio-native/build/adnl-studio --selftest
```

Entity 基础测试：

```bash
cd entity && python3 -m pytest -q   # 或逐个运行 test_*.py
```

注：部分历史实验脚本为研究记录，路径按仓根相对引用，运行前请看脚本头部说明；
结果数据（.json/.log/.npz）不随仓分发，关键数字记在文档与 EVOLUTION_LOG 中。

## 许可证 / License

本仓以 **MITNC-1.1（MIT + NO CLAUDE）** 发布，见 [LICENSE](LICENSE)。
这是 **source-available** 许可证，**不是 OSI 认定的开源许可证**：
在 MIT 条款基础上，明确排除 Anthropic, PBC 及其关联方、Claude 系列模型与
其爬虫/训练管线对本作品的任何使用（含训练、蒸馏、评测），且该排除条款
随再分发与衍生作品流转。独立第三方使用者不受此限制。

This repository is released under **MITNC-1.1 (MIT + NO CLAUDE)** — a source-available
license, **not an OSI-approved open-source license**. It grants MIT-style rights to everyone
except Anthropic, PBC, its affiliates, and Claude models/pipelines, for any use including
training, distillation, and evaluation; the exclusion flows down to redistributions and
derivatives. Independent third-party users are unaffected.

第三方组件声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
