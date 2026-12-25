# Base Model 0.5B — Provenance & License

ADNL 个体 Alpha 的 0.5B 升级基座 (路线 A: 导入已有开源模型继续研发)。
旧基座 SmolLM2-135M-Instruct 的记录见 `BASE_MODEL.md`, 两者分开记账。

- **Base model**: `Qwen/Qwen2.5-0.5B-Instruct` (0.49B 参数, 非嵌入 0.36B,
  Qwen2 架构, 24 层, GQA 14/2, tied embeddings, 上下文 32,768;
  `Qwen/Qwen2.5-0.5B` 的 instruction-tuned 版)
- **Source URL**: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- **API record**: https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct
- **License file**: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE
- **Paper**: arXiv:2407.10671 (HF tags `arxiv:2407.10671`)
- **Revision (sha at verification/download)**: `7ae557604adf67be50417f59c2c2f167def9a775`
- **License**: **Apache-2.0**
- **Verified**: 2026-12-18 (Asia/Shanghai) via HF API + raw README + 随仓 LICENSE
  - HF API `cardData.license` = `apache-2.0`,
    `cardData.license_link` 指向仓内 LICENSE, `cardData.base_model` =
    `Qwen/Qwen2.5-0.5B`, tags 含 `license:apache-2.0`、
    `base_model:finetune:Qwen/Qwen2.5-0.5B`, `gated: false`, `private: false`
  - README frontmatter: `license: apache-2.0`, `base_model: Qwen/Qwen2.5-0.5B`,
    `library_name: transformers`
  - 下载的 `base05/LICENSE` 为 Apache License Version 2.0 全文

## Honest attribution （诚实归属声明）

This ADNL individual ("Alpha") on the 0.5B line is **not** trained from scratch
and is **not** a native ADNL/SNN developmental model. Its language capability
comes from the open-source Qwen2.5-0.5B-Instruct base above (Apache-2.0,
by the Qwen team / Alibaba Cloud). The ADNL-side increment is only: individual
identity and bookkeeping, the layered memory system, a small self-built
ADNL/identity dataset, and LoRA retraining (including the self-learning loop in
`self_learn.py`) on top of the frozen base.

能力来源分开记账：基座预训练/指令微调得来的语言与知识能力属基座能力，
不是 ADNL 原生能力，也不是个体的亲身经历；ADNL 增量（身份、分层记忆、
再训练）单独记账。基座永不表述为自研或原生开发。不宣称意识、感知或
真实情感 (no claim of consciousness, sentience, or emotion is made)。

Apache-2.0 obligations when redistributing: include the license text and
copyright/attribution notices, state changes made (LoRA fine-tune + merge),
and do not use the licensor's trademarks to endorse the derivative.

## Downloaded files (2026-12-18, `base05/`)

经 `model/.venv` 的 huggingface_hub `snapshot_download` 按上列 revision 下载
(safetensors + tokenizer + config + LICENSE/README):

- `base05/` total 954 MB (含 `.cache/huggingface` 下载元数据)
- `base05/model.safetensors` 988,097,824 bytes (942.3 MiB, bf16),
  sha256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`
- `base05/config.json` 659 bytes, sha256 prefix `18e18afcaccafade`
  (Qwen2ForCausalLM, hidden 896, 24 layers, vocab 151936, eos 151645)
- `base05/tokenizer.json` 7,031,645 bytes, sha256 prefix `c0382117ea329cdf`
- 其余: `generation_config.json` 242 B, `tokenizer_config.json` 7,305 B,
  `vocab.json` 2,776,833 B, `merges.txt` 1,671,839 B,
  `LICENSE` 11,343 B, `README.md` 4,917 B
  (该仓无 `special_tokens_map.json`)

## Self-learning loop （自学习闭环）

`self_learn.py`: 分层记忆中 provenance 为 experience/user 的新条目积累到
阈值 (默认 8) 触发一轮增量 LoRA (base_knowledge/training 不进训练),
候选经 `eval.py` 问题组防退化评测 (候选分 >= 当前分) 才提升为 `merged05/`,
否则回滚。状态 `self_learn_state.json`, 日志 `self_learn_log.json`,
样本 `data/self_learn_roundN.jsonl`。

```bash
cd model
.venv/bin/python self_learn.py --seed-demo --dry-run  # 种 8 条演示经验 + 预览
.venv/bin/python self_learn.py                        # 达阈值真跑一轮 (CPU)
.venv/bin/python test_self_learn.py                   # 无权重验收
```
