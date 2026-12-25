# Base Model — Provenance & License

- **Base model**: `HuggingFaceTB/SmolLM2-135M-Instruct` (135M parameters, Llama architecture, instruct/SFT+DPO variant of SmolLM2-135M)
- **Source URL**: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
- **API record**: https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct
- **Paper**: https://arxiv.org/abs/2502.02737 (as cited in the model README)
- **Revision (sha at verification)**: `12fd25f77366fa6b3b4b768ec3050bf629380bac`
- **License**: **Apache-2.0**
- **Verified**: 2026-12-18 (Asia/Shanghai) via HF API + raw README
  - HF API `cardData.license` = `apache-2.0`, tags include `license:apache-2.0`, `gated: false`
  - README frontmatter: `license: apache-2.0`, `base_model: HuggingFaceTB/SmolLM2-135M`

## Honest attribution

This ADNL individual ("Alpha") is **not** trained from scratch and is **not** a native
ADNL/SNN developmental model. Its language capability comes from the open-source
SmolLM2-135M-Instruct base above (Apache-2.0). The ADNL-side increment in this
directory is only: a small self-built ADNL/identity dataset, LoRA retraining on top
of the frozen base, and the surrounding Entity/memory bookkeeping. Base capability
and ADNL increment must be accounted separately (能力来源分开记账); the base must
never be presented as self-developed or natively developed. No claim of
consciousness, sentience, or emotion is made.

Apache-2.0 obligations when redistributing: include the license text and copyright/
attribution notices, state changes made (LoRA fine-tune + merge), and do not use
the licensor's trademarks to endorse the derivative.

## Downloaded files (2026-12-18)

- `base/` total 260 MB; `base/model.safetensors` 257 MB,
  sha256 `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`
- `base/config.json` sha256 prefix `8eb740e8bbe4cff9`,
  `base/tokenizer.json` sha256 prefix `9ca9acddb6525a19`
- LoRA adapter `adapter/adapter_model.safetensors` 9.4 MB, sha256 prefix `097f89c7b2fc633a`
- Merged `merged/model.safetensors` 257 MB (bf16), sha256 prefix `78bb30ed7aabfe90`
