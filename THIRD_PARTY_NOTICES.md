# Third-Party Notices / 第三方声明

本仓源码以 MITNC-1.1 发布（见 LICENSE）。以下第三方组件不随本仓分发其代码或权重，
仅在构建/运行时由使用者自行获取，其许可证归各自权利人所有：

| 组件 | 用途 | 许可证 |
|---|---|---|
| MuJoCo | 物理仿真（Phase 0 / 原生训练脚本） | Apache-2.0 |
| SDL2 | Studio 原生桌面窗口/输入 | zlib |
| FreeType | Studio 字体渲染 | FTL / GPLv2 双许可（本项目按 FTL 使用） |
| OpenGL | Studio 渲染 | 各平台实现自有条款 |
| NumPy / SciPy | 原生个体数值计算 | BSD-3-Clause |
| SmolLM2-135M-Instruct（HuggingFaceTB） | 路线 A 导入基座示例，**权重不含在本仓** | Apache-2.0 |
| Qwen2.5-0.5B-Instruct（Qwen） | 路线 A 导入基座示例，**权重不含在本仓** | Apache-2.0 |
| faster-whisper / Piper（器官实验） | ASR/TTS 器官接口示例，模型不含在本仓 | MIT 等，见各自仓库 |

导入基座的 provenance（名称/架构/来源/许可证/revision）见 `model/BASE_MODEL.md`
与 `model/BASE_MODEL_05B.md`。基座能力不计入个体发育成绩。
