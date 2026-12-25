# 10 关键词覆盖表

所有者关键词清单逐项落点。阶段：P0 最小闭环 / P1 首个可用版 / P2 增强 / R 长期研究。边界详见 09。

## Core Concept
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Artificial Developmental Environment | 世界+发育引擎（01 §3.1） | P1 |
| Developmental AI Workbench | 产品定义（01 §1） | P0 起 |
| Neural Life Simulation | 神经内核+身体+代谢（02 §3） | P0 |
| Embodied Intelligence / Autonomous Agent | 闭环纪律（05 §1） | P0 |
| Artificial Organism Construction | 统一构建（01 §3.8） | P1 |
| Lifelong Learning | 在线学习+巩固+发育分账（06 §1） | P1/P2 |
| Developmental Simulation Framework | adnl-core（02） | P0 |

## 3D World
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Procedural Generation / Environment Editor / Terrain | 世界模块、视口编辑 | P1（图元/高度场）P2（程序化生态） |
| Ecosystem / Weather-Climate / Day-Night | 环境场状态变量优先于视觉 | P1 状态 / P2 视觉 |
| Physics / Rigid-Body / Collision | MuJoCo 后端 | P0 |
| Soft-Body / Fluid | 近似子集，标注保真度 | P2 |
| Object/Material Editor / Scene Graph / Spatial Navigation | 统一构建框架 | P1 |
| World State Visualization | 环境场叠加视图 | P1 |

## Neural
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Biological Neuron Modeling / SNN | L1 模型分级（02 §3.2） | P0 LIF / P2 AdEx 等 |
| Morphology / Dendritic / Axonal | 段树编辑、SWC、L2 两隔室 | P1 编辑 / P2 非线性 |
| Synaptic Plasticity | STDP/短时程/稳态/三因子 | P0 STDP / P2 其余 |
| Circuit Construction / Topology Editor / Brain Region | 神经构建 Studio | P0 规则连接 / P1 图形 |
| Activity / Membrane Potential / Action Potential Visualization | 栅格/曲线/传播视图（视图≠模拟） | P0/P1 |
| Signal Propagation / Connectome | 投递延迟建模、连接组视图 | P0 / P2 |
| Neural Development / Synaptogenesis / Pruning | 发育引擎 | P2 |
| Homeostatic Plasticity | 可塑性规则库 | P2 |

## Body
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Virtual Embodiment / Digital Morphology | 身体定义（04 §4） | P0 模板 / P1 编辑 |
| Procedural Body | 参数化模板+基因组形态 | P1/P2 |
| Articulated Skeletons / Joint / Actuator | MuJoCo 关节体 | P0 |
| Musculoskeletal | 肌肉子集，参考 MyoSuite | P0 子集 / P1 扩展 |
| Tactile / Proprioceptive / Vestibular | 传感器+编码层 | P0 本体触觉 / P1 阵列前庭 |
| Visual / Auditory Sensor / Sensorimotor Integration | 感官 Studio+总线 | P1 / P0 总线 |

## Sensory / Vocal
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Artificial Visual / Auditory | 低清相机+前端、双耳+滤波组 | P1 |
| Active Perception / Visual Attention | 眼动关节、显著性简化 | P1 眼动 / P2 注意 |
| Sound Localization / Auditory Scene | 双耳定位、多声源混合 | P1 / P2 |
| Vocal Tract / Articulatory Speech Synthesis | 声道波导（Pink Trombone 参考） | P2 |
| Speech Motor Control / Auditory Feedback / Sensorimotor Learning | 发声闭环（05 §5） | P2 |
| Language Grounding | 任务与交流实验 | R |

## Training
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Developmental Pipeline / Curriculum / Milestones | 课程与里程碑（06 §3） | P1 |
| Self-Supervised / Intrinsic Motivation / Curiosity | 内在动机信号库 | P1 |
| RL | 调制通道三因子规则；梯度法仅对照 | P1/P2 |
| Continual / Online Learning / Plasticity / Skill Acquisition | 在线学习分账（06 §1） | P0/P1 |
| Behavioral Adaptation / Memory Consolidation | 巩固简化模型 | P2 |
| Scenario Editor / Experiment Management / Reproducible / Checkpointing / Metrics / Behavioral Evaluation | 实验管理地基（06 §4） | P0 |

## Genetic / Evolution
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Digital Genome / Heredity / Genetic Encoding | 基因组=生成/发育规则（04 §6） | P2（Phase 3） |
| Recombination / Mutation / Population / Multigenerational | 进化循环+谱系 | Phase 3 |
| Neural Architecture / Morphological Evolution | 间接编码（CPPN 思想） | Phase 3 |
| Epigenetic / Parental Influence | 显式变量通道 | R |
| Social Learning / Cultural Transmission / Species Differentiation | 多智能体实验 | R |

## Visualization
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Real-Time 3D / Neural Activity Viewer | 实时观察（06 §5.1） | P0/P1 |
| Neuron/Synapse Inspection / Circuit Debugger | 检查器+信号链诊断（06 §5.2） | P1 |
| Brain Region Explorer / Connectome Graph | 脑区浏览器/连接矩阵 | P1/P2 |
| Sensor Data / Behavioral Observation / Dashboard | 感官视图+仪表盘 | P1 |
| Memory Inspection | 权重/状态检查 | P1 |
| Causal Analysis | 扰动实验报告；自动发现为 R | P1/R |
| Timeline / Replay / Recording / Comparison | 回放与对比（06 §5.3） | P0 回放 / P1 对比 |

## Architecture
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Modular / Plugin / Extensible Backend | 分层+插件宿主（03） | 接口 P0 / 插件 P1 |
| GPU Acceleration / CPU Fallback | CPU 基线，GPU 可选加速 | P2 评估 |
| Distributed | 接口预留，多进程先行 | R |
| Time Control / Deterministic Replay | 调度器（05 §2/§6） | P0 |
| Serialization / Import-Export / Open Formats | 04 §8 | P0/P2 |
| Python Integration / C++ Core | nanobind + C++20 | P0 |
| Linux-First / Hardware-Aware Scheduling | 跨平台、规模档预警 | P0 |

## Model / Asset
| 关键词 | 落点 | 阶段 |
|---|---|---|
| Procedural / Parametric Modeling | 模板与参数生成 | P1 |
| Visual Node Editor | 规则/流程节点图（标注≠模拟） | P1 |
| Neural Graph Editor / Biological Structure Editor | 神经构建视图 | P1 |
| 3D Asset Library / Reusable Components / Templates | 模板库 | P1 |
| Custom Sensor/Neuron/Synapse/Environment Builder | 插件点（03 §3.4） | P1 |

## Research Priorities
| 关键词 | 落点 |
|---|---|
| Scientific Validity / Biological Plausibility | 保真度分级+对照验证（09 §2/§3） |
| Modular Experimentation / Quantitative Evaluation | 实验管理+指标体系（06 §4） |
| Reproducibility / Data Provenance | 复现包+事件日志（04 §7） |
| Interpretability | 信号链诊断+扰动分析（06 §5） |
| Resource Efficiency / Stability | 规模分级+配额（09 §1） |
| Safety / Containment | 插件权限、沙箱、宣称纪律（09 §4） |
