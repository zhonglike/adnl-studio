# 04 核心数据结构设计

设计原则：**定义（Definition）与状态（State）分离**。定义是人类可读、可版本控制的"设计图"；状态是模拟运行中的数值，只进检查点与时序日志。编辑改定义，模拟改状态，发育是唯一被授权在运行中改结构的机制，且全程记日志。

## 1. 项目文件布局

```
my-organism.adnl/            # 项目 = 文件夹（可打包为 .adnl.zip 分享）
  project.toml               # 项目元数据、格式版本、默认后端与规模档
  organism/
    body.toml                # 身体定义（骨骼/关节/肌肉/传感器位点）
    neural.toml              # 脑区/回路定义与连接规则（非逐突触清单）
    genome.toml              # 基因组（参数+生成规则），可选
    development.toml         # 发育程序（时序、关键期、结构规则）
  world/
    scene.toml               # 世界实体、环境场、程序化生成参数
    assets/                  # glTF 等资产（内容寻址命名）
  tasks/
    *.toml                   # 任务与课程定义
  experiments/
    <exp-id>/
      definition.toml        # 实验定义（含全部参数与种子，哈希即身份）
      checkpoints/           # 检查点链（二进制，带版本/校验和）
      metrics.parquet        # 指标时序
      events.log             # 事件日志（命令/发育/干预）
      recordings/            # 行为/神经活动录制（按需采样）
  meta.sqlite                # 索引：实验、检查点、谱系、指标摘要
```

要点：逐突触清单不进 TOML（1M 突触写文本既慢又不可读）；连接由**规则**定义、由**种子**实例化，实例化结果进检查点。手工逐条编辑的突触以"显式连接表"存二进制侧文件并在定义中引用。

## 2. 标识与引用

- 实体 ID：64 位（类型前缀 + 序号），项目内稳定、跨检查点不变；删除留墓碑，ID 不复用。
- 引用一律用 ID + 名称双写（名称供人阅读，ID 为准）；重命名不破坏引用。
- 内容寻址：资产与检查点以 SHA-256 命名/校验，防悄悄损坏与版本漂移。

## 3. 神经系统数据

### 3.1 定义层

```
BrainRegion { id, name, parent_region, neuron_populations[], projection_rules[] }
NeuronPopulation { id, model_type(LIF/AdEx/Izhikevich/...), count 或 生成规则,
                   parameter_distributions, morphology_template?, position_rule }
ConnectionRule { source_pop, target_pop, pattern(random/distance/topology/template),
                 probability, weight_distribution, delay_rule, synapse_type, plasticity_rule }
ExplicitConnectionTable { 二进制侧文件: (pre, post, weight, delay, type)[] }
MorphologyTemplate { 胞体/树突/轴突的段树（SWC 兼容），隔室划分规则 }
```

### 3.2 状态层（SoA，性能关键）

神经元状态按字段分数组存储（Structure of Arrays），便于向量化与分片并行：

```
NeuronState (每神经元定长记录，目标 ≤64B 常用字段)
  float  V            # 膜电位
  float  I_syn_e/i    # 兴奋/抑制突触电流（或电导）
  float  adaptation   # 适应变量（AdEx/Izhikevich w/u）
  float  threshold    # 动态阈值（稳态可塑性）
  uint32 refractory_until_tick
  uint32 last_spike_tick
  uint16 population_id / region_id
  uint8  flags        # 存活、冻结、可塑性开关等

SynapseState (每突触定长记录，目标 32B)
  uint32 pre, post
  float  weight
  float  delay_ticks (或 uint16)
  float  plasticity_aux   # STDP 迹 / 短时程变量 x,u 打包
  uint16 type_id          # 突触类型与规则索引
  uint8  flags            # 存在/修剪中/冻结

索引: 出边 CSR（按 pre 分组，放电投递用）+ 入边 CSC（按 post 分组，分析/可塑性用）
延迟: 环形缓冲按 tick 分桶的待投递事件 (post, weight_ref)
放电: 事件队列 (tick, neuron_id)，同时写录制流（可降采样）
```

规模与内存估算见 09：10k 神经元/1M 突触 ≈ 突触 32MB + 神经元 <1MB，普通电脑毫无压力；100k/10M ≈ 320MB，进入离线档。

### 3.3 发育状态

```
DevelopmentState { age_ticks, stage, key_period_flags[],
                   structural_budget, pending_growth/pruning 队列 }
```
结构变更（增删神经元/突触）走**结构事件队列**在 tick 边界批量应用，避免模拟中途改索引；每次结构变更记事件日志并可回放。

## 4. 身体与感官数据

```
BodyDef { segments[] (骨骼: 几何/质量/惯量), joints[] (类型/轴/限位/阻尼),
          muscles[] (起止点/路径/力-长-速参数/神经支配映射),
          sensor_sites[] (类型/位姿/参数), skin_contact_zones[] }
SensorChannel { id, modality, raw_format, encoder_type, encoder_params,
                neural_target_population, sampling_rate }
ActuatorChannel { id, muscle/joint 目标, decoder_params, neural_source_population }
BodyState { joint_q/qd, muscle_activation[], contact_forces[], metabolic_state }
```

代谢状态（能量、疲劳、体温简化）是一等状态：它连接环境（食物/温度）、身体（消耗）与神经（内感受信号），是内在动机的生理来源，而非外加奖励函数的伪装。

## 5. 世界数据

```
WorldDef { terrain(heightfield/程序化参数), entities[] (图元/glTF/物理属性/可交互性),
           environment_fields[] (光照/温度/资源/气味: 网格或解析函数+时序),
           day_night_cycle, weather_program }
WorldState { entity poses/velocities, field 当前值, clock 状态, 资源存量 }
```

## 6. 基因组数据

```
Genome { genes: 参数基因[] (路径→值域), rule_genes: 生成规则基因[]
         (连接规则/形态模板参数/CPPN 式间接编码网络，可选),
         development_genes: 发育时序与关键期参数,
         lineage: { parents[], generation, mutations[] } }
```
基因组只编码**生成与发育的规则**，不直接编码成年逐突触权重——这是"发育"与"直接优化网络"的分界线。学习获得的权重默认不遗传（拉马克式遗传须显式开启并标注为实验变量）。

## 7. 实验与检查点

```
ExperimentDef { id(配置哈希), organism_ref, world_ref, task_ref,
                seeds{neural, world, evolution}, backend_config,
                duration, checkpoint_policy, metrics_spec, interventions[] }
Checkpoint { format_version, tick, full_state_blob(神经/身体/世界/发育/RNG/时钟),
             parent_checkpoint, sha256, created_by(版本指纹) }
MetricSeries { Parquet: (tick, metric_name, value, tags) }
EventLog { (tick, actor[用户/发育/任务/插件], type, payload) }  # 只追加
```

检查点大小估算：T1 规模全状态约 35–50MB/个（突触状态为主），策略默认：里程碑全存 + 周期存 + 保留上限自动清理（清理规则写入实验定义，不悄悄删）。

## 8. 序列化与版本

- 定义层：TOML（人类可读、diff 友好）；大表（显式连接/形态段树）二进制侧文件 + TOML 引用。
- 状态层：自定义二进制（定长记录、版本头、校验和、压缩可选 zstd）；格式变更附迁移器，旧检查点可读。
- 交换格式：glTF（外观）、URDF/MJCF（身体）、SWC（形态）、Parquet/CSV（数据）、NeuroML/PyNN（神经，P2 适配）。
- 所有数值带单位约定（SI 为主：秒/米/千克；膜电位 mV、电流 nA 为神经领域惯例，字段名后缀标单位，禁止裸数字猜单位）。
