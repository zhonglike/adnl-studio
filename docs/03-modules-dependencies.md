# 03 功能模块与依赖关系

## 1. 模块清单与分层

依赖方向严格向下：上层可依赖下层，下层永不反向依赖。跨层调用只经公开接口。

```
L5  Studio 界面模块（八大 Studio 面板、视口、节点图、仪表盘）
L4  应用服务（项目管理、实验管理器、资产库、模板库、导入导出）
L3  领域模块（发育引擎、基因组/进化、任务/课程、感官编码、发声）
L2  模拟内核（调度器、神经内核、身体/总线、世界状态、事件日志）
L1  基础库（数学、RNG、序列化、文件/数据库、日志、插件宿主）
L0  后端适配（MuJoCo 物理、外部神经后端、渲染、Python 绑定）
```

| 模块 | 职责 | 依赖 | 首版阶段 |
|---|---|---|---|
| `adnl-base` | 数学、种子 RNG、时间、序列化、校验和、日志 | 无 | P0 |
| `adnl-data` | 项目文件、SQLite 元数据、Parquet 时序、检查点格式 | base | P0 |
| `adnl-sched` | 多速率确定性调度、事件队列、时间控制 | base | P0 |
| `adnl-neural` | 神经元/突触 SoA 存储、模型、可塑性、放电投递 | base, sched | P0 |
| `adnl-body` | 身体定义、肌肉/关节、感官运动总线、编码/解码 | base, neural(端口) | P0 |
| `adnl-world` | 世界实体、环境场、程序化生成、生态慢变量 | base, sched | P0(子集) |
| `adnl-physics-mujoco` | PhysicsBackend 的 MuJoCo 实现 | body/world 接口 | P0 |
| `adnl-develop` | 发育程序、结构可塑性、关键期、身体生长 | neural, body, world | P1 |
| `adnl-genome` | 基因组编码/解码、变异重组、种群、谱系 | develop | P1 |
| `adnl-task` | 任务、课程、内在动机信号、评估探针 | world, body, neural(调制端口) | P0(单任务)/P1 |
| `adnl-experiment` | 实验定义/运行/检查点链/对比/复现包 | data, sched | P0 |
| `adnl-sensory` | 视觉/听觉/触觉/本体/前庭传感器与编码器 | body, world | P0(本体触觉)/P1 |
| `adnl-vocal` | 声道物理模型、发音控制、听觉反馈 | sensory(听觉) | P1 |
| `adnl-plugin` | 插件宿主、C ABI、Python 插件加载、权限/配额 | base | P1(接口P0预留) |
| `adnl-python` | Python API（nanobind）、批处理脚本接口 | 全部 core 公开接口 | P0(子集) |
| `adnl-studio` | GUI 壳、八大 Studio 面板、3D 视口、节点图 | 应用服务+core 命令/快照 API | P0(最小壳)/P1 |
| `adnl-adapters` | Brian2/NEST/NEURON 离线对照、Godot/Blender 资产、SWC/NeuroML 导入导出 | data, neural 接口 | P2 |

## 2. 八大 Studio 与模块映射

| Studio | 主要模块 | 说明 |
|---|---|---|
| 3D Developmental Environment | world + physics + studio 视口 | 环境变量先行、视觉其次 |
| Neural Construction | neural + develop + studio 神经视图 | 构建与观察同屏 |
| Artificial Body | body + physics | 模板优先、通用编辑随后 |
| Sensory System | sensory + vocal | 编码层强制存在 |
| Training | task + experiment | 实验管理是地基 |
| Evolution | genome + experiment（多进程） | 适应度来自发育后评估 |
| Visualization | studio 视图层 + data（时序查询） | 只读订阅，不碰真相 |
| Model Construction | studio 统一构建框架 + 模板库 | 横贯层，非孤岛 |

## 3. 接口契约（关键四条）

### 3.1 命令/快照 API（GUI ↔ core）

- GUI 发**命令**（CreateNeuron、ConnectSynapse、SetParameter、StartTask…），core 校验后执行并记事件日志；非法命令返回结构化错误，GUI 不做乐观假成功。
- core 发**快照流**（降采样状态：位姿、放电栅格摘要、指标），GUI 只读渲染；快照可丢帧，模拟不等 GUI。
- 同一命令 API 暴露给 Python 与批处理脚本，保证图形/脚本等价（需求 S1）。

### 3.2 PhysicsBackend 接口

```
load_body(BodyDef) / load_world(WorldDef)
step(dt)                      # 固定步长推进
read_sensors() -> 原始量        # 关节/接触/IMU/相机位姿
write_actuators(激励)          # 肌肉激励或关节力矩
snapshot()/restore()           # 检查点支持
```
MuJoCo 为首实现；接口不暴露 MJCF 细节，项目真相格式独立（04）。

### 3.3 NeuralBackend 接口

自研内核是默认实现且语义基准。外部后端（Brian2/NEST/NEURON）经**进程隔离适配器**接入：输入为导出的网络定义，输出为放电/状态时序，用于离线对照验证（同一回路两边跑，比放电统计），不参与实时闭环。许可证理由见 08。

### 3.4 插件接口

| 插件点 | 语言 | 稳定性承诺 |
|---|---|---|
| 神经元模型 / 可塑性规则 | C++（C ABI）或 Python | ABI 版本号，破坏性变更升主版本 |
| 传感器 / 编码器 / 执行器 | 同上 | 同上 |
| 环境组件 / 任务 / 适应度 | Python 优先 | API 版本号 |
| 导入导出器 | Python | 同上 |
| 视图面板 | C++（ImGui） | 不承诺稳定，内部接口 |

插件元数据强制字段：名称、版本、作者、许可证、权限声明（文件/网络/外部进程）、资源需求。默认无网络权限；超配额（CPU 时间/内存）由宿主终止并记日志。

## 4. 依赖纪律

- core（L1–L3）不依赖 GUI、渲染、游戏引擎、外部神经模拟器；CI 里以"无头构建+无头测试"守门。
- 第三方库只进 L0 适配或 L1 基础（且须许可证过审，见 08 表）；每个第三方依赖登记：用途、许可证、替代方案、移除成本。
- 循环依赖零容忍；模块间通信经接口或事件，不共享可变全局状态。
- 数据格式向后兼容：检查点/项目格式带版本号，旧版可读或有迁移工具；破坏性格式变更须附迁移路径。
