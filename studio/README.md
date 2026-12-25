# ADNL Studio — Phase 1 只读观察器 + Command Gateway 原型

- `observer.py`：生成 `observer.html` 六区只读快照（Project / Entity / Neural /
  Body / Simulation Monitor / Experiment Viewer），数据来自 `demo_store`、
  `phase0/results/` 与 Gate C 确认汇总（中位数改善 10.7%、CI[3.9, 25.5]、
  优于冻结 18/20、优于静止 15/20、成功 22/400、Gate C PARTIAL）。
  运行：`python3 studio/observer.py`
- `command_gateway.py`：UI 与 Core 之间的唯一通道原型——命令白名单校验、
  参数 schema 校验（必填/类型/枚举/未声明字段拒绝）、事件日志（JSONL，
  接受与拒绝都记）、只读命令与写命令分离。
- `test_studio.py`：验收测试（六区、真实数字、非法命令拒绝、合法命令记
  事件、只读不改 store）。运行：`python3 studio/test_studio.py`

## UI 只读隔离说明

观察器 UI 不持有模拟/个体真相，也没有任何写路径：`observer.build()` 只读
store 与结果文件渲染快照，不调用 `EntityStore.execute()`/`_save()`，不改
store（测试以目录哈希核验）。今后任何交互式 UI 只能经
`CommandGateway` 的只读通道（默认 `allow_write=False`）读数据，不得直接
import `EntityStore` 写、不得写 store 文件、不得自持可变真相副本；写命令
必须走单独显式构造的 `allow_write=True` 通道（编辑器/Core 侧），UI 无权
逐请求开启。所有命令尝试（接受/拒绝）都写入 JSONL 事件日志，可回放审计。
