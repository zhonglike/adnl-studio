# Entity Foundation 原型（GPT Step 1）

Model / Entity / Instance / Version 四对象独立 ID 与生命周期；
Entity 不是 Model 的实例——同一 Model 可创建多个状态、历史、实例
完全独立的 Entity。具身/非具身两种创建模式经 Command 校验创建
（非具身带身体、具身无身体均拒绝）；身体与接口为绑定而非固定属性。
持久化：index.json + entities/<id>/entity.json + history.jsonl。
身份连续是工程记录规则，不等于意识连续证明。

验收（test_entity.py 全过）：同模型双个体独立、两种创建模式、
命令校验、分支新身份且状态分叉、落盘重载一致。
