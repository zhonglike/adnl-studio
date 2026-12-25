# 第一阶段原型验收清单（2026-12-20）

证据：evidence/build.log、evidence/selftest.log、evidence/screenshot_stage1.png

| 项 | 状态 | 证据/说明 |
|---|---|---|
| 原生桌面应用（非网页）C++20+SDL2/OpenGL | ✅ Linux 构建运行 | build.log 构建成功；Xvfb 截图 1440×900 |
| 新建个体（名字/神经元滑杆/身体/大脑选择） | ✅ 实现 | 截图左栏；创建走 createFresh 真实建网 |
| 3D 训练场景（机械臂+目标、拖目标、旋转/缩放） | ✅ 实现 | 截图中栏；拖拽/轨道代码在 main.cpp（交互未做自动化测试） |
| 训练开关（好奇/教师频率/生长/睡眠） | ✅ 实现 | 截图右栏；教师干预计数真实（2 次） |
| 参数面板（滑杆+数值、进阶折叠） | ✅ 实现 | 截图右栏 |
| 真实数据接入（Alpha 检查点） | ✅ | 100000 神经元/9.59M 突触/tick 续接；自主评估 10 回合均值终距 0.087m、成功 5/10（selftest.log，无好奇/教师/学习） |
| 神经热力图/发育曲线/探索地图/个体档案 | ✅ 真实数据 | 截图下栏，隐藏放电率 3.6%/tick |
| 生长 +1万 / 睡眠巩固 / 存档读档往返 | ✅ 自测 | selftest：grow_ok/sleep_ok/save_load_ok 全 true，110000 神经元 |
| 速度 | ⚠️ 约 16ms/tick（VM 限 2 线程，约 0.5×实时） | selftest.log |
| Windows exe（Windows 构建） | ❌ NOT VERIFIED | 构建机有 VS2022 BuildTools+自带 cmake，缺 SDL2/FreeType/zlib 开发库；已备 vcpkg.json + build-windows.ps1，待装 vcpkg 后构建 |
| Mac 构建 | ❌ NOT VERIFIED | 代码跨平台（SDL2/OpenGL/FreeType），未实测 |
| 配图（说明图/成功案例图）+ 视觉精修 | ⏳ 第二阶段 | 帮助页已留位并标注；按所有者定序原型验收后再做 |
| 够取能力 | ❌ NOT VERIFIED（沿用既有口径） | 训练模式终距会变差（好奇+自学习扰动），界面如实显示 |

第二阶段待办：生图配图嵌入帮助/案例页（标注示意图）、3D 场景精修
（材质/阴影/轨迹）、现代化视觉打磨、Windows 打包双击运行。
