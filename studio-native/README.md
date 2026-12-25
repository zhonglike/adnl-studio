# ADNL Studio 原生桌面原型（第一阶段：功能原型）

所有者定序：**先原型跑通，再可视化打磨**。本目录是第一阶段交付：
原生桌面应用（不是网页），C++20 + SDL2 + OpenGL + FreeType，黑白简约。
第二阶段（3D 场景精修 / 生图配图 / 现代化视觉）待原型验收后进行。

## 运行（Linux 已验证）
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
./build/adnl-studio                            # 直接运行（Alpha 检查点不随本仓分发）
./build/adnl-studio --selftest                 # 无头自测（真实数据）
```

## Windows（Windows 构建机）
VS2022 BuildTools 已在 Windows 构建机；还缺 SDL2/FreeType/zlib 开发库，
用 vcpkg manifest 提供：设 `VCPKG_ROOT` 后跑 `build-windows.ps1`。
**Windows exe 尚未构建验证（NOT VERIFIED）**，见 ACCEPTANCE.md。
Mac 同理用 Homebrew 装 sdl2/freetype 后 cmake 构建，未验证。

## 功能（第一阶段）
- 新建个体：名字（可输入）、神经元滑杆（1万–20万）、身体选择、大脑选择
  （原生从零 / 导入 Alpha 检查点，来源标注不冒充）
- 3D 练习场景：两关节机械臂 + 目标球实时渲染，可拖目标、右键旋转视角、滚轮缩放
- 训练开关：好奇心探索（状态新奇性）、教师低频示范（频率/强度可调，少干预）、
  自动生长、自动睡眠巩固；立即生长/睡眠按钮
- 参数：好奇心强度、教师干预频率、α、运动增益、仿真速度；进阶参数折叠
- 真实数据：神经活动热力图（隐藏层放电率）、发育曲线（每回合终距）、
  探索地图、个体档案——全部来自内嵌 SNN 引擎（src/brain.hpp，
  native/core.py 方程的 C++ 移植）+ 真实 Alpha 检查点
  （assets/alpha.adnlbin.gz，由 tools/export_checkpoint.py 从
  native/checkpoint_g3v2_20261220.npz 导出，来源：原生从头发育 seed7 谱系）
- 保存/读取个体（睡眠存档，gzip 二进制，关机=睡眠）

## 诚实边界
- 物理是解析两关节近似（零重力、阻尼与 phase0 MuJoCo 模型同参数），
  非 MuJoCo 逐位一致；自主评估实测见 ACCEPTANCE.md
- 好奇心是状态新奇性版；学习进步（learning progress）版在 native/curiosity.py，
  尚未移植进壳
- 够取未过验收门（NOT VERIFIED）；训练模式下好奇+自学习会扰动成绩，如实显示
- 速度：VM 限 2 线程约 16ms/tick（约 0.5 倍实时），所有者电脑预期更快，未验证
