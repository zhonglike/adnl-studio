# ADNL Studio Mac 版

## 怎么用
双击 `build-mac.command`。它会自动：合并 Alpha 检查点分卷 → 用 Homebrew 装缺的依赖（cmake/sdl2/freetype）→ 编译 arm64 原生版 → 组装 `ADNL Studio.app` → 跑自测 → 打开应用。
之后直接双击 `ADNL Studio.app` 就行，不用再构建。

双击没反应时：右键 `build-mac.command` → 打开；或在终端里粘贴：
`cd ~/adnl-studio && chmod +x build-mac.command && ./build-mac.command`

## 这是什么
原生桌面应用（C++20 + SDL2/OpenGL），不是网页。内嵌真实 Alpha 检查点
（10 万神经元 / 959 万突触，原生从头发育 seed7 谱系，来源在界面标注）。
新建个体、3D 机械臂练习场景、好奇心/教师/生长/睡眠开关、神经热力图、
发育曲线、探索地图、保存读取个体（存档在 ~/Library/Application Support/ADNL Studio/）。

## 诚实边界
- 第一阶段功能原型，第二阶段视觉打磨（配图/3D 精修）未做。
- 好奇心是状态新奇性版，学习进步版未移植进壳；够取 NOT VERIFIED。
- Mac 版 2026-12-25 适配（.app 资源路径、Retina、存档路径、PingFang 字体），
  构建脚本在所有者 Mac 上首次运行即为实测；自测结果在 selftest-mac.log。
