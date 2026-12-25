#!/bin/zsh
# ADNL Studio Mac 版一键构建：装依赖 -> 编译 -> 组装 .app -> 自测 -> 打开
set -e
cd "$(dirname "$0")"
echo "== ADNL Studio Mac 构建 =="

# 1) 合并 Alpha 检查点分卷（拷贝时拆成两半绕过单文件上限）
mkdir -p assets
if [ ! -f assets/alpha.adnlbin.gz ]; then
  echo "合并 Alpha 检查点分卷..."
  cat assets/alpha.adnlbin.gz.part* > assets/alpha.adnlbin.gz
fi
echo "Alpha 检查点 sha256: $(shasum -a 256 assets/alpha.adnlbin.gz | cut -c1-16)..."

# 2) 依赖（Homebrew 已装；缺什么装什么）
for pkg in cmake sdl2 freetype; do
  if ! brew list --versions "$pkg" >/dev/null 2>&1; then
    echo "安装 $pkg ..."
    brew install "$pkg"
  fi
done

# 3) 编译（arm64 原生）
cmake -S . -B build-mac -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64
cmake --build build-mac -j"$(sysctl -n hw.ncpu)"

# 4) 组装 ADNL Studio.app（资源进 Resources，依赖 dylib 进 Frameworks）
APP="ADNL Studio.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/assets" "$APP/Contents/Frameworks"
cp build-mac/adnl-studio "$APP/Contents/MacOS/adnl-studio"
cp assets/alpha.adnlbin.gz "$APP/Contents/Resources/assets/"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>ADNL Studio</string>
<key>CFBundleDisplayName</key><string>ADNL Studio</string>
<key>CFBundleIdentifier</key><string>tech.zhonglike.adnl-studio</string>
<key>CFBundleVersion</key><string>0.1.0</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>CFBundleExecutable</key><string>adnl-studio</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSMinimumSystemVersion</key><string>12.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST

# 把 Homebrew dylib 拷进 Frameworks 并改引用，app 不再依赖 brew 路径
bundle_dylibs() {
  local target="$1" dep base
  otool -L "$target" | awk 'NR>1{print $1}' | grep '^/opt/homebrew/' | while read -r dep; do
    base="$(basename "$dep")"
    if [ ! -f "$APP/Contents/Frameworks/$base" ]; then
      cp "$dep" "$APP/Contents/Frameworks/$base"
      chmod u+w "$APP/Contents/Frameworks/$base"
      install_name_tool -id "@executable_path/../Frameworks/$base" "$APP/Contents/Frameworks/$base"
      bundle_dylibs "$APP/Contents/Frameworks/$base"
    fi
    install_name_tool -change "$dep" "@executable_path/../Frameworks/$base" "$target" 2>/dev/null || true
  done
}
bundle_dylibs "$APP/Contents/MacOS/adnl-studio"
codesign --force --deep --sign - "$APP" 2>/dev/null || true

# 5) 自测（真实 Alpha 数据）后打开
echo "== 自测 =="
"$APP/Contents/MacOS/adnl-studio" --selftest | tee selftest-mac.log
echo "== 构建完成，打开 ADNL Studio =="
open "$APP"
