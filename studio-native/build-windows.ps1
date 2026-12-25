# ADNL Studio Windows build (a Windows build host).
# Requires: VS2022 BuildTools (present on the build host) + vcpkg for SDL2/FreeType/zlib.
# First run downloads/builds dependencies via vcpkg manifest (vcpkg.json).
$ErrorActionPreference = "Stop"
$vsCmake = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
if (-not (Test-Path $vsCmake)) { throw "VS2022 cmake not found: $vsCmake" }
if (-not $env:VCPKG_ROOT) { throw "Set VCPKG_ROOT to your vcpkg checkout first (git clone https://github.com/microsoft/vcpkg; .\vcpkg\bootstrap-vcpkg.bat)" }
& $vsCmake -S . -B build-win -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT\scripts\buildsystems\vcpkg.cmake"
& $vsCmake --build build-win --config Release -j 2
Write-Host "Built: build-win\Release\adnl-studio.exe (copy assets\ next to it)"
