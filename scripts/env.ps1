# Source this in PowerShell before building:
#   powershell -ExecutionPolicy Bypass -NoExit -File .\scripts\env.ps1
# or paste the $env:Path line below into your shell.
# Adds rustup's cargo and a full MinGW-w64 toolchain (WinLibs, installed with
# `winget install BrechtSanders.WinLibs.POSIX.UCRT`) to PATH. The full MinGW is
# required because the rustup self-contained MinGW lacks `as.exe`, which
# `dlltool` needs for raw-dylib import libraries (windows-sys, getrandom).
$mingw = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
$env:Path = "$env:USERPROFILE\.cargo\bin;$mingw;$env:Path"
