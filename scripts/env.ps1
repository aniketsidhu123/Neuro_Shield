# Source this in PowerShell before building:
#   . .\scripts\env.ps1
# or start a shell with:
#   powershell -ExecutionPolicy Bypass -NoExit -File .\scripts\env.ps1
# Prefers project-local toolchains under .tools/ (keeping everything inside
# the repository folder) and falls back to user-level rustup / WinLibs installs.
$repoRoot = Split-Path -Parent $PSScriptRoot
$localTools = Join-Path $repoRoot ".tools"
$localCargoBin = Join-Path $localTools "cargo\bin"
$localMingwBin = Join-Path $localTools "mingw64\bin"

if (Test-Path $localCargoBin) {
    $env:RUSTUP_HOME = Join-Path $localTools "rustup"
    $env:CARGO_HOME = Join-Path $localTools "cargo"
    $cargoBin = $localCargoBin
} else {
    $cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
}

if (Test-Path $localMingwBin) {
    $mingw = $localMingwBin
} else {
    $mingw = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
}

$env:Path = "$cargoBin;$mingw;$env:Path"
