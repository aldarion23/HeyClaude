# Builds dist\HeyClaude (the program folder) and dist\HeyClaude-Setup-<version>.exe (the installer).
#   powershell -ExecutionPolicy Bypass -File packaging\build.ps1 [-SkipInstaller]
# Needs .build-env (see README, "Building the installer") and Inno Setup 6.
param([switch]$SkipInstaller)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$python = Join-Path $root ".build-env\Scripts\python.exe"

& $python packaging\make_icon.py
& $python -m PyInstaller packaging\heyclaude.spec --noconfirm --distpath dist --workpath build --log-level WARN
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

# The built program checks itself: every part must load and work.
$report = Join-Path $env:TEMP "heyclaude-selftest.json"
Remove-Item $report -ErrorAction SilentlyContinue
$check = Start-Process (Join-Path $root "dist\HeyClaude\HeyClaude.exe") -ArgumentList "--selftest", "`"$report`"" -Wait -PassThru
if ($check.ExitCode -ne 0) { if (Test-Path $report) { Get-Content $report }; throw "the built program failed its self-check" }
"self-check passed"

if ($SkipInstaller) { return }
$compiler = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
              "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $compiler) { throw "Inno Setup 6 is not installed (winget install JRSoftware.InnoSetup)" }
$version = (Select-String -Path pyproject.toml -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
& $compiler "/DAppVersion=$version" /Qp packaging\heyclaude.iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Get-ChildItem dist\HeyClaude-Setup-*.exe | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB) } }
