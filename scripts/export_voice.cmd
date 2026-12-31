@echo off
rem Turn an RVC voice pack (.pth) into a voice for Hey Claude.
rem   scripts\export_voice.cmd "C:\path\to\pack.pth" "Name shown in the menu"
rem The first run sets up a separate tool folder (.export-env, about 2 GB) and takes several minutes.
setlocal
set "ROOT=%~dp0.."
set "ENV=%ROOT%\.export-env"
set "PY=%ENV%\Scripts\python.exe"
if "%~1"=="" (
  echo Usage: scripts\export_voice.cmd "C:\path\to\pack.pth" "Name shown in the menu"
  exit /b 1
)
if not exist "%PY%" (
  echo Setting up the export tools, one time only...
  "%ROOT%\.venv\Scripts\python.exe" -m uv venv --python 3.10 "%ENV%" || goto :failed
)
"%PY%" -c "import torch, onnx, onnxruntime, transformers, scipy, huggingface_hub" 2>nul
if errorlevel 1 (
  "%ROOT%\.venv\Scripts\python.exe" -m uv pip install --python "%PY%" torch --index-url https://download.pytorch.org/whl/cpu || goto :failed
  "%ROOT%\.venv\Scripts\python.exe" -m uv pip install --python "%PY%" onnx onnxruntime transformers scipy huggingface_hub numpy || goto :failed
)
if not exist "%ENV%\rvc\infer\module\models.py" (
  git clone --depth 1 https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI "%ENV%\rvc" || goto :failed
)
if not exist "%LOCALAPPDATA%\HeyClaude\voices\rvc-content.onnx" (
  echo Preparing the shared speech model, one time only...
  "%PY%" "%ROOT%\export\export_base.py" || goto :failed
)
"%PY%" "%ROOT%\export\export_voice.py" %* || goto :failed
echo.
echo Done. In the Hey Claude tray menu: Voice, then "Look for new voices", then pick it.
exit /b 0
:failed
echo.
echo The export did not finish. Nothing was changed in Hey Claude.
exit /b 1
