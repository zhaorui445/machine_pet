@echo off
chcp 65001 >nul
rem Start the llama.cpp inference stack used by 小满 while keeping the same
rem 8766 interface the app expects. Run this once after a reboot.
setlocal
set "ROOT=E:\机器"
set "LLAMA=E:\机器\runtime\llama.cpp\bin"
set "GGUF=%ROOT%\data\petlm\runtime\gguf\qwen3-4b-tone-r75-Q8_0.gguf"

if not exist "%GGUF%" (
  echo GGUF not found: %GGUF%
  exit /b 1
)

rem llama-server needs cuBLAS next to its own DLLs; torch ships a compatible copy.
set "PATH=%ROOT%\.venv\Lib\site-packages\torch\lib;%PATH%"

start "" /b "%LLAMA%\llama-server.exe" -m "%GGUF%" --host 127.0.0.1 --port 8767 -c 2048 --parallel 1 -b 256 -ngl 999 --alias xiaoman-qwen-preview --no-webui -t 8

echo Waiting for llama-server...
set /a tries=0
:wait
timeout /t 2 >nul
set /a tries+=1
powershell -NoProfile -Command "try{(Invoke-WebRequest -Uri 'http://127.0.0.1:8767/health' -UseBasicParsing -TimeoutSec 2).StatusCode}catch{exit 1}" >nul 2>&1
if errorlevel 1 (
  if %tries% geq 40 (
    echo llama-server did not become ready.
    exit /b 1
  )
  goto wait
)

for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8766 .*LISTENING"') do (
  echo Port 8766 is already in use by PID %%p. Close it first ^(likely try_current_chat^).
  exit /b 1
)
start "" /b "%ROOT%\.venv\Scripts\python.exe" -X utf8 "%ROOT%\petlm\llama_shim.py" --port 8766 --backend proxy --upstream http://127.0.0.1:8767
echo Started: llama-server on 8767, shim on 8766.
