@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo 请先按 README.md 创建 Python 环境并恢复模型归档。
  pause
  exit /b 1
)
start "小满对话模型" ".venv\Scripts\pythonw.exe" -X utf8 "virtual_pet\desktop.pyw" --candidate
