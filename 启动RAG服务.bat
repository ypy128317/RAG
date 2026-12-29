@echo off
chcp 65001 >nul
title RAG 服务（8010 导入 / 8001 对话 / 9000 图片）
cd /d "%~dp0"
".venv\Scripts\python.exe" start_all.py
echo.
echo 服务已停止，按任意键关闭窗口...
pause >nul
