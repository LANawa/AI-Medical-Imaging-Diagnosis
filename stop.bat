@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在停止 AI 医学影像辅助诊断系统...

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8501" ^| findstr "LISTENING"') do (
    echo 结束前端进程 PID=%%a
    taskkill /F /PID %%a >nul 2>&1
)

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING"') do (
    echo 结束 API 进程 PID=%%a
    taskkill /F /PID %%a >nul 2>&1
)

echo 清理 Python 缓存...
for /d /r %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d"

echo.
echo 已全部停止。
timeout /t 2 /nobreak >nul
