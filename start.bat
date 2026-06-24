@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title AI医学影像诊断 - 启动

echo ========================================
echo   AI医学影像辅助诊断系统 - 启动
echo ========================================
echo.
echo 先停止旧进程...
call "%~dp0stop.bat"
echo.

if not exist "venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境，请先运行: py -m venv venv
    pause
    exit /b 1
)

echo [1/2] 启动 API 服务（后台，端口 8000）...
start /min "AI诊断-API" cmd /k "cd /d "%~dp0" && title AI诊断-API && venv\Scripts\python.exe -m uvicorn api.textcnn_server:app --host 127.0.0.1 --port 8000 --reload"

echo 等待 API 启动（5秒）...
timeout /t 5 /nobreak >nul

echo [2/2] 启动前端（端口 8501）...
start "AI诊断-前端" cmd /k "cd /d "%~dp0" && title AI诊断-前端 && set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false && echo.| venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true"

echo 等待前端就绪（12秒）后打开浏览器...
start "" cmd /c "timeout /t 12 /nobreak >nul && start http://127.0.0.1:8501"

echo.
echo ========================================
echo 已启动，浏览器访问: http://127.0.0.1:8501
echo 停止服务请运行 stop.bat
echo ========================================
pause
endlocal
