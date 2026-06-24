@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"
title 医学影像模型全量训练

if not exist "venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境
    pause
    exit /b 1
)

set EPOCHS=50
set BATCH=24
set TARGET_CLASS=1000
set MAX_CLASS=1300

if not exist "data\数据集" (
    echo [错误] 未找到 data\数据集 文件夹
    pause
    exit /b 1
)

if /i "%~1"=="index" goto INDEX_ONLY
if /i "%~1"=="skip-fill" goto BUILD_INDEX

echo ================================================================
echo   医学影像全量训练（ResNet + TextCNN）
echo   数据: data\数据集\  每类约 %TARGET_CLASS% 张（上限 %MAX_CLASS%）
echo   轮数: %EPOCHS% 轮（有旧模型则续训保留已学权重）
echo ================================================================
echo.

echo [1/5] 平衡数据集（补充至 %TARGET_CLASS% 张，过多裁剪至 %MAX_CLASS%）...
venv\Scripts\python.exe scripts\balance_dataset.py --target %TARGET_CLASS% --max-cap %MAX_CLASS% --fast
if errorlevel 1 (
    echo [警告] 部分类别补充未完成，将使用现有数据继续
)
echo.

:BUILD_INDEX
echo [2/5] 扫描 data\数据集 生成训练索引...
venv\Scripts\python.exe scripts\build_dataset_index.py
if errorlevel 1 (
    echo [错误] 索引生成失败
    pause
    exit /b 1
)
echo.

if exist "models\image_resnet.pth" (
    echo [3/5] 备份当前 ResNet 模型...
    copy /Y "models\image_resnet.pth" "models\image_resnet_backup.pth" >nul
    if exist "models\image_label_map.json" copy /Y "models\image_label_map.json" "models\image_label_map_backup.json" >nul
    set RESUME=--resume-from models/image_resnet.pth
    echo       将在已有权重上全量续训（保留已训练类别，新增类别自动扩展输出层）
) else (
    echo [3/5] 未找到旧模型，从零开始训练...
    set RESUME=
)
echo.

echo [4/5] ResNet 全量训练 %EPOCHS% 轮（全部类别）...
venv\Scripts\python.exe scripts\train_image_model.py ^
    --index data/image_train_index.json ^
    --epochs %EPOCHS% ^
    --batch-size %BATCH% ^
    %RESUME% ^
    --model-out models/image_resnet.pth ^
    --label-out models/image_label_map.json ^
    --set-name 全量训练 %*

if not exist "models\image_resnet.pth" (
    echo [错误] ResNet 训练未生成模型
    pause
    exit /b 1
)
echo.

echo [5/5] TextCNN 文本模型训练...
venv\Scripts\python.exe scripts\train_textcnn.py
echo.

echo ================================================================
echo [完成]
echo   ResNet: models\image_resnet.pth
echo   标签:   models\image_label_map.json
echo   备份:   models\image_resnet_backup.pth（若此前存在旧模型）
echo   TextCNN: models\textcnn_weights.pth
echo 下一步: start.bat 重启服务
echo ================================================================
pause
exit /b %ERRORLEVEL%

:INDEX_ONLY
echo 仅重建索引（不训练）...
venv\Scripts\python.exe scripts\build_dataset_index.py
pause
exit /b %ERRORLEVEL%
