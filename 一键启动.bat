@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion
cd /d "%~dp0"

:: ============================================================
::  ENCODING CONTRACT -- keep this block pure ASCII
::    1. This file must stay UTF-8 *without BOM*, line endings CRLF.
::    2. chcp 65001 runs on line 2, before any non-ASCII byte exists.
::       cmd decodes a batch file line by line, so every Chinese line
::       below is decoded as UTF-8 on any Windows locale -- zh-CN,
::       en-US or otherwise. Never put Chinese above the chcp line.
::    3. If this file is re-saved as ANSI/GBK or gets a BOM, the
::       Chinese will turn into mojibake and line 1 will error out.
::       .gitattributes pins *.bat to CRLF so git cannot break it.
:: ============================================================

:: 以下开始出现中文，此时代码页已经是 UTF-8
:: 确认代码页真的切到 65001；失败时用纯 ASCII 报警，避免"乱码且看不懂原因"
set "CONSOLE_CP="
for /f "tokens=2 delims=:" %%a in ('chcp') do set "CONSOLE_CP=%%a"
set "CONSOLE_CP=%CONSOLE_CP: =%"
if not "%CONSOLE_CP%"=="65001" (
  echo.
  echo  ============================================================
  echo   WARNING: console code page is [%CONSOLE_CP%], expected 65001.
  echo   Chinese text below may look garbled. Two ways to fix:
  echo     1. Run this file from Windows Terminal instead of conhost;
  echo     2. Make sure this .bat is saved as UTF-8 WITHOUT BOM.
  echo   Status tags are ASCII ^(OK / WARN / ERROR^), so you can still
  echo   tell which step failed even if the text looks wrong.
  echo  ============================================================
  echo.
)

title 花卉图像识别系统 - 一键启动

:: ============================================================
::  可调参数（一般无需修改）
:: ============================================================
set "PIP_MIRROR=https://mirrors.aliyun.com/pypi/simple/"
set "PIP_HOST=mirrors.aliyun.com"
set "PIP_FALLBACK=https://pypi.tuna.tsinghua.edu.cn/simple"
set "PIP_FALLBACK_HOST=pypi.tuna.tsinghua.edu.cn"
set "DATA_URL=https://modelscope.cn/datasets/xlw362541268/flower_photos/resolve/master/flower_photos.tgz"
set "PORT=8000"
set "MIN_MAJOR=3"
set "MIN_MINOR=10"

set "VENVPY=.venv\Scripts\python.exe"

:: 让 src\app.py 与本脚本使用同一端口
set "FLOWER_PORT=%PORT%"
set "FLOWER_HOST=127.0.0.1"
:: 统一 Python 的 stdin/stdout 为 UTF-8，避免中文日志乱码或 UnicodeEncodeError
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_NO_INPUT=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

:: ============================================================
::  参数解析
:: ============================================================
set "MODE=all"
set "OPEN_BROWSER=1"

if /i "%~1"=="/setup"     set "MODE=setup"
if /i "%~1"=="/data"      set "MODE=data"
if /i "%~1"=="/train"     set "MODE=train"
if /i "%~1"=="/serve"     set "MODE=serve"
if /i "%~1"=="/nobrowser" set "OPEN_BROWSER=0"
if /i "%~2"=="/nobrowser" set "OPEN_BROWSER=0"
if /i "%~1"=="/check"     goto :only_check
if /i "%~1"=="/?"         goto :help
if /i "%~1"=="-h"         goto :help
if /i "%~1"=="--help"     goto :help

call :banner

if /i "%MODE%"=="setup" goto :only_setup
if /i "%MODE%"=="data"  goto :only_data
if /i "%MODE%"=="train" goto :only_train
if /i "%MODE%"=="serve" goto :only_serve

:: ============================================================
::  完整流程：环境、依赖、数据、权重、启动
:: ============================================================
call :step 1 5 "检查 Python 环境"
call :check_python
if errorlevel 1 goto :fail

call :step 2 5 "准备虚拟环境"
call :ensure_venv
if errorlevel 1 goto :fail

call :step 3 5 "检查并安装依赖"
call :ensure_deps
if errorlevel 1 goto :fail

call :step 4 5 "准备数据集"
call :ensure_data
if errorlevel 1 goto :fail

call :step 5 5 "检查模型权重"
call :ensure_model
if not errorlevel 1 goto :run_server

echo.
echo   当前没有可用的模型权重，无法启动推理服务。
choice /c YN /n /m "  现在开始训练 ResNet18 吗？（CPU 约 50 分钟）(Y/N) "
if errorlevel 2 goto :fail
call :do_train
if errorlevel 1 goto :fail

:run_server
call :launch
goto :done


:: ============================================================
::  子过程
:: ============================================================

:check_python
set "PYEXE="
for %%c in (python py) do (
  if not defined PYEXE (
    %%c --version >nul 2>&1
    if not errorlevel 1 (
      if /i "%%c"=="py" (
        py -3 --version >nul 2>&1
        if not errorlevel 1 set "PYEXE=py -3"
      ) else (
        set "PYEXE=python"
      )
    )
  )
)
if not defined PYEXE (
  echo   [ERROR] 未找到 Python。请先安装 Python 3.10 或更高版本。
  echo       下载地址: https://www.python.org/downloads/
  echo       安装时请勾选 "Add Python to PATH"。
  exit /b 1
)

set "PYVER="
for /f "tokens=2" %%v in ('%PYEXE% --version 2^>^&1') do set "PYVER=%%v"
if not defined PYVER (
  echo   [ERROR] 无法读取 Python 版本 ^(%PYEXE% --version 无输出^)。
  exit /b 1
)
for /f "tokens=1,2 delims=." %%a in ("!PYVER!") do (
  set "PYMAJ=%%a"
  set "PYMIN=%%b"
)
if !PYMAJ! LSS %MIN_MAJ% (
  echo   [ERROR] Python 版本过低: !PYVER!，需要 %MIN_MAJ%.%MIN_MINOR% 或更高。
  exit /b 1
)
if !PYMAJ! EQU %MIN_MAJ% if !PYMIN! LSS %MIN_MINOR% (
  echo   [ERROR] Python 版本过低: !PYVER!，需要 %MIN_MAJ%.%MIN_MINOR% 或更高。
  exit /b 1
)
echo   [OK] Python !PYVER!  ^(%PYEXE%^)
exit /b 0


:ensure_venv
if exist "%VENVPY%" (
  "%VENVPY%" -c "import sys" >nul 2>&1
  if not errorlevel 1 (
    set "VENVVER="
    for /f "tokens=2" %%v in ('"%VENVPY%" --version 2^>^&1') do set "VENVVER=%%v"
    echo   [OK] 已存在虚拟环境 .venv  ^(Python !VENVVER!^)
    exit /b 0
  )
  echo   [WARN] 虚拟环境已损坏，正在重建...
  rmdir /s /q .venv >nul 2>&1
)

if not defined PYEXE (
  call :check_python
  if errorlevel 1 exit /b 1
)
echo   正在创建虚拟环境 .venv ...
%PYEXE% -m venv .venv
if errorlevel 1 (
  echo   [ERROR] 创建虚拟环境失败。请确认已安装 venv 模块并可以联网。
  exit /b 1
)
if not exist "%VENVPY%" (
  echo   [ERROR] 虚拟环境创建后未找到 %VENVPY%
  exit /b 1
)
echo   [OK] 虚拟环境已创建
exit /b 0


:ensure_deps
"%VENVPY%" -c "import torch, torchvision, fastapi, uvicorn, PIL, numpy, sklearn, matplotlib, tensorboard, tqdm" >nul 2>&1
if not errorlevel 1 (
  set "TORCHVER="
  for /f "delims=" %%v in ('"%VENVPY%" -c "import torch;print(torch.__version__)" 2^>nul') do set "TORCHVER=%%v"
  echo   [OK] 依赖已就绪  ^(torch !TORCHVER!^)
  exit /b 0
)

echo   首次安装依赖（torch 等约 200-300 MB），通常 5-15 分钟...
echo   镜像源: %PIP_MIRROR%
echo.

"%VENVPY%" -m pip install --upgrade pip -i %PIP_MIRROR% --trusted-host %PIP_HOST% --quiet
if errorlevel 1 echo   [WARN] pip 升级失败，继续安装依赖...

echo   正在安装，请勿关闭窗口...
"%VENVPY%" -m pip install -r requirements.txt -i %PIP_MIRROR% --trusted-host %PIP_HOST% --retries 3 --timeout 60
if errorlevel 1 (
  echo.
  echo   [WARN] 阿里云镜像失败，改用清华镜像重试...
  "%VENVPY%" -m pip install -r requirements.txt -i %PIP_FALLBACK% --trusted-host %PIP_FALLBACK_HOST% --retries 3 --timeout 60
)
if errorlevel 1 (
  echo   [ERROR] 依赖安装失败。请检查网络后手动执行:
  echo       %VENVPY% -m pip install -r requirements.txt -i %PIP_MIRROR%
  exit /b 1
)

"%VENVPY%" -c "import torch, torchvision, fastapi, uvicorn, PIL, numpy, sklearn, matplotlib, tensorboard, tqdm" >nul 2>&1
if errorlevel 1 (
  echo   [ERROR] 依赖装完仍无法导入，请查看上方报错信息。
  exit /b 1
)
set "TORCHVER="
for /f "delims=" %%v in ('"%VENVPY%" -c "import torch;print(torch.__version__)" 2^>nul') do set "TORCHVER=%%v"
echo   [OK] 依赖安装完成  ^(torch !TORCHVER!^)
exit /b 0


:ensure_data
set "NCLASS=0"
if exist "dataset\flowers" (
  for /d %%d in ("dataset\flowers\*") do set /a NCLASS+=1
)
if !NCLASS! GEQ 5 (
  set "IMGCOUNT=0"
  for /f %%n in ('dir /b /a-d "dataset\flowers\daisy" 2^>nul ^| find /c /v ""') do set "IMGCOUNT=%%n"
  if !IMGCOUNT! GTR 100 (
    echo   [OK] 数据集已存在  ^(5 个类别，daisy !IMGCOUNT! 张^)
    goto :check_manifest
  )
)

echo   未检测到数据集，开始从 ModelScope 国内镜像下载（约 218 MB）...
echo   地址: %DATA_URL%
echo.

if not exist "dataset" mkdir "dataset"
if not exist "dataset\_extract" mkdir "dataset\_extract"
set "TGZ=dataset\_extract\flower_photos.tgz"

where curl >nul 2>&1
if errorlevel 1 (
  echo   [WARN] 未找到 curl，改用 PowerShell 下载...
  powershell -NoProfile -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '%DATA_URL%' -OutFile '%TGZ%' -UseBasicParsing"
) else (
  curl -L --retry 3 --retry-delay 2 -C - --connect-timeout 20 -o "%TGZ%" "%DATA_URL%"
)
if errorlevel 1 (
  echo.
  echo   [ERROR] 数据集下载失败。可手动下载后解压到 dataset\flowers\ :
  echo       %DATA_URL%
  exit /b 1
)
if not exist "%TGZ%" (
  echo   [ERROR] 下载未生成文件: %TGZ%
  exit /b 1
)

echo.
echo   正在解压...
tar -xzf "%TGZ%" -C "dataset\_extract"
if errorlevel 1 (
  echo   [ERROR] 解压失败。请确认系统自带 tar（Windows 10 1803 及以上）。
  exit /b 1
)

if exist "dataset\_extract\flower_photos\daisy" (
  if not exist "dataset\flowers" mkdir "dataset\flowers"
  xcopy "dataset\_extract\flower_photos\*" "dataset\flowers\" /E /I /Y /Q >nul
) else (
  for /d %%d in ("dataset\_extract\*") do (
    if exist "%%d\daisy" (
      if not exist "dataset\flowers" mkdir "dataset\flowers"
      xcopy "%%d\*" "dataset\flowers\" /E /I /Y /Q >nul
    )
  )
)

if not exist "dataset\flowers\daisy" (
  echo   [ERROR] 解压后未找到类别目录，请检查压缩包内部结构。
  exit /b 1
)

del /q "%TGZ%" >nul 2>&1
rmdir /s /q "dataset\_extract" >nul 2>&1
echo   [OK] 数据集已就绪

:check_manifest
if exist "dataset\dataset_manifest.csv" (
  echo   [OK] 划分清单已存在  ^(dataset_manifest.csv^)
  exit /b 0
)
echo   正在生成划分清单（感知哈希去重，约 1-3 分钟）...
"%VENVPY%" src\prepare_data.py --raw dataset\flowers --out dataset --phash-threshold 5 --seed 42
if errorlevel 1 (
  echo   [ERROR] 生成划分清单失败。
  exit /b 1
)
echo   [OK] 划分清单已生成
exit /b 0


:ensure_model
if exist "models\best_model.pth" (
  for %%f in ("models\best_model.pth") do set "MSIZE=%%~zf"
  set /a MSIZE_MB=!MSIZE!/1048576
  echo   [OK] 已找到 best_model.pth  ^(!MSIZE_MB! MB^)
  exit /b 0
)
echo   [WARN] 未找到 models\best_model.pth
exit /b 1


:do_train
if not exist "models" mkdir "models"
echo.
echo ============================================================
echo   开始训练 ResNet18（全量微调，12 轮，lr=3e-4）
echo   本机 CPU 约 50 分钟，可随时按 Ctrl+C 中断
echo   训练日志: runs\resnet18_finetune_lr3e-4
echo ============================================================
echo.
"%VENVPY%" src\train.py --arch resnet18 --epochs 12 --lr 3e-4 --run-name resnet18_finetune_lr3e-4 --out models\best_model.pth
if errorlevel 1 (
  echo   [ERROR] 训练失败。
  exit /b 1
)
echo.
echo   [OK] 训练完成，权重已保存到 models\best_model.pth
exit /b 0


:launch
if not exist "%VENVPY%" (
  echo   [ERROR] 虚拟环境不存在，请先运行: 一键启动.bat /setup
  exit /b 1
)
if not exist "src\app.py" (
  echo   [ERROR] 未找到 src\app.py，请确认脚本位于项目根目录。
  exit /b 1
)

netstat -ano | findstr ":%PORT% " | findstr LISTENING >nul 2>&1
if not errorlevel 1 (
  echo.
  echo   [WARN] 端口 %PORT% 已被占用，可能已有服务在运行。
  echo          查看: http://127.0.0.1:%PORT%
  echo.
  choice /c YN /n /m "  仍要用该端口继续启动吗？(Y/N) "
  if errorlevel 2 exit /b 0
)

echo.
echo ============================================================
echo   服务地址: http://127.0.0.1:%PORT%
echo   接口文档: http://127.0.0.1:%PORT%/docs
echo   按 Ctrl+C 停止服务
echo ============================================================
echo.

if "%OPEN_BROWSER%"=="1" start "" /min cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:%PORT%"

"%VENVPY%" src\app.py
if errorlevel 1 (
  echo.
  echo   [ERROR] 服务异常退出，请查看上方错误信息。
  exit /b 1
)
exit /b 0


:: ============================================================
::  单任务模式
:: ============================================================
:only_check
echo.
echo   [CHECK] 以下为只读诊断，不修改任何文件
echo   ------------------------------------------------------------
echo   控制台代码页   : %CONSOLE_CP%   ^(应为 65001，否则中文可能乱码^)
echo   脚本所在目录   : %~dp0
call :check_python
if exist "%VENVPY%" (
  echo   虚拟环境       : 已存在
) else (
  echo   虚拟环境       : 未创建
)
if exist "dataset\flowers\daisy" (
  echo   数据集         : 已就位
) else (
  echo   数据集         : 未下载
)
if exist "dataset\dataset_manifest.csv" (
  echo   划分清单       : 已生成
) else (
  echo   划分清单       : 未生成
)
if exist "models\best_model.pth" (
  echo   模型权重       : 已就位
) else (
  echo   模型权重       : 缺失
)
netstat -ano | findstr ":%PORT% " | findstr LISTENING >nul 2>&1
if errorlevel 1 (echo   端口 %PORT%       : 空闲) else (echo   端口 %PORT%       : 已被占用)
where curl >nul 2>&1
if errorlevel 1 (echo   curl           : 缺失，下载将改用 PowerShell) else (echo   curl           : 可用)
where tar >nul 2>&1
if errorlevel 1 (echo   tar            : 缺失，无法解压 tgz) else (echo   tar            : 可用)
echo   ------------------------------------------------------------
goto :done

:only_setup
call :step 1 2 "检查 Python 环境"
call :check_python
if errorlevel 1 goto :fail
call :step 2 2 "准备虚拟环境与依赖"
call :ensure_venv
if errorlevel 1 goto :fail
call :ensure_deps
if errorlevel 1 goto :fail
echo.
echo   环境准备完成。运行 一键启动.bat 即可启动服务。
goto :done

:only_data
call :check_python
if errorlevel 1 goto :fail
call :ensure_venv
if errorlevel 1 goto :fail
call :ensure_deps
if errorlevel 1 goto :fail
call :ensure_data
if errorlevel 1 goto :fail
echo.
echo   数据准备完成。运行 一键启动.bat 即可启动服务。
goto :done

:only_train
call :check_python
if errorlevel 1 goto :fail
call :ensure_venv
if errorlevel 1 goto :fail
call :ensure_deps
if errorlevel 1 goto :fail
call :ensure_data
if errorlevel 1 goto :fail
call :do_train
if errorlevel 1 goto :fail
echo.
echo   运行 一键启动.bat 即可启动服务。
goto :done

:only_serve
call :ensure_model
if errorlevel 1 (
  echo.
  echo   需要先训练模型: 一键启动.bat /train
  goto :fail
)
call :launch
goto :done


:: ============================================================
::  输出与退出
:: ============================================================
:banner
echo.
echo ============================================================
echo   基于 PyTorch 的花卉图像识别与 Web 推理系统
echo   五类花卉 · ResNet18 迁移学习 · 摄像头实时识别
echo ============================================================
exit /b 0

:step
echo.
echo [%1/%2] %3
echo ------------------------------------------------------------
exit /b 0

:help
echo.
echo 用法:  一键启动.bat [选项]
echo.
echo   无参数        检查环境 ^> 装依赖 ^> 下数据 ^> 启动服务（推荐）
echo   /setup        只准备 Python 环境与依赖，不启动
echo   /data         只下载数据集并生成划分清单
echo   /train        训练模型（CPU 约 50 分钟）
echo   /serve        跳过环境检查，直接启动服务
echo   /check        只做只读诊断，逐项报告环境状态（排障用）
echo   /nobrowser    启动后不自动打开浏览器（可与其它选项组合）
echo   /?            显示本帮助
echo.
echo 环境变量: FLOWER_PORT 控制端口（默认 %PORT%）
echo 依赖镜像: 阿里云 PyPI，失败自动切换清华源
echo 数据镜像: ModelScope（国内直连，无需手动下载）
echo.
echo 中文显示: 本文件须为 UTF-8（无 BOM）。若出现乱码，请用
echo           Windows Terminal 运行，或确认文件未被另存为 ANSI。
echo.
pause >nul
exit /b 0

:done
echo.
echo 按任意键退出...
pause >nul
exit /b 0

:fail
echo.
echo ------------------------------------------------------------
echo   流程中断，请按上方提示处理后重试。
echo ------------------------------------------------------------
echo.
echo 按任意键退出...
pause >nul
exit /b 1
