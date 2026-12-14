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
:: 镜像源实测（2026-12，同一条宽带下取 3 MB，单位 kB/s）：
::   腾讯云 4514 > 华为云 4060 > 清华 1922 >> 阿里云 179
:: 阿里云对这个项目的锁文件版本明显限速，pip 单线程下载会被拖到 100 KB/s 量级。
set "PIP_MIRROR=https://mirrors.cloud.tencent.com/pypi/simple"
set "PIP_FALLBACK=https://repo.huaweicloud.com/repository/pypi/simple"
if not defined DATA_URL set "DATA_URL=https://modelscope.cn/datasets/xlw362541268/flower_photos/resolve/master/flower_photos.tgz"
if not defined DATA_SHA256 set "DATA_SHA256="
if defined FLOWER_PORT set "PORT=%FLOWER_PORT%"
if not defined PORT set "PORT=8000"
if not defined BOARD_PORT set "BOARD_PORT=6006"
set "MIN_MAJOR=3"
set "MIN_MINOR=12"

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
if /i "%~1"=="/board"     goto :only_board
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
set "PYVER="

:: 1) 已有可用的 .venv 且版本达标, 直接复用, 不要求 PATH 上的 python 达标
if not exist "%VENVPY%" goto :cp_scan
"%VENVPY%" -c "import sys" >nul 2>&1
if errorlevel 1 goto :cp_scan
set "VENVVER="
for /f "tokens=2" %%v in ('"%VENVPY%" --version 2^>^&1') do set "VENVVER=%%v"
call :ver_ok "!VENVVER!"
if not errorlevel 1 goto :cp_reuse
echo   [WARN] .venv 里的 Python !VENVVER! 低于 %MIN_MAJOR%.%MIN_MINOR%, 将重建

:cp_scan
:: 2) 依次尝试带版本号的入口, 取第一个达标的
rem    这里刻意不用 for (...) 块: cmd 执行完括号块后按字符数回退文件指针,
::    遇到 UTF-8 中文会错位, 后续行被读成乱码命令。
call :try_py "py -3.13"
if defined PYEXE goto :cp_ok
call :try_py "py -3.12"
if defined PYEXE goto :cp_ok
call :try_py "py -3"
if defined PYEXE goto :cp_ok
call :try_py "python"
if defined PYEXE goto :cp_ok
call :try_py "python3"
if defined PYEXE goto :cp_ok
echo   [ERROR] 未找到 Python %MIN_MAJOR%.%MIN_MINOR% 或更高版本。
echo       Need Python 3.12+ : torch 2.15 and fastapi 0.165 have no 3.10 / 3.11 wheels.
echo       Download: https://www.python.org/downloads/
echo       Tick "Add Python to PATH", reopen the terminal, then run again.
exit /b 1

:cp_reuse
echo   [OK] Python !VENVVER!  ^(.venv 已存在, 直接复用^)
set "PYEXE=%VENVPY%"
set "PYVER=!VENVVER!"
exit /b 0

:cp_ok
echo   [OK] Python !PYVER!  ^(!PYEXE!^)
exit /b 0


:ver_ok
:: %1 = 版本串, 形如 3.13.14; 达标返回 0, 否则 1
set "VMAJ="
set "VMIN="
for /f "tokens=1,2 delims=." %%a in ("%~1") do (
  set "VMAJ=%%a"
  set "VMIN=%%b"
)
if not defined VMAJ exit /b 1
echo(!VMAJ!| findstr /r "^[0-9][0-9]*$" >nul
if errorlevel 1 exit /b 1
echo(!VMIN!| findstr /r "^[0-9][0-9]*$" >nul
if errorlevel 1 exit /b 1
if !VMAJ! LSS %MIN_MAJOR% exit /b 1
if !VMAJ! GTR %MIN_MAJOR% exit /b 0
if !VMIN! LSS %MIN_MINOR% exit /b 1
exit /b 0


:try_py
:: %1 = 候选入口, 带引号, 可含空格; 成功则设置 PYEXE / PYVER
%~1 --version >nul 2>&1
if errorlevel 1 exit /b 1
set "CANDVER="
for /f "tokens=2" %%v in ('%~1 --version 2^>^&1') do set "CANDVER=%%v"
if not defined CANDVER exit /b 1
call :ver_ok "!CANDVER!"
if errorlevel 1 exit /b 1
set "PYEXE=%~1"
set "PYVER=!CANDVER!"
exit /b 0


:ensure_venv
if not exist "%VENVPY%" goto :venv_nopy
"%VENVPY%" -c "import sys" >nul 2>&1
if errorlevel 1 goto :venv_broken
set "VENVVER="
for /f "tokens=2" %%v in ('"%VENVPY%" --version 2^>^&1') do set "VENVVER=%%v"
call :ver_ok "!VENVVER!"
if errorlevel 1 goto :venv_old
echo   [OK] 已存在虚拟环境 .venv  ^(Python !VENVVER!^)
exit /b 0

:venv_old
echo   [WARN] .venv 的 Python !VENVVER! 低于 %MIN_MAJOR%.%MIN_MINOR%, 正在重建...
goto :venv_rebuild

:venv_broken
echo   [WARN] 虚拟环境已损坏，正在重建...

:venv_rebuild
rmdir /s /q .venv >nul 2>&1
goto :venv_create

:venv_nopy
rem .venv 目录在但 python.exe 不在(上次创建中断/被拦), 直接 venv 会报 WinError 183
if not exist ".venv" goto :venv_create
echo   [WARN] .venv 目录存在但缺少 python.exe，正在清除后重建...
rmdir /s /q .venv >nul 2>&1

:venv_create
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
  call :read_torch_ver
  echo   [OK] 依赖已就绪  ^(torch !TORCHVER!^)
  exit /b 0
)

echo   首次安装依赖（torch 等约 200-300 MB），通常 5-15 分钟...
echo   镜像源: %PIP_MIRROR%
echo.

"%VENVPY%" -m pip install --upgrade pip -i %PIP_MIRROR% --quiet
if errorlevel 1 echo   [WARN] pip 升级失败，继续安装依赖...

echo   正在安装，请勿关闭窗口...
set "REQFILE=requirements.lock.txt"
if not exist "%REQFILE%" set "REQFILE=requirements.txt"
"%VENVPY%" -m pip install -r "%REQFILE%" -i %PIP_MIRROR% --retries 3 --timeout 60
if not errorlevel 1 goto :deps_ok

echo.
echo   [WARN] 主镜像失败，改用备用镜像重试...
echo          备用源: %PIP_FALLBACK%
"%VENVPY%" -m pip install -r "%REQFILE%" -i %PIP_FALLBACK% --retries 3 --timeout 60
if errorlevel 1 goto :deps_fail

:deps_ok

"%VENVPY%" -c "import torch, torchvision, fastapi, uvicorn, PIL, numpy, sklearn, matplotlib, tensorboard, tqdm" >nul 2>&1
if errorlevel 1 (
  echo   [ERROR] 依赖装完仍无法导入，请查看上方报错信息。
  exit /b 1
)
call :read_torch_ver
echo   [OK] 依赖安装完成  ^(torch !TORCHVER!^)
exit /b 0

:deps_fail
echo   [ERROR] 依赖安装失败。请检查网络后手动执行:
echo       %VENVPY% -m pip install -r "%REQFILE%" -i %PIP_MIRROR%
exit /b 1


:read_torch_ver
rem 取 torch 版本号。不能用 for /f: 命令行里同时出现两组引号时 cmd /c 会解析失败,
:: 结果总是空字符串, 所以借一个临时文件取值。
set "TORCHVER="
set "TVFILE=%TEMP%\flowernet_torchver.txt"
"%VENVPY%" -c "import torch;print(torch.__version__)" > "%TVFILE%" 2>nul
if exist "%TVFILE%" set /p TORCHVER=<"%TVFILE%"
del /q "%TVFILE%" >nul 2>&1
if not defined TORCHVER set "TORCHVER=unknown"
exit /b 0


:ensure_data
call :normalize_dataset
if not exist "dataset\flowers" goto :data_download
call :class_counts
if errorlevel 1 goto :data_download
echo   [OK] 数据集已存在  ^(!CNT_TOTAL! 张^)
goto :check_manifest

:data_download
:: 区分「没有」和「有但不完整」, 否则用户看到"未检测到数据集"会以为目录被删了。
rem 这里刻意用 goto 而不是 if(...) 括号块: 括号块后面接中文 echo 会被 cmd 错位读取。
if not exist "dataset\flowers" goto :data_msg_new
echo   数据集不完整, 各类实际张数:
echo       daisy !CNT_daisy!   dandelion !CNT_dandelion!   rose !CNT_rose!
echo       sunflower !CNT_sunflower!   tulip !CNT_tulip!   total !CNT_TOTAL!
echo   将重新下载并解压（约 218 MB）...
goto :data_msg_done

:data_msg_new
echo   未检测到数据集，开始从 ModelScope 国内镜像下载（约 218 MB）...

:data_msg_done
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
if defined DATA_SHA256 (
  certutil -hashfile "%TGZ%" SHA256 > "dataset\_extract\archive.sha256"
  set "ACTUAL_SHA256="
  for /f "skip=1 tokens=*" %%h in (dataset\_extract\archive.sha256) do if not defined ACTUAL_SHA256 set "ACTUAL_SHA256=%%h"
  set "ACTUAL_SHA256=!ACTUAL_SHA256: =!"
  if /i not "!ACTUAL_SHA256!"=="%DATA_SHA256%" (
    echo   [ERROR] 数据包 SHA-256 校验失败。
    echo       期望: %DATA_SHA256%
    echo       实际: !ACTUAL_SHA256!
    exit /b 1
  )
  echo   [OK] 数据包 SHA-256 校验通过
)

"%VENVPY%" src\verify_archive.py "%TGZ%"
if errorlevel 1 (
  echo   [ERROR] 压缩包安全检查失败，未执行解压。
  exit /b 1
)
echo   正在解压...
tar -xzf "%TGZ%" -C "dataset\_extract"
if errorlevel 1 (
  echo   [ERROR] 解压失败。请确认系统自带 tar（Windows 10 1803 及以上）。
  exit /b 1
)

call :extract_dataset
call :class_counts
if not errorlevel 1 goto :data_ready

:: 拷完之后逐类点数, 不全就清空重来一次, 避免半成品被当成完整数据集
echo   [WARN] extracted classes incomplete, clearing and re-extracting once...
rmdir /s /q "dataset\flowers" >nul 2>&1
call :extract_dataset
call :class_counts
if errorlevel 1 goto :data_incomplete
goto :data_ready

:data_incomplete
echo   [ERROR] 数据集不完整, 各类实际张数如下:
echo       daisy !CNT_daisy!   dandelion !CNT_dandelion!   rose !CNT_rose!
echo       sunflower !CNT_sunflower!   tulip !CNT_tulip!   total !CNT_TOTAL!
echo       请删除 dataset\flowers 后重跑, 或手动下载解压:
echo       %DATA_URL%
exit /b 1

:data_ready
del /q "%TGZ%" >nul 2>&1
rmdir /s /q "dataset\_extract" >nul 2>&1
echo   [OK] 数据集已就绪  ^(!CNT_TOTAL! 张^)
set "DATA_VERIFY_DEEP=1"
rem 必须显式跳过去: 这里直接往下会掉进 :class_counts 的 exit /b, 提前返回调用方,
:: 结果新解压的数据集没有划分清单, 后面训练/校验就报 manifest 缺失。
goto :check_manifest


:normalize_dataset
rem ModelScope 那个压缩包里是 daisy dandelion roses sunflowers tulips, 后三个是复数;
rem 项目代码与清单用的是单数 rose sunflower tulip, 这里统一改名, 否则逐类点数会把
rem 后三类算成 0 张, 误判成"数据集不完整"又去重下一遍 218 MB。
if not exist "dataset\flowers" exit /b 0
if exist "dataset\flowers\roses" if not exist "dataset\flowers\rose" move "dataset\flowers\roses" "dataset\flowers\rose" >nul 2>&1
if exist "dataset\flowers\sunflowers" if not exist "dataset\flowers\sunflower" move "dataset\flowers\sunflowers" "dataset\flowers\sunflower" >nul 2>&1
if exist "dataset\flowers\tulips" if not exist "dataset\flowers\tulip" move "dataset\flowers\tulips" "dataset\flowers\tulip" >nul 2>&1
rem 单复数目录同时存在的半成品: 把复数的图片并进单数, 再删掉复数目录
if exist "dataset\flowers\roses" call :merge_class rose roses
if exist "dataset\flowers\sunflowers" call :merge_class sunflower sunflowers
if exist "dataset\flowers\tulips" call :merge_class tulip tulips
exit /b 0

:merge_class
rem %1 单数(保留)  %2 复数(并入后删除)
echo   [WARN] 发现重复的类别目录 dataset\flowers\%2, 正在并入 %1 ...
xcopy "dataset\flowers\%2\*" "dataset\flowers\%1\" /E /I /Y /Q >nul
rmdir /s /q "dataset\flowers\%2" >nul 2>&1
exit /b 0


:class_counts
:: 统计 dataset\flowers 下五类图片数; 任一类别少于 100 张或总数不足 3600 返回 1
call :normalize_dataset
set "CNT_daisy=0"
set "CNT_dandelion=0"
set "CNT_rose=0"
set "CNT_sunflower=0"
set "CNT_tulip=0"
set "CNT_TOTAL=0"
if not exist "dataset\flowers" exit /b 1
:: 用纯 cmd 内建命令点数, 不依赖 find.exe (PATH 里若混入 Git 的 find 会解析失败)
for %%c in (daisy dandelion rose sunflower tulip) do (
  set "CNT_%%c=0"
  for /f %%n in ('dir /b /a-d "dataset\flowers\%%c" 2^>nul') do set /a CNT_%%c+=1
)
set "CNT_BAD=0"
for %%c in (daisy dandelion rose sunflower tulip) do (
  if !CNT_%%c! LSS 100 set "CNT_BAD=1"
  set /a CNT_TOTAL+=!CNT_%%c!
)
if !CNT_TOTAL! LSS 3600 set "CNT_BAD=1"
if "!CNT_BAD!"=="1" exit /b 1
exit /b 0


:extract_dataset
:: 把解压结果摊平到 dataset\flowers\<class>\*.jpg
if exist "dataset\_extract\flower_photos\daisy" goto :extract_top
for /d %%d in ("dataset\_extract\*") do (
  if exist "%%d\daisy" (
    if not exist "dataset\flowers" mkdir "dataset\flowers"
    xcopy "%%d\*" "dataset\flowers\" /E /I /Y /Q >nul
    exit /b 0
  )
)
exit /b 1

:extract_top
if not exist "dataset\flowers" mkdir "dataset\flowers"
xcopy "dataset\_extract\flower_photos\*" "dataset\flowers\" /E /I /Y /Q >nul
exit /b 0

:check_manifest
rem 图片树不完整时绝不重生成清单: 否则会拿残缺数据集产出一份"看起来正常"的清单
call :class_counts
if errorlevel 1 goto :manifest_incomplete
set "VERIFY_ARGS="
if "%DATA_VERIFY_DEEP%"=="1" set "VERIFY_ARGS=--deep"
if exist "dataset\dataset_manifest.csv" (
  "%VENVPY%" src\verify_data.py --data dataset %VERIFY_ARGS%
  if not errorlevel 1 (
    echo   [OK] 划分清单与图片一致  ^(dataset_manifest.csv^)
    exit /b 0
  )
  echo   [WARN] 现有清单与图片不一致，正在重新生成...
)

echo   正在生成划分清单（感知哈希去重，约 1-3 分钟）...
"%VENVPY%" src\prepare_data.py --raw dataset\flowers --out dataset --phash-threshold 5 --seed 42
if errorlevel 1 (
  echo   [ERROR] 生成划分清单失败。
  exit /b 1
)
"%VENVPY%" src\verify_data.py --data dataset --deep
if errorlevel 1 (
  echo   [ERROR] 新生成的数据清单未通过完整性校验。
  exit /b 1
)
echo   [OK] 划分清单已生成并通过深度校验
exit /b 0

:manifest_incomplete
echo   [ERROR] dataset\flowers 下的图片不完整, 不能重新生成划分清单:
echo       daisy !CNT_daisy!   dandelion !CNT_dandelion!   rose !CNT_rose!
echo       sunflower !CNT_sunflower!   tulip !CNT_tulip!   total !CNT_TOTAL!
echo       请删除 dataset\flowers 后重跑一键启动, 让脚本重新下载解压。
exit /b 1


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
set "DATA_VERIFY_DEEP=1"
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


:only_board
echo.
echo   [BOARD] TensorBoard 训练过程可视化
echo   ------------------------------------------------------------
if not exist "%VENVPY%" (
  echo   [ERROR] 虚拟环境不存在，请先运行: 一键启动.bat /setup
  goto :fail
)
"%VENVPY%" -c "import tensorboard" >nul 2>&1
if errorlevel 1 (
  echo   [WARN] 未检测到 tensorboard，正在安装依赖...
  call :ensure_deps
  if errorlevel 1 goto :fail
)

set "EVCOUNT=0"
rem 不用 dir ^| find /c : PATH 里若混入 Git 的 find.exe 会解析失败, 这里纯 cmd 内建点数
if exist "runs" for /f "delims=" %%f in ('dir /b /s "runs\events.out.tfevents.*" 2^>nul') do set /a EVCOUNT+=1
if !EVCOUNT! EQU 0 (
  echo   [WARN] runs\ 下没有事件文件，打开后曲线会是空的。
  echo          先训练一次: 一键启动.bat /train
  echo.
  choice /c YN /n /m "  仍然启动 TensorBoard 吗？(Y/N) "
  if errorlevel 2 goto :done
) else (
  echo   [OK] 找到 !EVCOUNT! 个事件文件
)

netstat -ano | findstr ":%BOARD_PORT% " | findstr LISTENING >nul 2>&1
if not errorlevel 1 (
  echo.
  echo   [WARN] 端口 %BOARD_PORT% 已被占用，可能已有一个 TensorBoard 在运行。
  echo          查看: http://127.0.0.1:%BOARD_PORT%
  echo.
  choice /c YN /n /m "  仍要再启动一个吗？(Y/N) "
  if errorlevel 2 goto :done
)

echo.
echo ============================================================
echo   TensorBoard 地址: http://127.0.0.1:%BOARD_PORT%
echo   日志目录: %~dp0runs
echo   三个实验按颜色分组；F1/val_macro 即选模依据
echo   按 Ctrl+C 停止
echo ============================================================
echo.

if "%OPEN_BROWSER%"=="1" start "" /min cmd /c "timeout /t 5 /nobreak >nul & start http://127.0.0.1:%BOARD_PORT%"

"%VENVPY%" -m tensorboard.main --logdir "%~dp0runs" --host 127.0.0.1 --port %BOARD_PORT%
if errorlevel 1 (
  echo.
  echo   [ERROR] TensorBoard 异常退出，请查看上方报错。
  exit /b 1
)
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
echo   /board        启动 TensorBoard 查看训练曲线（默认 6006 端口）
echo   /check        只做只读诊断，逐项报告环境状态（排障用）
echo   /nobrowser    启动后不自动打开浏览器（可与其它选项组合）
echo   /?            显示本帮助
echo.
echo 环境变量: FLOWER_PORT 控制端口（默认 %PORT%）
echo           BOARD_PORT 控制 TensorBoard 端口（默认 %BOARD_PORT%）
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
