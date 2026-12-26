@echo off
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
setlocal EnableDelayedExpansion

pushd "%~dp0"
title 激光雷达来料精度验收工具

echo ================================================================
echo   激光雷达来料精度验收工具 - 一键启动器
echo ================================================================
echo.

REM 1. 若本地独立虚拟环境 .venv 已就绪，直接秒开
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" --version >nul 2>&1
    if not errorlevel 1 (
        echo [OK] 检测到已配置好的本地环境 .venv，正在启动...
        ".venv\Scripts\python.exe" "run.py" %*
        set "RC=!ERRORLEVEL!"
        goto :finish
    )
)

REM 2. 首次运行：优先寻找稳定版 Python 3.10~3.13（避开测试版 3.15 或过旧版本）
set "BASE_PY="

for %%V in (3.12 3.11 3.13 3.10 3.9) do call :try_py_launcher %%V

if not defined BASE_PY call :try_exe "%USERPROFILE%\MiniConda3\envs\py312_o3d\python.exe"
if not defined BASE_PY call :try_exe "%USERPROFILE%\miniconda3\python.exe"
if not defined BASE_PY call :try_exe "%USERPROFILE%\MiniConda3\python.exe"
if not defined BASE_PY call :try_exe "%USERPROFILE%\anaconda3\python.exe"
if not defined BASE_PY call :try_exe "C:\ProgramData\miniconda3\python.exe"
if not defined BASE_PY call :try_exe "C:\ProgramData\anaconda3\python.exe"
if not defined BASE_PY call :try_path_python stable
if not defined BASE_PY call :try_path_python any

if not defined BASE_PY goto :no_python

echo [首次初始化] 已找到稳定版 Python：!BASE_PY!
echo [首次初始化] 正在创建独立运行环境 .venv（不会影响您电脑上的其他 Python）...
"!BASE_PY!" -m venv ".venv"
if errorlevel 1 (
    echo [警告] 创建 .venv 失败，将直接使用当前 Python 启动...
    "!BASE_PY!" "run.py" %*
    set "RC=!ERRORLEVEL!"
    goto :finish
)

echo [首次初始化] 环境已创建，正在自动检查并安装依赖（numpy / scipy / matplotlib）...
".venv\Scripts\python.exe" "run.py" %*
set "RC=!ERRORLEVEL!"
goto :finish

:try_py_launcher
if defined BASE_PY exit /b 0
py -%1 -c "import sys" >nul 2>&1
if errorlevel 1 exit /b 0
for /f "delims=" %%P in ('py -%1 -c "import sys; print(sys.executable)"') do set "BASE_PY=%%P"
exit /b 0

:try_exe
if defined BASE_PY exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import sys; v=sys.version_info; raise SystemExit(0 if v[0]==3 and 9<=v[1]<=14 else 1)" >nul 2>&1
if errorlevel 1 exit /b 0
set "BASE_PY=%~1"
exit /b 0

:try_path_python
if defined BASE_PY exit /b 0
if not "%~1"=="stable" goto :try_path_any
python -c "import sys; v=sys.version_info; raise SystemExit(0 if v[0]==3 and 9<=v[1]<=14 else 1)" >nul 2>&1
if errorlevel 1 exit /b 0
for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)"') do set "BASE_PY=%%P"
exit /b 0

:try_path_any
python -c "import sys; v=sys.version_info; raise SystemExit(0 if v[0]==3 and v[1]>=9 else 1)" >nul 2>&1
if errorlevel 1 exit /b 0
for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)"') do set "BASE_PY=%%P"
exit /b 0

:no_python
echo [提示] 本机尚未检测到可用的 Python 3.9~3.13 环境。
where winget >nul 2>&1
if not errorlevel 1 (
    echo 正在尝试通过 Windows 官方 winget 自动为您安装 Python 3.12...
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    echo.
    echo 如果刚刚完成安装，请重新双击【一键启动.bat】即可自动继续！
) else (
    echo 请前往 https://www.python.org/downloads/ 下载安装 Python 3.12（勾选 Add Python to PATH），
    echo 安装完成后重新双击【一键启动.bat】即可！
)
set "RC=1"

:finish
popd
if not "!RC!"=="0" (
    echo.
    echo [运行异常] 程序退出码：!RC!，请截图上方提示信息以便排查。
    pause
)
exit /b !RC!
