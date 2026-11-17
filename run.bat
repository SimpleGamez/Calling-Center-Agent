@echo off
REM ==========================================================================
REM  Voice Call Center Agent - run and test on Windows
REM
REM  Double-click for a menu, or run with a command:
REM     run.bat setup     create .venv and install dependencies
REM     run.bat test      run the automated test suite
REM     run.bat start     start the server in its own window
REM     run.bat call      place a test call to the running server
REM     run.bat status    show resource usage / headroom of the running server
REM     run.bat stop      stop the server
REM     run.bat ui        start the server (if needed) and open the browser test phone
REM     run.bat bench     download models (first time) and run the model benchmarks
REM     run.bat check     everything: setup (if needed), tests, start, call, status, stop
REM
REM  Port: set PORT before running to change it (default 8080), e.g.  set PORT=9000
REM ==========================================================================
setlocal EnableExtensions
cd /d "%~dp0"

if not defined PORT set "PORT=8080"
set "VPY=.venv\Scripts\python.exe"
set "VC_PORT=%PORT%"
set "VC_LOG_JSON=false"
if not exist data mkdir data

if "%~1"=="" goto menu
for %%C in (setup test start call status stop check ui bench) do if /i "%~1"=="%%C" goto run_arg
echo Unknown command "%~1". Use: setup, test, start, call, status, stop, check, ui, bench
exit /b 2
:run_arg
call :cmd_%~1
exit /b %errorlevel%

:menu
echo.
echo  ===============================================
echo   Voice Call Center Agent   (port %PORT%)
echo  ===============================================
echo   1. Full check  (setup, tests, start, test call, status, stop)
echo   2. Setup / update dependencies
echo   3. Run automated tests
echo   4. Start server  (opens a new window)
echo   5. Place a test call  (server must be running)
echo   6. Show resource usage / headroom
echo   7. Stop server
echo   8. Open web test phone in browser  (starts server if needed)
echo   9. Model benchmarks  (downloads ~2 GB the first time, keeps 20%% of your PC free)
echo   0. Exit
echo.
set "choice="
set /p "choice=Choose an option: "
if "%choice%"=="1" call :cmd_check
if "%choice%"=="2" call :cmd_setup
if "%choice%"=="3" call :cmd_test
if "%choice%"=="4" call :cmd_start
if "%choice%"=="5" call :cmd_call
if "%choice%"=="6" call :cmd_status
if "%choice%"=="7" call :cmd_stop
if "%choice%"=="8" call :cmd_ui
if "%choice%"=="9" call :cmd_bench
if "%choice%"=="0" exit /b 0
goto menu


REM ---------------------------------------------------------------- setup
:cmd_setup
if exist "%VPY%" goto setup_install
echo [setup] Creating virtual environment in .venv ...
set "BASEPY=py -3.12"
%BASEPY% -c "import sys" >nul 2>&1
if not errorlevel 1 goto have_py
set "BASEPY=py -3.11"
%BASEPY% -c "import sys" >nul 2>&1
if not errorlevel 1 goto have_py
set "BASEPY=python"
%BASEPY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if not errorlevel 1 goto have_py
echo [setup] ERROR: Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/
exit /b 1
:have_py
echo [setup] Using %BASEPY%
%BASEPY% -m venv .venv || (echo [setup] ERROR: could not create .venv & exit /b 1)
:setup_install
echo [setup] Installing / updating dependencies (a few minutes the first time) ...
"%VPY%" -m pip install --disable-pip-version-check -q --upgrade pip
"%VPY%" -m pip install --disable-pip-version-check -q -e ".[dev]" || (echo [setup] ERROR: dependency install failed & exit /b 1)
echo [setup] Done.
exit /b 0

:ensure_setup
if exist "%VPY%" (
    "%VPY%" -c "import voicecore, psutil" >nul 2>&1 && exit /b 0
)
call :cmd_setup
exit /b %errorlevel%


REM ---------------------------------------------------------------- tests
:cmd_test
call :ensure_setup || exit /b 1
echo [test] Running automated tests ...
"%VPY%" -m pytest -q -p no:cacheprovider
if errorlevel 1 (
    echo [test] FAILED - see output above.
    exit /b 1
)
echo [test] All tests passed.
exit /b 0


REM ---------------------------------------------------------------- server
:cmd_start
call :ensure_setup || exit /b 1
"%VPY%" scripts\devctl.py running --port %PORT% && (
    echo [start] Server already running on port %PORT%.
    exit /b 0
)
echo [start] Starting server on port %PORT% in a new window ...
start "voice-core server (port %PORT%)" /D "%~dp0" cmd /k .venv\Scripts\python.exe -m voicecore.server
"%VPY%" scripts\devctl.py wait --port %PORT% --timeout 40 || exit /b 1
echo [start] Health:     http://127.0.0.1:%PORT%/healthz
echo [start] Resources:  http://127.0.0.1:%PORT%/resources
echo [start] Live calls: http://127.0.0.1:%PORT%/calls
exit /b 0

:cmd_stop
call :ensure_setup || exit /b 1
"%VPY%" scripts\devctl.py stop
exit /b 0

:cmd_status
call :ensure_setup || exit /b 1
echo [status] Resource usage and headroom:
"%VPY%" scripts\devctl.py resources --port %PORT%
exit /b %errorlevel%


REM ---------------------------------------------------------------- test call
:cmd_call
call :ensure_setup || exit /b 1
"%VPY%" scripts\devctl.py running --port %PORT% || (
    echo [call] Server is not running on port %PORT%. Start it first (option 4 / run.bat start^).
    exit /b 1
)
echo [call] Calling the agent: sending a 3-second test tone and recording the reply ...
"%VPY%" scripts\ws_call.py --url ws://127.0.0.1:%PORT%/telephony/ws --seconds 3 --out data\reply.wav
if errorlevel 3 (
    echo [call] FAILED: the server refused the call to protect your PC's free resources. Current status:
    "%VPY%" scripts\devctl.py resources --port %PORT%
    exit /b 1
)
if errorlevel 1 (
    echo [call] FAILED: no audio came back.
    exit /b 1
)
echo [call] OK. The agent's reply was saved to data\reply.wav  (you should hear a beep, then the tone^).
exit /b 0


REM ---------------------------------------------------------------- web UI
:cmd_ui
call :cmd_start || exit /b 1
echo [ui] Opening http://127.0.0.1:%PORT%/ui  (allow microphone access when the browser asks)
start "" "http://127.0.0.1:%PORT%/ui"
exit /b 0


REM ---------------------------------------------------------------- benchmarks
:cmd_bench
call :ensure_setup || exit /b 1
"%VPY%" -c "import sherpa_onnx, kokoro_onnx" >nul 2>&1
if errorlevel 1 (
    echo [bench] Installing benchmark packages ...
    "%VPY%" -m pip install --disable-pip-version-check -q -e ".[dev,bench]" || exit /b 1
)
set "HF_HUB_DISABLE_XET=1"
set "PYTHONIOENCODING=utf-8"
"%VPY%" bench\run_all.py
set "BENCH_RC=%errorlevel%"
echo [bench] Summary: docs\BENCHMARKS.md   Raw results: bench\results\
exit /b %BENCH_RC%


REM ---------------------------------------------------------------- full check
:cmd_check
set "STARTED_HERE="
call :cmd_test || goto check_fail
"%VPY%" scripts\devctl.py running --port %PORT% || set "STARTED_HERE=1"
call :cmd_start || goto check_fail
call :cmd_call || goto check_fail
call :cmd_status
if defined STARTED_HERE call :cmd_stop
echo.
echo  ===============  FULL CHECK PASSED  ===============
exit /b 0
:check_fail
if defined STARTED_HERE call :cmd_stop
echo.
echo  ===============  FULL CHECK FAILED  ===============
exit /b 1
