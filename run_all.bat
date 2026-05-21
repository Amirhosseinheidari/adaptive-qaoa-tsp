@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

REM ============================================================
REM Adaptive Hybrid QAOA for TSP - Full Windows runner
REM Usage:
REM   run_all.bat          -> standard run: install, tests, smoke, main quantum run, plots
REM   run_all.bat full     -> standard run + 20-instance benchmark + optional OR-Tools install
REM   run_all.bat noinstall -> skip dependency installation, then run tests/main
REM ============================================================

title Adaptive Hybrid QAOA TSP - Automatic Runner

set "ROOT=%~dp0"
cd /d "%ROOT%"

set "MODE=%~1"
if "%MODE%"=="" set "MODE=standard"

set "LOG_DIR=%ROOT%logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "LOG=%LOG_DIR%\run_all_latest.log"

if exist "%LOG%" del "%LOG%"

echo ============================================================
echo Adaptive Hybrid QAOA for TSP - Automatic Runner
echo Project folder: %ROOT%
echo Mode: %MODE%
echo Log file: %LOG%
echo ============================================================
echo.

echo ============================================================ > "%LOG%"
echo Adaptive Hybrid QAOA for TSP - Automatic Runner >> "%LOG%"
echo Project folder: %ROOT% >> "%LOG%"
echo Mode: %MODE% >> "%LOG%"
echo ============================================================ >> "%LOG%"
echo. >> "%LOG%"

REM ---------- Find Python ----------
set "SYS_PY=py -3"
%SYS_PY% --version >nul 2>&1
if errorlevel 1 (
    set "SYS_PY=python"
    %SYS_PY% --version >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python was not found. Install Python 3.10+ and tick "Add Python to PATH".
        echo [ERROR] Python was not found. >> "%LOG%"
        goto :failed
    )
)

call :run %SYS_PY% --version

REM ---------- Create virtual environment ----------
if not exist "%ROOT%.venv\Scripts\python.exe" (
    echo [STEP] Creating virtual environment .venv ...
    call :run %SYS_PY% -m venv .venv
) else (
    echo [STEP] Existing .venv found. Reusing it.
    echo [STEP] Existing .venv found. Reusing it. >> "%LOG%"
)

set "PYTHON_EXE=%ROOT%.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment Python not found: %PYTHON_EXE%
    echo [ERROR] Virtual environment Python not found: %PYTHON_EXE% >> "%LOG%"
    goto :failed
)

set "PYTHONUTF8=1"
set "MPLBACKEND=Agg"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

REM ---------- Install dependencies ----------
if /I "%MODE%"=="noinstall" (
    echo [STEP] Skipping dependency installation because mode is noinstall.
    echo [STEP] Skipping dependency installation because mode is noinstall. >> "%LOG%"
) else (
    echo [STEP] Upgrading pip/build tools ...
    call :run "%PYTHON_EXE%" -m pip install --upgrade pip setuptools wheel

    echo [STEP] Installing project requirements ...
    call :run "%PYTHON_EXE%" -m pip install --prefer-binary -r requirements.txt

    if /I "%MODE%"=="full" (
        echo [STEP] FULL mode: installing optional OR-Tools baseline ...
        call :run "%PYTHON_EXE%" -m pip install --prefer-binary "ortools>=9.10"
    )
)

REM ---------- Prepare output folders ----------
if not exist "results" mkdir "results"
if not exist "results\csv" mkdir "results\csv"
if not exist "results\figures" mkdir "results\figures"
if not exist "logs" mkdir "logs"

REM ---------- Environment diagnostics ----------
echo [STEP] Checking installed packages ...
call :run "%PYTHON_EXE%" -c "import sys, numpy, pandas, scipy, yaml; print('Python:', sys.version); print('Core packages OK')"
call :run "%PYTHON_EXE%" -c "import qiskit, qiskit_aer; print('Qiskit OK:', qiskit.__version__)"

REM ---------- Compile and test ----------
echo [STEP] Compiling Python files ...
call :run "%PYTHON_EXE%" -m compileall -q .

echo [STEP] Running unit tests ...
call :run "%PYTHON_EXE%" -m unittest discover tests -v

REM ---------- Large classical smoke test ----------
echo [STEP] Running large classical smoke test ...
call :run "%PYTHON_EXE%" -m experiments.exp_large_classical_smoke

REM ---------- Main Qiskit-QAOA run ----------
echo [STEP] Running main adaptive Qiskit-QAOA workflow ...
echo This can take time depending on your CPU.
echo This can take time depending on your CPU. >> "%LOG%"
call :run "%PYTHON_EXE%" -m src.main --config config.yaml --output results/csv/large_qaoa_summary.csv --history results/csv/large_qaoa_history.csv

REM ---------- Plots ----------
echo [STEP] Creating basic plots ...
call :run "%PYTHON_EXE%" -m scripts.make_basic_plots

REM ---------- Optional OR-Tools smoke ----------
echo [STEP] Running optional OR-Tools baseline smoke check ...
call :run "%PYTHON_EXE%" -m experiments.exp_optional_ortools

REM ---------- Heavy full experiment ----------
if /I "%MODE%"=="full" (
    echo [STEP] FULL mode: running 20-instance quantum benchmark: n=30,50,75,100 and seeds=1..5. This may take a long time.
    echo [STEP] FULL mode: running 20-instance quantum benchmark: n=30,50,75,100 and seeds=1..5. This may take a long time. >> "%LOG%"
    call :run "%PYTHON_EXE%" -m experiments.exp_large_quantum

    echo [STEP] FULL mode: creating 20-instance benchmark plots ...
    call :run "%PYTHON_EXE%" -m scripts.make_benchmark_plots
)

REM ---------- Output check ----------
echo [STEP] Checking expected output files ...
call :run "%PYTHON_EXE%" -m scripts.check_outputs

REM ---------- Finish ----------
echo.
echo ============================================================
echo DONE. All requested steps completed successfully.
echo Standard outputs:
echo   results\csv\large_qaoa_summary.csv
echo   results\csv\large_qaoa_history.csv
echo   results\figures\operator_usage.png
echo   results\figures\marginal_qaoa_gain.png
echo Full benchmark outputs, only if full mode was used:
echo   results\csv\large_quantum_summary_20_instances.csv
echo   results\csv\large_quantum_history_20_instances.csv
echo   results\figures\benchmark_improvement_by_size.png
echo   results\figures\benchmark_qaoa_calls_by_size.png
echo Output check:
echo   logs\output_check.txt
echo Log:
echo   logs\run_all_latest.log
echo ============================================================
echo.

echo DONE. All requested steps completed successfully. >> "%LOG%"
echo Standard outputs: >> "%LOG%"
echo results\csv\large_qaoa_summary.csv >> "%LOG%"
echo results\csv\large_qaoa_history.csv >> "%LOG%"
echo results\figures\operator_usage.png >> "%LOG%"
echo results\figures\marginal_qaoa_gain.png >> "%LOG%"
echo Full outputs if full mode: >> "%LOG%"
echo results\csv\large_quantum_summary_20_instances.csv >> "%LOG%"
echo results\csv\large_quantum_history_20_instances.csv >> "%LOG%"

goto :end

:run
echo.
echo [RUN] %*
echo [RUN] %* >> "%LOG%"
call %* >> "%LOG%" 2>&1
if errorlevel 1 (
    echo.
    echo [FAILED] Command failed:
    echo %*
    echo.
    echo Check log file:
    echo %LOG%
    echo [FAILED] Command failed: %* >> "%LOG%"
    goto :failed
)
goto :eof

:failed
echo.
echo ============================================================
echo RUN FAILED.
echo Check the log file for details:
echo   %LOG%
echo ============================================================
echo.
if /I not "%~2"=="nopause" pause
exit /b 1

:end
if /I not "%~2"=="nopause" pause
exit /b 0
