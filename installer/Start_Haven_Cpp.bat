@echo off
setlocal
cd /d "%~dp0"
set "HAVEN_PORT=%~1"
if "%HAVEN_PORT%"=="" set "HAVEN_PORT=11436"

echo ==============================================================
echo   Haven C++ Engine — Bare-Metal ISO C++20 LLM ^& Vision Server
echo   Endpoint: http://127.0.0.1:%HAVEN_PORT%
echo ==============================================================

start "" "http://127.0.0.1:%HAVEN_PORT%"
"%~dp0haven-server.exe" --host 127.0.0.1 --port %HAVEN_PORT%
endlocal
