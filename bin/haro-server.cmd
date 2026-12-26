@echo off
rem haro-server: start the Haro HTTP server (OpenAI-compatible API) on Windows (CUDA backend).
rem   bin\haro-server.cmd --port 8080 --config engine.json [server options]
rem The same options as bin/haro-server on Linux and macOS. Port 8080 is used when no --port is given.
rem Env: PYTHON (the Python that runs the front end; default: python).
setlocal
set "HARO_ROOT=%~dp0.."
if not defined PYTHON set "PYTHON=python"
set "HARO_PP=%HARO_ROOT%\src\common;%HARO_ROOT%\src\common\tools"
if defined PYTHONPATH set "HARO_PP=%HARO_PP%;%PYTHONPATH%"
set "PYTHONPATH=%HARO_PP%"
set "HARO_PORT_ARGS=--port 8080"
for %%A in (%*) do if /i "%%~A"=="--port" set "HARO_PORT_ARGS="
"%PYTHON%" -m serve.server --engine haro %HARO_PORT_ARGS% %*
exit /b %ERRORLEVEL%
