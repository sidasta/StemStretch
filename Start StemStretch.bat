@echo off
rem Double-click to open StemStretch in your browser (http://localhost:8790/).
rem It borrows the Python setup and separation model from yarg-stem-separator, which
rem must sit next to this folder (or set STEMSTRETCH_SEPARATOR to its folder).
setlocal
cd /d "%~dp0"
title StemStretch
if not defined STEMSTRETCH_SEPARATOR set "STEMSTRETCH_SEPARATOR=%~dp0..\yarg-stem-separator"
set "PY=%STEMSTRETCH_SEPARATOR%\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Can't find yarg-stem-separator's Python at:
    echo   %PY%
    echo Run "Start Stem Separator.bat" there once to set it up, then try again.
    pause
    exit /b 1
)
"%PY%" server.py --open %*
if errorlevel 1 pause
