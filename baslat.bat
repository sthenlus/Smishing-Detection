@echo off
title Smishing Tespit Sistemi
cd /d "%~dp0"

:: Turkce karakter sorunu yasanmamasi icin UTF-8
set PYTHONUTF8=1
chcp 65001 >nul

:: Sanal ortam OneDrive disinda tutulur; yoksa ilk calistirmada kurulur
set "ORTAM=%USERPROFILE%\.venvs\smishing"
if not exist "%ORTAM%\hazir.txt" (
    echo Ilk kurulum yapiliyor, birkac dakika surebilir...
    python -m venv "%ORTAM%" || goto hata
    "%ORTAM%\Scripts\python.exe" -m pip install -r requirements.txt || goto hata
    echo tamam> "%ORTAM%\hazir.txt"
)

:: Parametre verilmezse deneme ekrani acilir
if "%~1"=="" (
    "%ORTAM%\Scripts\python.exe" demo.py
) else (
    "%ORTAM%\Scripts\python.exe" %*
)
pause
exit /b

:hata
echo Kurulum basarisiz. Python 3.12 veya ustu kurulu mu?
pause
exit /b 1
