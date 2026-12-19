@echo off
setlocal enabledelayedexpansion
title Build TrueAudio Analyzer - Lean .exe
pushd "%~dp0"

echo ========================================================
echo   Building TrueAudio Analyzer [Clean Venv + Lean Bundle]
echo ========================================================

if not exist "main.py" (
    echo [ERROR] main.py tidak ditemukan di folder ini: %CD%
    pause
    exit /b 1
)

if not exist "build_venv\Scripts\python.exe" (
    echo [INFO] Membuat virtual environment bersih: build_venv ...
    python -m venv build_venv
    if errorlevel 1 (
        echo [ERROR] Gagal membuat build_venv. Pastikan Python terpasang di PATH.
        pause
        exit /b 1
    )
)

call "build_venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Gagal mengaktifkan build_venv.
    pause
    exit /b 1
)

echo [INFO] Menginstal dependency dari requirements.txt dan PyInstaller...
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt pyinstaller --quiet
if errorlevel 1 (
    echo [ERROR] Gagal menginstal dependency di build_venv.
    pause
    exit /b 1
)

if exist "build" rmdir /s /q "build"
if exist "dist\TrueAudioAnalyzer" rmdir /s /q "dist\TrueAudioAnalyzer"

echo [INFO] Lean build: FFmpeg dipakai dari PATH sistem, bukan dibundel.

echo [INFO] Menjalankan PyInstaller...
python -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --onedir ^
    --windowed ^
    --name "TrueAudioAnalyzer" ^
    --icon "assets\icon.ico" ^
    --add-data "assets;assets" ^
    --add-data "ui\chevron_down.svg;ui" ^
    --collect-all soundfile ^
    --collect-all send2trash ^
    --hidden-import scipy.signal ^
    --hidden-import scipy.fft ^
    --hidden-import reportlab.platypus ^
    --exclude-module tkinter ^
    --exclude-module pytest ^
    --exclude-module IPython ^
    --exclude-module jupyter ^
    --exclude-module notebook ^
    --exclude-module pandas ^
    --exclude-module sklearn ^
    --exclude-module torch ^
    --exclude-module tensorflow ^
    --exclude-module cv2 ^
    --exclude-module matplotlib.tests ^
    --exclude-module PyQt6.QtWebEngineCore ^
    --exclude-module PyQt6.QtWebEngineWidgets ^
    --exclude-module PyQt6.QtWebEngineQuick ^
    --exclude-module PyQt6.QtQml ^
    --exclude-module PyQt6.QtQuick ^
    --exclude-module PyQt6.QtQuickWidgets ^
    --exclude-module PyQt6.Qt3DCore ^
    --exclude-module PyQt6.Qt3DRender ^
    --exclude-module PyQt6.Qt3DInput ^
    --exclude-module PyQt6.Qt3DLogic ^
    --exclude-module PyQt6.Qt3DExtras ^
    --exclude-module PyQt6.QtBluetooth ^
    --exclude-module PyQt6.QtSql ^
    --exclude-module PyQt6.QtDesigner ^
    --exclude-module PyQt6.QtPdf ^
    --exclude-module PyQt6.QtPdfWidgets ^
    --exclude-module PyQt6.QtPositioning ^
    --exclude-module PyQt6.QtSensors ^
    --exclude-module PyQt6.QtSerialPort ^
    --exclude-module PyQt6.QtNfc ^
    --exclude-module PyQt6.QtTest ^
    --exclude-module PyQt6.QtXml ^
    --exclude-module PyQt6.QtHelp ^
    --exclude-module PyQt6.QtRemoteObjects ^
    --exclude-module PyQt6.QtDBus ^
    --exclude-module PyQt6.QtSvgWidgets ^
    main.py

if errorlevel 1 (
    echo [ERROR] Build gagal! Periksa pesan error di atas.
    pause
    exit /b 1
)

echo.
echo [INFO] Mengukur ukuran folder hasil build...
powershell -NoProfile -Command "$s = (Get-ChildItem -Recurse 'dist\TrueAudioAnalyzer' | Measure-Object -Property Length -Sum).Sum / 1MB; Write-Host ('Total ukuran dist\TrueAudioAnalyzer: {0:N1} MB' -f $s)"
echo.
echo [DONE] Build selesai: dist\TrueAudioAnalyzer\TrueAudioAnalyzer.exe
echo [NEXT] Buka installer_script.iss di Inno Setup Compiler lalu tekan Ctrl+F9.
popd
pause
