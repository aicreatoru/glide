@echo off
setlocal
title Glide
cd /d "%~dp0"
echo.
echo   Glide - smooth out choppy AI video
echo   A free tool from AICreatorU - https://aicreatoru.com
echo.

rem --- find Python 3.10+ (the "python" Store shortcut doesn't count) ---
set "PY="
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY=python"
if not defined PY (
  py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  echo   Glide needs Python 3.10 or newer.
  echo   1. Download it from https://www.python.org/downloads/
  echo   2. In the installer, tick "Add python.exe to PATH".
  echo   3. Run Glide again.
  echo.
  start "" "https://www.python.org/downloads/"
  pause
  exit /b 1
)

rem --- FFmpeg ---
where ffmpeg >nul 2>nul && where ffprobe >nul 2>nul
if errorlevel 1 (
  echo   Glide needs FFmpeg. To install it:
  echo   1. Open the Start menu, type "Terminal" and open it.
  echo   2. Paste this and press Enter:   winget install Gyan.FFmpeg
  echo   3. Close this window and run Glide again.
  echo.
  pause
  exit /b 1
)

rem --- Python packages (first run only) ---
%PY% -c "import cv2, numpy" >nul 2>nul
if errorlevel 1 (
  echo   Installing Glide's Python packages. This only happens the first time...
  %PY% -m pip install --disable-pip-version-check -q -r requirements.txt || %PY% -m pip install --user --disable-pip-version-check -q -r requirements.txt
  if errorlevel 1 (
    echo   Couldn't install the packages. Check your internet connection and try again.
    pause
    exit /b 1
  )
)

%PY% -m glide %*
if errorlevel 1 pause
