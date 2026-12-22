@echo off
setlocal
cd /d "%~dp0"

set PORT=8080
if not "%~1"=="" set PORT=%~1

echo Starting Pseudo Path Tracing 3D on http://localhost:%PORT%
echo Press Ctrl+C to stop.

where py >nul 2>&1
if %ERRORLEVEL%==0 (
  py -3 -m http.server %PORT%
  goto :eof
)

where python >nul 2>&1
if %ERRORLEVEL%==0 (
  python -m http.server %PORT%
  goto :eof
)

echo ERROR: Python not found. Install Python 3 or run: npx serve
pause
exit /b 1
