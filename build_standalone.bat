@echo off
REM Builds the version that needs no Python, uv or VS Code:  dist\ID Redactor\ID Redactor.exe
REM Only this computer needs uv for building. Takes about 5 minutes.
cd /d "%~dp0"
set UV_PROJECT_ENVIRONMENT=build\venv
uv sync --frozen --no-dev --group standalone || goto failed
build\venv\Scripts\python.exe -m PyInstaller --noconfirm --distpath dist --workpath build\work packaging\idredactor.spec || goto failed
echo.
echo Ready: "%~dp0dist\ID Redactor\ID Redactor.exe"
echo To use it on another Windows computer, copy the whole folder "dist\ID Redactor".
pause
exit /b 0
:failed
echo.
echo The build failed, see the messages above. If ID Redactor is open, close it and try again.
pause
exit /b 1
