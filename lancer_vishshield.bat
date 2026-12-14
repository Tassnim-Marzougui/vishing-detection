@echo off
REM Lance VishShield (interface + API + Swagger) sur http://127.0.0.1:5000
cd /d "%~dp0"
echo Arret de lancien serveur sur le port 5000 (sil existe)...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5000" ^| findstr LISTENING') do taskkill /PID %%a /F >nul 2>&1
call ".venv\Scripts\activate.bat"
start "" cmd /c "timeout /t 20 >nul & start http://127.0.0.1:5000"
python analyse_vocal.py
pause
