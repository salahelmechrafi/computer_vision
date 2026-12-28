@echo off
REM Lance l'API FastAPI + la page web du projet OCR, puis ouvre le navigateur.
cd /d "%~dp0"
title OCR Receipts - serveur (fermer cette fenetre pour arreter)

if not exist ".venv\Scripts\python.exe" (
  echo [1/2] Creation de l'environnement .venv ...
  python -m venv .venv || (echo Python introuvable dans le PATH. & pause & exit /b 1)
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

if not exist "C:\Program Files\Tesseract-OCR\tesseract.exe" (
  where tesseract >nul 2>nul || echo ATTENTION : Tesseract introuvable. Installez-le : https://github.com/UB-Mannheim/tesseract/wiki
)

echo.
echo  Serveur : http://localhost:8000      API (Swagger) : http://localhost:8000/docs
echo  Pour arreter : fermez cette fenetre ou Ctrl+C
echo.
start "" /b cmd /c "timeout /t 4 >nul & start http://localhost:8000"
".venv\Scripts\python.exe" -m uvicorn api.main:app --port 8000
pause
