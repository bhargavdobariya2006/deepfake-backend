@echo off
title Push to GitHub for Render.com
cls
echo ========================================================
echo   Push Deepfake Backend to GitHub for Render.com
echo ========================================================
echo.
set /p REPO_URL="Enter your GitHub Repository URL (e.g. https://github.com/username/deepfake-backend.git): "
if "%REPO_URL%"=="" (
    echo Error: No URL entered.
    pause
    exit /b
)
cd /d "%~dp0"
git remote remove origin 2>nul
git remote add origin %REPO_URL%
git branch -M main
echo.
echo Pushing code to GitHub...
git push -u origin main
echo.
echo ========================================================
echo  Code uploaded to GitHub!
echo  Now go to https://render.com and create New Web Service!
echo ========================================================
pause
