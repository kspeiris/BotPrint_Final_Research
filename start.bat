@echo off
cd /d "%~dp0"
where node >nul 2>nul || (echo Node.js 18 or later is required. & pause & exit /b 1)
echo Dashboard: http://localhost:5173/#sdk
echo Demo website: http://localhost:5174
node start.mjs
pause
