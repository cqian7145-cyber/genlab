@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 goto :missing
if not exist ".venv\Scripts\python.exe" (
  python -m venv --system-site-packages .venv
  if errorlevel 1 goto :fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import fastapi,uvicorn,torch,httpx,pydantic,websockets; import genlab.main; assert tuple(int(x) for x in torch.__version__.split('.')[:2]) >= (2,6)" >nul 2>&1
if errorlevel 1 (
  echo Preparing local Python environment...
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 goto :fail
)
if not exist "node_modules\react-dom\umd\react-dom.production.min.js" (
  where npm >nul 2>&1
  if not errorlevel 1 call npm install --no-audit --no-fund --ignore-scripts
)
if /i "%~1"=="--test" (
  "%PY%" -m unittest discover -s tests -v
  if errorlevel 1 goto :fail
  where node >nul 2>&1
  if not errorlevel 1 node tests\math.test.cjs
  if errorlevel 1 goto :fail
  exit /b 0
)
echo Opening http://127.0.0.1:8765/
"%PY%" -m genlab
if errorlevel 1 goto :fail
exit /b 0
:missing
echo Python 3.10 or later is required. Open an activated Python environment and retry.
:fail
echo Startup or verification failed. See the message above.
pause
exit /b 1
