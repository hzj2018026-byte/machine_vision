@echo off
chcp 65001 >nul
cd /d "%~dp0backend"
if not exist ".env" copy ".env.example" ".env" >nul
set "DATABASE_URL=sqlite:///./ore_recognition.db"

rem Web 后端需要 base 环境的 torch/fastapi；tf210 没有 torch，不能用来启动后端
python -c "import torch, fastapi" >nul 2>&1
if errorlevel 1 (
  echo.
  echo [错误] 当前 Python 环境缺少 torch/fastapi。
  echo 请先执行: conda deactivate
  echo 回到 base 环境后，再运行 start_all_sqlite.bat。
  echo 当前环境: %CONDA_DEFAULT_ENV%
  echo.
  pause
  exit /b 1
)

pip install -r requirements.txt
echo.
echo Backend SQLite: http://127.0.0.1:8000
echo Docs: http://127.0.0.1:8000/docs
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
