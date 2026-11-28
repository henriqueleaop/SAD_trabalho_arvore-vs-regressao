@echo off
rem Abre o CardioDecision a partir de uma copia temporaria (nao altera os experimentos).
rem Usa, nesta ordem: python\ (versao portatil), .venv, ou cria o .venv e instala tudo.
rem Uso: apresentar.bat [sem-navegador]
setlocal
set "ORIGEM=%~dp0."
set "COPIA=%TEMP%\CardioDecision_apresentacao"
set "PORTA=8510"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
title CardioDecision - apresentacao (nao feche esta janela)

netstat -ano | findstr /r /c:":%PORTA% .*LISTENING" >nul
if not errorlevel 1 goto ja_aberto

if not exist "%~dp0python\python.exe" goto usar_venv
set "PY=%~dp0python\python.exe"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
goto iniciar

:usar_venv
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" goto criar_venv
"%PY%" -c "import streamlit, sklearn, plotly, matplotlib, reportlab" >nul 2>&1
if not errorlevel 1 goto iniciar
goto instalar

:criar_venv
echo Primeira execucao: preparando o ambiente (precisa de internet)...
py -3.12 -m venv "%~dp0.venv" >nul 2>&1
if not errorlevel 1 goto instalar
python -m venv "%~dp0.venv" >nul 2>&1
if errorlevel 1 goto sem_python

:instalar
echo Instalando dependencias, aguarde alguns minutos...
"%PY%" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt"
if errorlevel 1 goto falha_instalacao

:iniciar
echo Iniciando o CardioDecision...
robocopy "%ORIGEM%" "%COPIA%" /MIR /XD "%~dp0python" .venv .git .pytest_cache .ruff_cache __pycache__ backup /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto falha_copia
cd /d "%COPIA%"
if /i "%~1"=="sem-navegador" goto servidor
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 90;$i++){try{Invoke-WebRequest -UseBasicParsing http://127.0.0.1:%PORTA%/_stcore/health -TimeoutSec 2 | Out-Null; Start-Process http://localhost:%PORTA%; break}catch{Start-Sleep 1}}"
:servidor
echo Se o navegador nao abrir, acesse http://localhost:%PORTA%
"%PY%" -m streamlit run app.py --server.headless true --server.port %PORTA%
pause
exit /b

:ja_aberto
echo O sistema ja esta aberto. Abrindo o navegador...
start "" "http://localhost:%PORTA%"
exit /b 0

:sem_python
echo Python nao encontrado. Use a versao portatil ou instale o Python 3.12.
pause
exit /b 1

:falha_instalacao
echo Falha ao instalar as dependencias. Verifique a internet.
pause
exit /b 1

:falha_copia
echo Falha ao preparar a copia em "%COPIA%".
pause
exit /b 1
