@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0"

echo.
echo  ================================================
echo   LUMI Credit Agent
echo  ================================================
echo.
echo   [1] Demo completo     (5 clientes automatico)
echo   [2] Paso a paso       (1 cliente interactivo)
echo   [3] App web Streamlit (para clase)
echo.
set /p opcion="  Tu eleccion (1, 2 o 3): "

if "%opcion%"=="1" (
    python demo/run_demo.py
) else if "%opcion%"=="2" (
    python demo/run_step_by_step.py
) else if "%opcion%"=="3" (
    echo.
    echo  Abriendo app en el navegador...
    echo  Para cerrar presiona Ctrl+C en esta ventana.
    echo.
    streamlit run demo/app.py
) else (
    echo  Opcion invalida.
)

echo.
pause
