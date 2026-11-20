@echo off
rem Starts OpenStereo with a console window, so error messages stay visible.
rem plugins: the folder next to this file, before any folders the user set
set "OS_PLUGINS=%~dp0plugins"
if defined OPENSTEREO_PLUGIN_PATH set "OS_PLUGINS=%OS_PLUGINS%;%OPENSTEREO_PLUGIN_PATH%"
set "OPENSTEREO_PLUGIN_PATH=%OS_PLUGINS%"
"%~dp0python\python.exe" -I -m openstereo %*
echo.
echo OpenStereo exited with code %errorlevel%.
pause
