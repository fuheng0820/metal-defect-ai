@echo off
chcp 65001 >nul
title 启动MaterialInspect平台
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_local_platform.ps1"
if errorlevel 1 (
  echo.
  echo 启动失败，请查看窗口中的日志路径。
  pause
)
