@echo off
title Qwen-Image-2.1-Turbo Studio (RTX 3070 8GB Optimized)
cd /d "%~dp0"
echo =========================================================================
echo Starting Qwen-Image-2.1-Turbo WebUI Backend ^& Native CUDA Engine...
echo Hardware: NVIDIA GeForce RTX 3070 Laptop GPU (8GB VRAM) + 28GB System RAM
echo Local PC Access:    http://127.0.0.1:8000
echo Local Network Access (Phone/Tablet on Wi-Fi): Available via 0.0.0.0:8000
echo Engine Port:        http://127.0.0.1:1234
echo =========================================================================
start "" "http://127.0.0.1:8000"
"%~dp0venv\Scripts\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
pause
