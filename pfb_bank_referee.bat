@echo off
setlocal enableextensions
rem  pfb_bank_referee.bat - the multi-waterfall survey's channelizer is Bill's
rem  PFB (atkdsp section 28b / atk_gpu section 28b). This runs the same
rem  2.4 MS/s stream (343 half-overlapped 12.5 kHz channels, 3x) through every
rem  engine on this PC - the card (atk_gpu), C (atkdsp) and the numpy twin -
rem  checks each against the twin, moves one stream across all of them
rem  mid-flight, and times each engine.
rem  Needs: atk_gpu built (atk_gpu\mg_cyclic.bat or build.bat) for the card
rem  line, atkdsp built (ATK's install) for the C line. Close ATK first.
rem
rem  EXPECTED:
rem    atkdsp: max difference / rms about 6e-07, pass   (MEASURED on the build
rem            machine, Linux, 2026-12-04)
rem    gpu:    max difference / rms under 1e-04, pass   (estimate)
rem    moves gpu - atkdsp - numpy - gpu: pass, seamless (estimate; the C - numpy
rem            - C move MEASURED 6e-07)
rem    load:   numpy about 1.6-3 s per s (falls behind), atkdsp about 0.3-1 s
rem            per s on Bill's CPU (estimate), gpu well under 0.1 (estimate)
rem    last line PASSED
rem  Report: bench\results\pfb_bank.txt  - send it to Claude.
cd /d "%~dp0"
if not exist bench\results mkdir bench\results
call "%~dp0atkdiff.bat" dwell pfb-referee --seconds 2 --out "%~dp0bench\results\pfb_bank.txt"
set "RC=%ERRORLEVEL%"
echo(
if "%RC%"=="0" (echo PFB referee passed. Send bench\results\pfb_bank.txt to Claude.) else (echo Something FAILED - send bench\results\pfb_bank.txt to Claude.)
pause
exit /b %RC%
