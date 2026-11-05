@echo off
REM Second test period (tasks/plan_test2_replication.md S1 + S2), all GPU work in order, then
REM the CPU scorer. Safe to re-launch after a shutdown: forecast caches are checkpointed every
REM 25 forecasts, drain-benchmark forecasts are cached per storm day, finished steps reload.
REM     start "" /B scripts\run_test2.bat
cd /d "%~dp0.."
if not defined PY set PY=python
set LOG=logs\test2.log
echo === test2 started %DATE% %TIME% === >> %LOG%
for %%C in (checkpoints\nowcaster\ckpt_step_300000.pt checkpoints\nowcaster\lead60_warm\ckpt_step_100000.pt checkpoints\nowcaster\lead90_warm\ckpt_step_100000.pt) do (
    echo --- forecasts %%C >> %LOG%
    "%PY%" -W ignore -u scripts\evaluate_probabilistic.py --checkpoint %%C --split test2 --n-samples 400 >> %LOG% 2>&1 || goto fail
)
for %%S in (7000 8000) do (
    echo --- drain benchmark seed %%S >> %LOG%
    "%PY%" -W ignore -u scripts\drain_alert_benchmark.py --seed %%S --end 2026-11-04T23:55 --out results\test2\drain_alert_benchmark_seed%%S.json >> %LOG% 2>&1 || goto fail
)
echo --- scoring >> %LOG%
"%PY%" -W ignore -u scripts\score_test2.py >> %LOG% 2>&1 || goto fail
echo === test2 finished %DATE% %TIME% === >> %LOG%
exit /b 0
:fail
echo === test2 FAILED %DATE% %TIME% === >> %LOG%
exit /b 1
