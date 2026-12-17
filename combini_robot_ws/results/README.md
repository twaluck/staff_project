# Benchmark results

Written by `combini_evaluation` (not committed, except this file):

```
results/
  index.csv                         one row per run attempt (run_benchmark)
  summary.csv, summary.md           aggregated table (analyze_results)
  figures/                          trajectory overlays and box plots
  logs/<scenario>__<run_id>.log     full launch log of each run
  <scenario>/<run_id>/
    run.json        metadata (git commit, seed, layout, sensors, RTF, ...) + per-task metrics
    tasks.csv       one row per guidance task (metric definitions: combini_evaluation/metrics.py)
    trajectory.csv  10 Hz ground-truth samples (world pose, odom pose, commands, nav state, clearances)
```

Reproduce: `ros2 run combini_evaluation run_benchmark --scenarios all --seeds 0-4`
then `ros2 run combini_evaluation analyze_results`.
