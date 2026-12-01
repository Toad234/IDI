# 6-more_seeds — context novelty overnight

Same trainer as `5-lr-comparion-converge`, seeds **45–51** (7 runs).

Combine with existing **42–44** from folder 5 for a 10-seed ensemble.

## Overnight train

```bash
cd /Users/oliver/Desktop/McGill/IDI/total/ESI/Current/6-more_seeds
python context_novelty_evans_shi_tf_fastpg.py
# default seeds: 45 46 47 48 49 50 51
```

Ballpark: ~1–1.5 h per seed × 7 ≈ **7–10 hours** sequential (one GPU).

## After training — compare 42–51

```bash
python compare_context_evans_shi_runs.py
```

Loads 42–44 from `../5-lr-comparion-converge/` and 45–51 from this folder.

Main check: **random 5-vs-5 ensemble partitions** (20 draws by default) — Spearman between two independent 5-seed mean rankings.
