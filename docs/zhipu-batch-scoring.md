# Zhipu batch scoring (manual workflow)

Replays DSA scoring prompts on historical dates with Zhipu GLM models to
consume expiring free-token packs and produce score-calibration data
(score vs forward 5/10-day returns).

- Script: `scripts/zhipu_batch_scoring.py`
- Workflow: `.github/workflows/zhipu-batch-scoring.yml` (manual dispatch only)
- Key: GitHub Secret `LLM_ZHIPU_API_KEY`, base URL
  `https://open.bigmodel.cn/api/paas/v4`. The key never leaves Secrets.
- Data: repo `YfinanceFetcher` daily bars (production cross-check source).
  Longbridge credentials are not available to a plain batch job; historical
  replay only needs daily OHLCV. Source is recorded per result.
- Score scale: reuses `src.schemas.decision_scale` canonical prompt.
- Anonymization: no ticker/company/date in prompt, prices normalized
  (last close = 100), relative T-n indices. Hindsight bias is reduced, not
  eliminated; treat calibration as an upper bound.
- Resume/budget: JSONL append, `(model, stock, date, lookback)` dedupe,
  `--token-budget` caps tokens recorded for the model in the output file.
- Multiple `--lookbacks` windows per date run a sensitivity analysis
  (how much history the score needs), one call per window.

Dry-run locally (mock API, synthetic bars, no key, no network):

```bash
python scripts/zhipu_batch_scoring.py --dry-run \
  --start 2026-09-01 --end 2026-09-08 --lookbacks 60,120,180 \
  --output /tmp/zbs_dry.jsonl
```
