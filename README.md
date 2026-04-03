# MLOps Batch Job — Rolling Mean Signal Pipeline

## Overview

A production-style MLOps batch pipeline that:
1. Loads OHLCV data from a CSV file
2. Computes a rolling mean on the `close` column
3. Generates a binary signal (1 if close > rolling mean, else 0)
4. Outputs structured metrics JSON and detailed logs
5. Runs locally and inside Docker with a single command

---

## Requirements

- Python 3.9+
- Docker (for containerized run)

---

## Local Setup

```bash
pip install -r requirements.txt

python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

---

## Docker

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

Metrics and logs are written to `/app/output/` inside the container.

---

## Config (`config.yaml`)

| Field | Type | Description |
|-------|------|-------------|
| `seed` | int | Random seed for reproducibility |
| `window` | int | Rolling mean window size |
| `version` | str | Pipeline version tag |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## CLI Arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--input` | Yes | Path to input CSV |
| `--config` | Yes | Path to config YAML |
| `--output` | Yes | Path to output metrics JSON |
| `--log-file` | Yes | Path to log file |

No hardcoded paths anywhere in the codebase.

---

## Output

### Success — `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 51,
  "seed": 42,
  "status": "success"
}
```

### Error — `metrics.json`

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

Metrics file is always written — in both success and error cases.

---

## Error Handling

The pipeline handles and reports the following errors gracefully:

- Config file not found
- Missing required config fields (`seed`, `window`, `version`)
- Wrong config field types
- Input CSV not found
- Empty input file
- Invalid CSV format
- Missing `close` column
- `close` column containing only NaN values

---

## Signal Logic

- Rolling mean computed with `min_periods=window` — first `window-1` rows produce NaN and are excluded
- `signal = 1` if `close > rolling_mean`, else `signal = 0`
- `signal_rate = mean(signal)` over all valid rows

---

## Reproducibility

Results are fully deterministic. Given the same `data.csv` and `config.yaml`, the output will always be identical. Seed is set via `numpy.random.seed(seed)` immediately after config load.
