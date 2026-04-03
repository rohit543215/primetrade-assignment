"""
MLOps Batch Job — Rolling Mean Signal Pipeline
Computes a binary trading signal from OHLCV close prices.
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import yaml

# ─── Constants ────────────────────────────────────────────────────────────────
REQUIRED_CONFIG_FIELDS = {"seed": int, "window": int, "version": str}
REQUIRED_CSV_COLUMN = "close"


# ─── Logging ──────────────────────────────────────────────────────────────────
def setup_logging(log_file: str) -> logging.Logger:
    """Set up logger that writes to both file and stdout."""
    logger = logging.getLogger("mlops")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Stdout handler
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


# ─── Metrics output ───────────────────────────────────────────────────────────
def write_metrics(output_path: str, payload: Dict[str, Any]) -> None:
    """Write metrics dict to JSON file."""
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def error_exit(output_path: str, version: str, message: str,
               logger: logging.Logger) -> None:
    """Write error metrics JSON, log the error, and exit with code 1."""
    payload = {
        "version": version,
        "status": "error",
        "error_message": message
    }
    write_metrics(output_path, payload)
    logger.error(message)
    print(json.dumps(payload, indent=2))
    sys.exit(1)


# ─── Config ───────────────────────────────────────────────────────────────────
def load_config(config_path: str, logger: logging.Logger) -> Dict[str, Any]:
    """Load and validate config YAML. Returns config dict."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config YAML must be a key-value mapping.")

    for field, expected_type in REQUIRED_CONFIG_FIELDS.items():
        if field not in config:
            raise ValueError(f"Missing required config field: '{field}'")
        if not isinstance(config[field], expected_type):
            raise ValueError(
                f"Config field '{field}' must be of type {expected_type.__name__}, "
                f"got {type(config[field]).__name__}"
            )

    if config["window"] <= 0:
        raise ValueError(f"Config 'window' must be > 0, got {config['window']}")

    logger.info(f"Config loaded — seed={config['seed']}, window={config['window']}, version={config['version']}")
    return config


# ─── Dataset ──────────────────────────────────────────────────────────────────
def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate CSV dataset. Returns DataFrame."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if os.path.getsize(input_path) == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}")

    if df.empty:
        raise ValueError("CSV file contains no rows.")

    if REQUIRED_CSV_COLUMN not in df.columns:
        raise ValueError(
            f"Required column '{REQUIRED_CSV_COLUMN}' not found. "
            f"Columns present: {list(df.columns)}"
        )

    if df[REQUIRED_CSV_COLUMN].isna().all():
        raise ValueError(f"Column '{REQUIRED_CSV_COLUMN}' contains only NaN values.")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


# ─── Processing ───────────────────────────────────────────────────────────────
def compute_rolling_mean(df: pd.DataFrame, window: int,
                         logger: logging.Logger) -> pd.DataFrame:
    """
    Compute rolling mean on 'close' column.
    First (window-1) rows produce NaN and are excluded from signal computation.
    """
    df = df.copy()
    df["rolling_mean"] = df[REQUIRED_CSV_COLUMN].rolling(window=window, min_periods=window).mean()
    df_clean = df.dropna(subset=["rolling_mean"]).reset_index(drop=True)
    logger.info(
        f"Rolling mean computed (window={window}) — "
        f"{len(df) - len(df_clean)} NaN rows dropped, {len(df_clean)} rows remaining"
    )
    return df_clean


def generate_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """Generate binary signal: 1 if close > rolling_mean, else 0."""
    df = df.copy()
    df["signal"] = (df[REQUIRED_CSV_COLUMN] > df["rolling_mean"]).astype(int)
    logger.info(f"Signal generation complete — signal_rate={df['signal'].mean():.4f}")
    return df


# ─── CLI ──────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV")
    parser.add_argument("--config",   required=True, help="Path to config YAML")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    return parser.parse_args()


# ─── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    """Main pipeline entry point."""
    start_time = time.time()
    args = parse_args()

    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("Job started")
    logger.info(f"  input    : {args.input}")
    logger.info(f"  config   : {args.config}")
    logger.info(f"  output   : {args.output}")
    logger.info(f"  log-file : {args.log_file}")
    logger.info("=" * 60)

    version = "v1"  # default before config is loaded

    # Load config
    try:
        config = load_config(args.config, logger)
        version = config["version"]
    except Exception as e:
        error_exit(args.output, version, f"Config error: {e}", logger)

    # Set seed for reproducibility
    np.random.seed(config["seed"])
    logger.info(f"Random seed set: {config['seed']}")

    # Load dataset
    try:
        df = load_dataset(args.input, logger)
    except Exception as e:
        error_exit(args.output, version, f"Dataset error: {e}", logger)

    # Rolling mean
    try:
        df = compute_rolling_mean(df, config["window"], logger)
    except Exception as e:
        error_exit(args.output, version, f"Rolling mean error: {e}", logger)

    # Signal generation
    try:
        df = generate_signal(df, logger)
    except Exception as e:
        error_exit(args.output, version, f"Signal generation error: {e}", logger)

    # Metrics
    latency_ms = int((time.time() - start_time) * 1000)
    rows_processed = len(df)
    signal_rate = round(float(df["signal"].mean()), 4)

    logger.info("─" * 60)
    logger.info(f"Metrics summary:")
    logger.info(f"  rows_processed : {rows_processed}")
    logger.info(f"  signal_rate    : {signal_rate}")
    logger.info(f"  latency_ms     : {latency_ms}")
    logger.info(f"  seed           : {config['seed']}")
    logger.info(f"  version        : {version}")
    logger.info("─" * 60)

    # Write success metrics
    payload = {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": latency_ms,
        "seed": config["seed"],
        "status": "success"
    }
    write_metrics(args.output, payload)
    logger.info(f"Metrics written to: {args.output}")
    logger.info("Job completed successfully")
    logger.info("=" * 60)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
