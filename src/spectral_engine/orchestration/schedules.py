"""
Cron-like scheduler for the CMSDE pipeline.

Uses the ``schedule`` library to run ``run_hourly_pipeline`` on a configurable
interval.  Can be started as a standalone process or imported by a process
manager.

Install the optional dependency: ``pip install schedule``
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).parent.parent.parent.parent.parent / "configs" / "data_sources.yaml"

PIPELINE_INTERVAL_MINUTES: int = 60
USE_YFINANCE: bool = True  # Toggle to False for live ccxt feeds


def _load_scheduled_symbols() -> list[str]:
    """Loads the list of symbols to schedule from configs/data_sources.yaml."""
    try:
        with open(_CONFIG_PATH) as f:
            config = yaml.safe_load(f)
        symbols: list[str] = []
        for exchange_name, exchange_cfg in config.get("exchanges", {}).items():
            if exchange_cfg.get("enabled", False):
                symbols.extend(exchange_cfg.get("symbols", []))
        # De-duplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for s in symbols:
            if s not in seen:
                seen.add(s)
                unique.append(s)
        return unique if unique else ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    except Exception as exc:
        logger.warning("Could not load symbols from config (%s); using defaults.", exc)
        return ["BTC/USDT", "ETH/USDT", "SOL/USDT"]


def _run_all_pipelines() -> None:
    """Runs the hourly pipeline for every configured symbol."""
    from spectral_engine.orchestration.jobs import run_hourly_pipeline

    for symbol in _load_scheduled_symbols():
        try:
            run_hourly_pipeline(symbol=symbol, use_yfinance=USE_YFINANCE)
        except Exception:
            logger.exception("Pipeline failed for symbol %s", symbol)


def start_scheduler() -> None:
    """
    Starts the blocking scheduler loop.

    Registers the hourly pipeline job and blocks until interrupted.
    Requires the ``schedule`` package (``pip install schedule``).

    Raises:
        ImportError: If ``schedule`` is not installed.
    """
    try:
        import schedule  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "Install 'schedule' to use the scheduler: pip install schedule"
        ) from exc

    logger.info(
        "Scheduler starting. Running pipeline every %d minutes for: %s",
        PIPELINE_INTERVAL_MINUTES,
        _load_scheduled_symbols(),
    )

    schedule.every(PIPELINE_INTERVAL_MINUTES).minutes.do(_run_all_pipelines)

    # Run immediately on startup
    _run_all_pipelines()

    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    start_scheduler()
