"""
Feature store: simple persistence layer for time-indexed spectral features.

Supports both local Parquet files and SQLite for development; the interface
can be extended to Postgres for production.
"""
from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path
from typing import Literal

import pandas as pd

logger = logging.getLogger(__name__)

BackendType = Literal["parquet", "sqlite"]


class FeatureStore:
    """
    Lightweight feature store for time-indexed spectral features.

    Args:
        backend: Storage backend (``"parquet"`` or ``"sqlite"``).
        path: Directory (parquet) or file path (sqlite) for storage.
    """

    def __init__(
        self,
        backend: BackendType = "parquet",
        path: str = "data/features",
    ) -> None:
        self.backend = backend
        self.path = Path(path)
        self._init_store()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(self, symbol: str, features_df: pd.DataFrame) -> None:
        """
        Persists a feature DataFrame for a given symbol.

        Args:
            symbol: Trading pair (e.g. ``"BTC_USDT"``), used as the file/table name.
            features_df: DataFrame indexed by timestamp containing feature columns.
        """
        key = self._sanitize_key(symbol)
        if self.backend == "parquet":
            self._save_parquet(key, features_df)
        else:
            self._save_sqlite(key, features_df)

    def load(
        self,
        symbol: str,
        start: pd.Timestamp | None = None,
        end: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """
        Loads stored features for a symbol, optionally filtered by time range.

        Args:
            symbol: Trading pair.
            start: Inclusive start timestamp filter (optional).
            end: Inclusive end timestamp filter (optional).

        Returns:
            DataFrame of features, or an empty DataFrame if no data found.
        """
        key = self._sanitize_key(symbol)
        if self.backend == "parquet":
            df = self._load_parquet(key)
        else:
            df = self._load_sqlite(key)

        if df.empty:
            return df

        if start is not None:
            df = df[df.index >= pd.Timestamp(start)]
        if end is not None:
            df = df[df.index <= pd.Timestamp(end)]
        return df

    def latest(self, symbol: str) -> pd.Series | None:
        """
        Returns the most recent feature row for a symbol.

        Args:
            symbol: Trading pair.

        Returns:
            The last row as a Series, or None if no data exists.
        """
        df = self.load(symbol)
        if df.empty:
            return None
        return df.iloc[-1]

    # ------------------------------------------------------------------
    # Parquet backend
    # ------------------------------------------------------------------

    def _save_parquet(self, key: str, df: pd.DataFrame) -> None:
        file_path = self.path / f"{key}.parquet"
        if file_path.exists():
            existing = pd.read_parquet(file_path)
            df = pd.concat([existing, df])
            df = df[~df.index.duplicated(keep="last")]
            df = df.sort_index()
        df.to_parquet(file_path)
        logger.debug("Saved %d rows to %s", len(df), file_path)

    def _load_parquet(self, key: str) -> pd.DataFrame:
        file_path = self.path / f"{key}.parquet"
        if not file_path.exists():
            return pd.DataFrame()
        return pd.read_parquet(file_path)

    # ------------------------------------------------------------------
    # SQLite backend
    # ------------------------------------------------------------------

    def _save_sqlite(self, key: str, df: pd.DataFrame) -> None:
        table = f"features_{key}"
        df = df.copy()
        df.index.name = "timestamp"
        df = df.reset_index()
        with sqlite3.connect(str(self.path)) as conn:
            df.to_sql(table, conn, if_exists="append", index=False)
        logger.debug("Saved %d rows to SQLite table '%s'", len(df), table)

    def _load_sqlite(self, key: str) -> pd.DataFrame:
        table = f"features_{key}"
        if not self.path.exists():
            return pd.DataFrame()
        try:
            with sqlite3.connect(str(self.path)) as conn:
                df = pd.read_sql(
                    f"SELECT * FROM {table} ORDER BY timestamp",  # noqa: S608
                    conn,
                    parse_dates=["timestamp"],
                    index_col="timestamp",
                )
            return df
        except Exception:
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sanitize_key(self, symbol: str) -> str:
        """Converts a symbol like ``BTC/USDT`` to a safe file/table key.

        Only allows alphanumeric characters and underscores to prevent
        SQL injection and invalid file system names.
        """
        import re
        key = symbol.replace("/", "_").replace("-", "_").lower()
        key = re.sub(r"[^a-z0-9_]", "", key)
        if not key:
            raise ValueError(f"Symbol '{symbol}' produced an empty sanitized key.")
        return key

    def _init_store(self) -> None:
        if self.backend == "parquet":
            self.path.mkdir(parents=True, exist_ok=True)
        # SQLite: parent directory must exist
        elif self.backend == "sqlite":
            self.path.parent.mkdir(parents=True, exist_ok=True)
