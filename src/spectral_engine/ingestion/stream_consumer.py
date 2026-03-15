"""
WebSocket stream consumer for real-time OHLCV data ingestion.

Provides a mock/framework implementation that can be wired to a live
exchange WebSocket (e.g., Binance streams) with minimal changes.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from datetime import datetime, timezone
from typing import AsyncIterator, Callable, Deque

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# OHLCV data class
# ---------------------------------------------------------------------------

class OHLCVCandle:
    """Represents a single OHLCV candle."""

    __slots__ = ("timestamp", "open", "high", "low", "close", "volume", "symbol")

    def __init__(
        self,
        timestamp: datetime,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        symbol: str = "BTC/USDT",
    ) -> None:
        self.timestamp = timestamp
        self.open = open
        self.high = high
        self.low = low
        self.close = close
        self.volume = volume
        self.symbol = symbol

    def to_dict(self) -> dict:
        """Serialises the candle to a plain dictionary."""
        return {
            "date": self.timestamp,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }


# ---------------------------------------------------------------------------
# Mock stream consumer
# ---------------------------------------------------------------------------

class MockStreamConsumer:
    """
    A mock WebSocket-style stream consumer for real-time OHLCV data.

    Replays candles from a seed DataFrame at the configured playback speed,
    making it easy to develop and test without a live exchange connection.

    Args:
        seed_df: Historical OHLCV DataFrame to replay (must contain ``date``,
            ``open``, ``high``, ``low``, ``close``, ``volume`` columns).
        symbol: Instrument symbol (e.g. ``"BTC/USDT"``).
        interval_s: Seconds to wait between emitted candles in mock mode.
        buffer_size: Maximum number of candles kept in the in-memory buffer.
    """

    def __init__(
        self,
        seed_df: pd.DataFrame,
        symbol: str = "BTC/USDT",
        interval_s: float = 0.1,
        buffer_size: int = 1000,
    ) -> None:
        self._df = seed_df.reset_index(drop=True)
        self.symbol = symbol
        self.interval_s = interval_s
        self._buffer: Deque[OHLCVCandle] = deque(maxlen=buffer_size)
        self._callbacks: list[Callable[[OHLCVCandle], None]] = []
        self._running = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def subscribe(self, callback: Callable[[OHLCVCandle], None]) -> None:
        """Registers a callback that is called for every new candle."""
        self._callbacks.append(callback)

    def get_buffer_df(self) -> pd.DataFrame:
        """Returns candles currently in the buffer as a DataFrame."""
        if not self._buffer:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        return pd.DataFrame([c.to_dict() for c in self._buffer])

    async def stream(self) -> AsyncIterator[OHLCVCandle]:
        """
        Async generator that yields candles one at a time.

        Yields:
            OHLCVCandle instances replayed from the seed DataFrame.
        """
        self._running = True
        for _, row in self._df.iterrows():
            if not self._running:
                break
            candle = self._row_to_candle(row)
            self._buffer.append(candle)
            for cb in self._callbacks:
                try:
                    cb(candle)
                except Exception:
                    logger.exception("Error in stream callback")
            yield candle
            await asyncio.sleep(self.interval_s)

    def stop(self) -> None:
        """Signals the stream to stop after the current candle."""
        self._running = False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _row_to_candle(self, row: pd.Series) -> OHLCVCandle:
        ts = row.get("date") or row.get("timestamp")
        if not isinstance(ts, datetime):
            ts = pd.to_datetime(ts).to_pydatetime().replace(tzinfo=timezone.utc)
        return OHLCVCandle(
            timestamp=ts,
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=float(row["volume"]),
            symbol=self.symbol,
        )


# ---------------------------------------------------------------------------
# WebSocket consumer stub (wire to real exchange later)
# ---------------------------------------------------------------------------

class WebSocketStreamConsumer:
    """
    Production WebSocket consumer stub.

    Override ``_parse_message`` to handle the specific message format of
    your chosen exchange.  The ``stream`` async generator can be plugged
    directly into the same downstream pipeline as ``MockStreamConsumer``.

    Args:
        url: WebSocket endpoint URL.
        symbol: Instrument symbol.
        buffer_size: In-memory ring buffer capacity.
    """

    def __init__(
        self,
        url: str,
        symbol: str = "BTC/USDT",
        buffer_size: int = 1000,
    ) -> None:
        self.url = url
        self.symbol = symbol
        self._buffer: Deque[OHLCVCandle] = deque(maxlen=buffer_size)

    async def stream(self) -> AsyncIterator[OHLCVCandle]:
        """
        Async generator that connects to the WebSocket and yields candles.

        Requires ``websockets`` package (not listed in default requirements).
        Raises ``ImportError`` if ``websockets`` is not installed.
        """
        try:
            import websockets  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "Install 'websockets' to use WebSocketStreamConsumer: "
                "pip install websockets"
            ) from exc

        async with websockets.connect(self.url) as ws:
            logger.info("WebSocket connected: %s", self.url)
            async for raw in ws:
                candle = self._parse_message(raw)
                if candle is not None:
                    self._buffer.append(candle)
                    yield candle

    def _parse_message(self, raw: str) -> OHLCVCandle | None:
        """
        Parses a raw WebSocket message into an OHLCVCandle.

        Override this method for your exchange's message format.

        Args:
            raw: Raw WebSocket message string.

        Returns:
            OHLCVCandle if the message contains a closed candle, else None.
        """
        try:
            msg = json.loads(raw)
            # Example: Binance kline stream format
            k = msg.get("k", {})
            if not k.get("x", False):   # Only emit on candle close
                return None
            return OHLCVCandle(
                timestamp=datetime.fromtimestamp(k["t"] / 1000, tz=timezone.utc),
                open=float(k["o"]),
                high=float(k["h"]),
                low=float(k["l"]),
                close=float(k["c"]),
                volume=float(k["v"]),
                symbol=self.symbol,
            )
        except (KeyError, ValueError, json.JSONDecodeError):
            logger.warning("Failed to parse WebSocket message: %s", raw[:200])
            return None
