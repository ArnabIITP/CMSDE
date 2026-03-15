"""
Prometheus metric wrappers for the CMSDE.

Provides lightweight wrappers around the ``prometheus_client`` library.
Falls back to no-op stubs if ``prometheus_client`` is not installed so
that the rest of the application can import this module unconditionally.

Install the optional dependency: ``pip install prometheus-client``
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Generator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Try to import prometheus_client; fall back to no-op stubs
# ---------------------------------------------------------------------------
try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server  # type: ignore[import]
    _PROMETHEUS_AVAILABLE = True
except ImportError:
    _PROMETHEUS_AVAILABLE = False
    logger.debug("prometheus_client not installed; metrics will be no-ops.")


class _NoOpMetric:
    """No-op stub for Counter/Gauge/Histogram when prometheus_client is absent."""

    def inc(self, *args, **kwargs) -> None:  # noqa: D401
        pass

    def dec(self, *args, **kwargs) -> None:
        pass

    def set(self, *args, **kwargs) -> None:
        pass

    def observe(self, *args, **kwargs) -> None:
        pass

    def labels(self, *args, **kwargs) -> "_NoOpMetric":
        return self

    def time(self):
        return _NoOpContext()


class _NoOpContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def _make_counter(name: str, description: str, labels: list[str] | None = None) -> object:
    if _PROMETHEUS_AVAILABLE:
        return Counter(name, description, labels or [])
    return _NoOpMetric()


def _make_gauge(name: str, description: str, labels: list[str] | None = None) -> object:
    if _PROMETHEUS_AVAILABLE:
        return Gauge(name, description, labels or [])
    return _NoOpMetric()


def _make_histogram(
    name: str,
    description: str,
    labels: list[str] | None = None,
    buckets: tuple[float, ...] | None = None,
) -> object:
    kwargs = {}
    if buckets:
        kwargs["buckets"] = buckets
    if _PROMETHEUS_AVAILABLE:
        return Histogram(name, description, labels or [], **kwargs)
    return _NoOpMetric()


# ---------------------------------------------------------------------------
# Application metrics
# ---------------------------------------------------------------------------

pipeline_runs_total = _make_counter(
    "cmsde_pipeline_runs_total",
    "Total number of hourly pipeline runs",
    ["symbol", "status"],
)

pipeline_duration_seconds = _make_histogram(
    "cmsde_pipeline_duration_seconds",
    "Duration of the full hourly pipeline in seconds",
    ["symbol"],
    buckets=(0.5, 1, 2, 5, 10, 30, 60, 120),
)

regime_label_gauge = _make_gauge(
    "cmsde_regime_label",
    "Current regime label (0=Trend, 1=Mean-Reverting, 2=Transition)",
    ["symbol"],
)

regime_confidence_gauge = _make_gauge(
    "cmsde_regime_confidence",
    "Current regime prediction confidence",
    ["symbol"],
)

api_request_duration_seconds = _make_histogram(
    "cmsde_api_request_duration_seconds",
    "API endpoint response time in seconds",
    ["endpoint", "method"],
)

changepoints_detected_total = _make_counter(
    "cmsde_changepoints_detected_total",
    "Total number of changepoints detected",
    ["symbol"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@contextmanager
def timed_pipeline(symbol: str) -> Generator[None, None, None]:
    """
    Context manager that tracks pipeline duration and increments run counters.

    Usage::

        with timed_pipeline("BTC/USDT"):
            run_hourly_pipeline(...)

    Args:
        symbol: Trading pair label for the metric.
    """
    start = time.perf_counter()
    status = "success"
    try:
        yield
    except Exception:
        status = "error"
        raise
    finally:
        elapsed = time.perf_counter() - start
        pipeline_runs_total.labels(symbol=symbol, status=status).inc()
        pipeline_duration_seconds.labels(symbol=symbol).observe(elapsed)


def start_metrics_server(port: int = 9090) -> None:
    """
    Starts the Prometheus HTTP metrics exposition server.

    Args:
        port: Port to expose metrics on (default: 9090).

    Raises:
        ImportError: If ``prometheus_client`` is not installed.
    """
    if not _PROMETHEUS_AVAILABLE:
        raise ImportError(
            "Install 'prometheus-client' to expose metrics: pip install prometheus-client"
        )
    start_http_server(port)
    logger.info("Prometheus metrics server started on port %d", port)
