"""
ccxt Binance OHLCV fetcher with automatic pagination and disk caching.

Returns candles in Jesse format:
  ndarray shape (N, 6): [timestamp_ms, open, close, high, low, volume]

Column mapping:
  ccxt returns  [timestamp, open, high, low, close, volume]
  Jesse expects [timestamp, open, close, high, low, volume]

Caching
-------
Candles are saved to data/cache/<symbol>_<timeframe>_<since_date>.npy on first
download.  Subsequent calls with the same arguments load from disk in ~10ms
instead of making hundreds of API calls.

Pass refresh=True to force a fresh download and overwrite the cache.
"""

import datetime
import os

import numpy as np


CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")


def _cache_path(symbol: str, timeframe: str, since_ms: int) -> str:
    safe_symbol = symbol.replace("/", "-")
    since_date  = datetime.datetime.fromtimestamp(
        since_ms / 1000, tz=datetime.timezone.utc
    ).strftime("%Y%m%d")
    filename = f"{safe_symbol}_{timeframe}_{since_date}.npy"
    return os.path.join(CACHE_DIR, filename)


def _raw_fetch(symbol: str, timeframe: str, since_ms: int,
               exchange, limit: int) -> np.ndarray:
    """Download all bars from Binance with ccxt pagination. No sleep needed —
    ccxt's enableRateLimit=True handles throttling automatically."""
    all_bars: list = []
    since = since_ms

    while True:
        bars = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        if not bars:
            break
        all_bars.extend(bars)
        n = len(all_bars)
        # Progress indicator for large downloads
        if n % 50_000 == 0 and n > 0:
            print(f"    … {n:,} bars fetched", flush=True)
        if len(bars) < limit:
            break
        since = bars[-1][0] + 1

    if not all_bars:
        return np.empty((0, 6), dtype=float)

    # ccxt column order: [ts, open, high, low, close, volume]
    # Jesse column order: [ts, open, close, high, low, volume]
    arr = np.array(all_bars, dtype=float)
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0]   # timestamp_ms
    out[:, 1] = arr[:, 1]   # open
    out[:, 2] = arr[:, 4]   # close  (ccxt col 4)
    out[:, 3] = arr[:, 2]   # high   (ccxt col 2)
    out[:, 4] = arr[:, 3]   # low    (ccxt col 3)
    out[:, 5] = arr[:, 5]   # volume
    return out


def fetch_candles(
    symbol:    str,
    timeframe: str,
    since_ms:  int,
    exchange=None,
    limit:     int  = 1000,
    refresh:   bool = False,
) -> np.ndarray:
    """
    Download all OHLCV candles from Binance via ccxt, with disk caching.

    First call: downloads from Binance and saves to data/cache/.
    Subsequent calls: loads from disk (instant).

    Parameters
    ----------
    symbol    : Binance pair, e.g. "BTC/USDT"
    timeframe : ccxt timeframe string, e.g. "4h", "15m", "5m"
    since_ms  : start timestamp in milliseconds (UTC)
    exchange  : optional pre-built ccxt exchange instance
    limit     : bars per request (Binance max = 1000)
    refresh   : if True, ignore cache and re-download from Binance

    Returns
    -------
    ndarray shape (N, 6) in Jesse column order:
      [timestamp_ms, open, close, high, low, volume]
    """
    cache_file = _cache_path(symbol, timeframe, since_ms)

    if not refresh and os.path.exists(cache_file):
        candles = np.load(cache_file)
        print(f"    loaded {len(candles):,} bars from cache  ({os.path.basename(cache_file)})")
        return candles

    # Cache miss — download from Binance
    try:
        import ccxt
    except ImportError:
        raise ImportError("ccxt not installed — run: pip install ccxt")

    if exchange is None:
        exchange = ccxt.binance({"enableRateLimit": True})

    candles = _raw_fetch(symbol, timeframe, since_ms, exchange, limit)

    if len(candles) > 0:
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(cache_file, candles)
        print(f"    cached {len(candles):,} bars → {os.path.basename(cache_file)}")

    return candles


def ms_from_date(year: int, month: int, day: int) -> int:
    """Return UTC midnight timestamp in milliseconds for a calendar date."""
    dt = datetime.datetime(year, month, day, tzinfo=datetime.timezone.utc)
    return int(dt.timestamp() * 1000)
