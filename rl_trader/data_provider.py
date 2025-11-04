"""Utilities for loading market data and engineering features."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


def load_ohlcv_csv(path: str, parse_dates: bool = True, tz: Optional[str] = None) -> pd.DataFrame:
    """Load OHLCV data from a CSV file."""

    csv_path = pathlib.Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot find data file at {csv_path}")

    df = pd.read_csv(csv_path)
    column_map = {
        "datetime": "date",
        "timestamp": "date",
    }

    rename_candidates = {}
    for col in df.columns:
        base = column_map.get(col, None)
        if base:
            rename_candidates[col] = base
        for field in ("open", "high", "low", "close", "volume"):
            if col.lower().startswith(f"{field}_"):
                rename_candidates[col] = field

    if rename_candidates:
        df = df.rename(columns=rename_candidates)

    if parse_dates:
        date_col = "date" if "date" in df.columns else None
        if not date_col:
            for candidate in ("time", "timestamp", "datetime"):
                if candidate in df.columns:
                    date_col = candidate
                    break
        if date_col:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.sort_values(date_col).set_index(date_col)
            if tz:
                df.index = df.index.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
        else:
            df = df.sort_index()
    else:
        df = df.sort_index()

    return df


def add_base_features(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """Derive basic features required by the trading environment."""

    augmented = df.copy()
    augmented["log_return"] = np.log(augmented[price_col]).diff().fillna(0.0)
    augmented["return"] = augmented[price_col].pct_change().fillna(0.0)
    augmented["volatility_14"] = augmented["log_return"].rolling(14).std().fillna(0.0)
    augmented["volatility_30"] = augmented["log_return"].rolling(30).std().fillna(0.0)
    augmented["momentum_14"] = augmented[price_col].pct_change(14).fillna(0.0)
    augmented["momentum_30"] = augmented[price_col].pct_change(30).fillna(0.0)
    augmented["rolling_mean_14"] = augmented[price_col].rolling(14).mean().bfill()
    augmented["rolling_mean_30"] = augmented[price_col].rolling(30).mean().bfill()
    augmented["price_distance_14"] = (augmented[price_col] / augmented["rolling_mean_14"] - 1.0).fillna(0.0)
    augmented["price_distance_30"] = (augmented[price_col] / augmented["rolling_mean_30"] - 1.0).fillna(0.0)
    augmented["rolling_min_30"] = augmented[price_col].rolling(30).min().bfill()
    augmented["rolling_max_30"] = augmented[price_col].rolling(30).max().bfill()
    augmented["normalised_price"] = (
        (augmented[price_col] - augmented["rolling_min_30"])
        / (augmented["rolling_max_30"] - augmented["rolling_min_30"]).replace(0, np.nan)
    ).fillna(0.5)

    augmented = augmented.replace([np.inf, -np.inf], 0.0)
    return augmented


def add_advanced_features(
    df: pd.DataFrame,
    price_col: str = "close",
    high_col: str = "high",
    low_col: str = "low",
    volume_col: str = "volume",
) -> pd.DataFrame:
    """Add richer technical indicators (RSI, MACD, ATR, OBV, Bollinger)."""

    out = df.copy()
    price = out[price_col]

    # Relative Strength Index
    delta = price.diff().fillna(0.0)
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema_fast = price.ewm(span=12, adjust=False).mean()
    ema_slow = price.ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    out["macd"] = macd.fillna(0.0)
    out["macd_signal"] = macd_signal.fillna(0.0)
    out["macd_hist"] = (macd - macd_signal).fillna(0.0)

    # Average True Range
    if {high_col, low_col}.issubset(out.columns):
        high = out[high_col]
        low = out[low_col]
        prev_close = price.shift(1)
        tr_components = pd.concat(
            [
                (high - low).abs(),
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        )
        true_range = tr_components.max(axis=1)
        out["atr_14"] = true_range.rolling(14).mean().bfill().fillna(0.0)
    else:
        out["atr_14"] = 0.0

    # Bollinger Bands (20, 2)
    rolling_mean = price.rolling(20).mean()
    rolling_std = price.rolling(20).std()
    out["bollinger_mid"] = rolling_mean.bfill().fillna(price)
    out["bollinger_upper"] = (rolling_mean + 2 * rolling_std).bfill().fillna(price)
    out["bollinger_lower"] = (rolling_mean - 2 * rolling_std).bfill().fillna(price)
    out["bollinger_width"] = (out["bollinger_upper"] - out["bollinger_lower"]).fillna(0.0)

    # On Balance Volume
    if volume_col in out.columns:
        volume = out[volume_col].fillna(0.0)
        direction = np.sign(price.diff().fillna(0.0))
        out["obv"] = (direction * volume).cumsum()
    else:
        out["obv"] = 0.0

    return out


def add_multi_timeframe_features(
    df: pd.DataFrame,
    price_col: str = "close",
    return_col: str = "return",
    log_return_col: str = "log_return",
) -> pd.DataFrame:
    """Introduce multi-horizon returns and realised volatility measures."""

    out = df.copy()
    horizons = {
        "6h": 6,
        "12h": 12,
        "24h": 24,
        "72h": 72,
        "168h": 168,
    }

    for label, window in horizons.items():
        out[f"return_{label}"] = out[price_col].pct_change(window).fillna(0.0)
        out[f"log_return_{label}"] = out[log_return_col].rolling(window).sum().fillna(0.0)
        realised_vol = (
            out[log_return_col].rolling(window).apply(lambda arr: np.sqrt(np.sum(np.square(arr))), raw=True)
        )
        out[f"realised_vol_{label}"] = realised_vol.fillna(0.0)
        out[f"zscore_price_{label}"] = (
            (out[price_col] - out[price_col].rolling(window).mean())
            / out[price_col].rolling(window).std().replace(0, np.nan)
        ).fillna(0.0)

    out["rolling_max_168"] = out[price_col].rolling(168).max().bfill()
    out["rolling_min_168"] = out[price_col].rolling(168).min().bfill()
    range_168 = (out["rolling_max_168"] - out["rolling_min_168"]).replace(0.0, np.nan)
    out["range_position_168"] = ((out[price_col] - out["rolling_min_168"]) / range_168).fillna(0.5)

    return out


def heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Heikin-Ashi candles from classic OHLC."""

    ha = pd.DataFrame(index=df.index)
    ha["ha_close"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    ha["ha_open"] = ha["ha_close"].copy()
    ha["ha_high"] = df[["high", "low", "close"]].max(axis=1)
    ha["ha_low"] = df[["high", "low", "close"]].min(axis=1)

    ha_prev_open = ha["ha_open"].shift(1)
    ha_prev_close = ha["ha_close"].shift(1)
    ha.loc[:, "ha_open"] = np.where(
        ha_prev_open.isna(),
        (df["open"] + df["close"]) / 2.0,
        (ha_prev_open + ha_prev_close) / 2.0,
    )
    ha["ha_high"] = pd.concat([df["high"], ha["ha_open"], ha["ha_close"]], axis=1).max(axis=1)
    ha["ha_low"] = pd.concat([df["low"], ha["ha_open"], ha["ha_close"]], axis=1).min(axis=1)
    return ha


def alma(series: pd.Series, length: int, offset: float, sigma: float) -> pd.Series:
    """Compute the Arnaud Legoux Moving Average (ALMA)."""

    if length <= 0:
        raise ValueError("ALMA length must be positive.")
    m = offset * (length - 1)
    s = length / sigma if sigma != 0 else length
    weights = np.exp(-((np.arange(length) - m) ** 2) / (2 * (s ** 2)))
    weights /= weights.sum()

    def _apply(window: np.ndarray) -> float:
        return float(np.dot(window, weights))

    return series.rolling(length).apply(_apply, raw=True).fillna(method="bfill")



def add_cauchy_indicator_features(
    df: pd.DataFrame,
    len_cauchy: int = 20,
    alpha: float = 2.0,
    alma_length: int = 14,
    alma_offset: float = 1.29,
    alma_sigma: float = 3.0,
) -> pd.DataFrame:
    """Add features inspired by the Cauchy/ALMA TradingView indicator."""

    if len_cauchy <= 1:
        raise ValueError("len_cauchy must be greater than 1")

    prices = df["close"]
    w = alpha / (len_cauchy - 1)
    offsets = np.array([1.0 / (1.0 + ((i - (len_cauchy - 1) / 2) / w) ** 2) for i in range(len_cauchy)])
    weights = offsets / offsets.sum()

    def _cauchy(window: np.ndarray) -> float:
        return float(np.dot(window, weights))

    cauchy_ma = prices.rolling(len_cauchy).apply(_cauchy, raw=True).bfill()

    ha = heikin_ashi(df)
    ha_close = ha["ha_close"]

    alma_fast = alma(ha_close, alma_length, alma_offset, alma_sigma)
    alma_fast1 = alma(ha_close, alma_length, alma_offset, alma_sigma + 1)
    alma_fast2 = alma(ha_close, alma_length, alma_offset, alma_sigma + 2)
    alma_fast3 = alma(ha_close, alma_length, alma_offset, alma_sigma + 3)
    alma_slow = alma(ha_close, 3, 1.29, 4)

    buy_signal = (alma_fast > alma_fast.shift(1)) & (alma_fast.shift(1) < alma_fast.shift(2))
    sell_signal = (alma_fast < alma_fast.shift(1)) & (alma_fast.shift(1) > alma_fast.shift(2))

    enriched = df.copy()
    enriched["cauchy_ma"] = cauchy_ma
    enriched["alma_fast"] = alma_fast
    enriched["alma_fast1"] = alma_fast1
    enriched["alma_fast2"] = alma_fast2
    enriched["alma_fast3"] = alma_fast3
    enriched["alma_slow"] = alma_slow
    enriched["cauchy_buy"] = buy_signal.astype(float)
    enriched["cauchy_sell"] = sell_signal.astype(float)
    enriched["alma_fast_slope"] = alma_fast.diff().fillna(0.0)
    enriched["alma_fast_curvature"] = alma_fast.diff().diff().fillna(0.0)

    return enriched



@dataclass
class DataSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def time_split(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
) -> DataSplits:
    """Split dataframe into contiguous train/validation/test partitions."""

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1.")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be < 1.")

    n = len(df)
    idx_train = int(n * train_ratio)
    idx_val = idx_train + int(n * validation_ratio)

    train = df.iloc[:idx_train].copy()
    validation = df.iloc[idx_train:idx_val].copy()
    test = df.iloc[idx_val:].copy()

    return DataSplits(train=train, validation=validation, test=test)


def prepare_dataframe(
    df: pd.DataFrame,
    price_column: str = "close",
    standardise: bool = True,
    include_advanced: bool = True,
    include_multi_timeframe: bool = True,
    include_cauchy: bool = True,
) -> pd.DataFrame:
    """Add features and optionally standardise them."""

    enriched = add_base_features(df, price_col=price_column)
    if include_advanced:
        enriched = add_advanced_features(enriched, price_col=price_column)
    if include_multi_timeframe:
        enriched = add_multi_timeframe_features(
            enriched,
            price_col=price_column,
            return_col="return",
            log_return_col="log_return",
        )
    if include_cauchy:
        enriched = add_cauchy_indicator_features(enriched)

    feature_cols = [
        c
        for c in enriched.columns
        if c
        not in {
            "open",
            "high",
            "low",
            "close",
            "volume",
            "return",
            "rolling_max_168",
            "rolling_min_168",
        }
    ]

    if standardise:
        for column in feature_cols:
            mu = enriched[column].mean()
            sigma = enriched[column].std()
            if sigma == 0 or np.isnan(sigma):
                continue
            enriched[column] = (enriched[column] - mu) / sigma

    return enriched
