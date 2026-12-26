"""Strict Polars CSV parser for daily asset returns."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from app.config import EffectiveSettings
from app.errors import (
    BlankTickerError,
    EmptyFileError,
    InsufficientDataError,
    InvalidDateError,
    MalformedCSVError,
)


@dataclass(frozen=True)
class ReturnsData:
    tickers: list[str]
    returns: np.ndarray
    dates: list[date]


def parse_returns_csv(raw: bytes, settings: EffectiveSettings) -> ReturnsData:
    try:
        df = pl.read_csv(
            raw,
            has_header=True,
            infer_schema=False,
            truncate_ragged_lines=False,
            ignore_errors=False,
        )
    except pl.exceptions.NoDataError as exc:
        raise EmptyFileError("CSV file is empty") from exc
    except pl.exceptions.ComputeError as exc:
        raise MalformedCSVError("Malformed CSV row or encoding") from exc

    if df.width < 2:
        raise BlankTickerError("CSV must contain a date column and at least one ticker column")

    tickers = [str(c).strip() for c in df.columns[1:]]
    if any(t == "" for t in tickers):
        raise BlankTickerError("Ticker header cannot be blank")

    df.columns = ["date"] + tickers
    df = df.with_columns([pl.col(c).str.strip_chars() for c in df.columns])

    all_blank_returns = pl.all_horizontal(
        [pl.col(c).is_null() | (pl.col(c) == "") for c in tickers]
    )
    df = df.filter(~all_blank_returns)

    if df.height < settings.min_observations:
        raise InsufficientDataError(
            f"At least {settings.min_observations} return rows are required; got {df.height}",
            context={"rows": df.height, "required_min": settings.min_observations},
        )

    try:
        dates_expr = df.select(pl.col("date").str.strptime(pl.Date, strict=True))
    except Exception as exc:
        raise InvalidDateError("Dates must be valid ISO YYYY-MM-DD values") from exc
    if dates_expr["date"].null_count() > 0:
        raise InvalidDateError("Dates must be valid ISO YYYY-MM-DD values")
    df = df.with_columns(dates_expr["date"].alias("date")).sort("date")

    try:
        df = df.with_columns([pl.col(c).cast(pl.Float64).alias(c) for c in tickers])
    except Exception as exc:
        raise MalformedCSVError("Malformed numeric return value") from exc

    dates = list(df["date"].to_list())
    returns = df.select(tickers).to_numpy().astype(np.float64, copy=False)
    return ReturnsData(tickers=tickers, returns=returns, dates=dates)
