"""Strict Polars CSV parser for daily asset returns."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from app.config import EffectiveSettings
from app.errors import (
    BlankTickerError,
    DuplicateTickerError,
    EmptyFileError,
    IncompleteDataError,
    InsufficientDataError,
    InvalidDateError,
    InvalidNumericError,
    LimitExceededError,
    MalformedCSVError,
    NonFiniteValueError,
)

DUP_SUFFIX = re.compile(r"_duplicated_\d+$")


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
    except pl.exceptions.DuplicateError as exc:
        raise DuplicateTickerError("Duplicate ticker header detected") from exc
    except pl.exceptions.ComputeError as exc:
        raise MalformedCSVError("Malformed CSV row or encoding") from exc

    if df.width < 2:
        raise BlankTickerError("CSV must contain a date column and at least one ticker column")

    raw_tickers = [str(c) for c in df.columns[1:]]
    if any(DUP_SUFFIX.search(name) for name in raw_tickers):
        raise DuplicateTickerError(
            "Duplicate ticker header detected (Polars reserved _duplicated_N suffix)"
        )

    tickers = [name.strip() for name in raw_tickers]
    if any(t == "" for t in tickers):
        raise BlankTickerError("Ticker header cannot be blank")
    if len(set(tickers)) != len(tickers):
        raise DuplicateTickerError("Duplicate ticker header after trimming whitespace")
    if len(tickers) > settings.max_assets:
        raise LimitExceededError(
            f"Too many assets: {len(tickers)} > {settings.max_assets}",
            context={
                "limit_name": "max_assets",
                "observed": len(tickers),
                "allowed": settings.max_assets,
            },
        )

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
    if df.height > settings.max_observations:
        raise LimitExceededError(
            f"Too many observations: {df.height} > {settings.max_observations}",
            context={
                "limit_name": "max_observations",
                "observed": df.height,
                "allowed": settings.max_observations,
            },
        )
    cells = len(tickers) * df.height
    if cells > settings.max_cells:
        raise LimitExceededError(
            f"Too many cells: {cells} > {settings.max_cells}",
            context={
                "limit_name": "max_cells",
                "observed": cells,
                "allowed": settings.max_cells,
            },
        )

    nulls = df.null_count().row(0)
    bad = {c: int(n) for c, n in zip(df.columns, nulls, strict=True) if n > 0}
    if bad:
        raise IncompleteDataError("CSV contains empty/missing cells", context={"columns": bad})
    for c in df.columns:
        if df.select((pl.col(c) == "").any()).item():
            raise IncompleteDataError("CSV contains empty cells", context={"column": c})

    try:
        date_series = df.select(pl.col("date").str.strptime(pl.Date, strict=True))["date"]
    except Exception as exc:
        raise InvalidDateError("Dates must be valid ISO YYYY-MM-DD values") from exc
    if date_series.null_count() > 0:
        raise InvalidDateError("Dates must be valid ISO YYYY-MM-DD values")
    if date_series.n_unique() != df.height:
        raise InvalidDateError("Duplicate dates are not allowed")
    df = df.with_columns(date_series.alias("date")).sort("date")

    bad_numeric: dict[str, int] = {}
    violations: list[dict[str, str]] = []
    for ticker in tickers:
        casted = df.select(pl.col(ticker).cast(pl.Float64, strict=False).alias("v"))["v"]
        null_count = int(casted.is_null().sum())
        if null_count:
            bad_numeric[ticker] = null_count
            continue
        if not bool(casted.is_finite().all()):
            bad_df = pl.DataFrame({"date": df["date"], "v": casted}).filter(
                ~pl.col("v").is_finite()
            )
            for row in bad_df.iter_rows(named=True):
                val = row["v"]
                if isinstance(val, float) and math.isnan(val):
                    kind = "NaN"
                elif val > 0:
                    kind = "Infinity"
                else:
                    kind = "-Infinity"
                violations.append({"ticker": ticker, "date": str(row["date"]), "kind": kind})

    if bad_numeric:
        raise InvalidNumericError(
            "Non-numeric values in return columns", context={"columns": bad_numeric}
        )
    if violations:
        summary = "; ".join(
            f"{v['kind']} at ticker '{v['ticker']}', date '{v['date']}'" for v in violations[:5]
        )
        raise NonFiniteValueError(
            f"NaN/Infinity values are not allowed in returns: {summary}",
            context={"violations": violations[:10], "total_violations": len(violations)},
        )

    df = df.with_columns([pl.col(c).cast(pl.Float64).alias(c) for c in tickers])
    dates = list(df["date"].to_list())
    returns = df.select(tickers).to_numpy().astype(np.float64, copy=False)
    return ReturnsData(tickers=tickers, returns=returns, dates=dates)
