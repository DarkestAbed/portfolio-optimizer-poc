from datetime import date
from pathlib import Path

import numpy as np
import pytest

from app.config import EffectiveSettings
from app.domain.csv_parser import parse_returns_csv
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


def test_sample_csv_parses_with_header_as_tickers():
    raw = (Path(__file__).parents[1] / "fixtures" / "returns.csv").read_bytes()
    data = parse_returns_csv(raw, EffectiveSettings())
    assert len(data.tickers) == 12
    assert data.tickers[0] == "SPY US Equity"
    assert data.tickers[-1] == "CEMB US Equity"
    assert data.returns.shape == (501, 12)
    assert data.returns.dtype == np.float64
    assert data.dates[0] == date(2023, 5, 16)
    assert data.dates[-1] == date(2025, 5, 14)


def test_blank_first_header_cell_is_date_column_not_ticker():
    raw = b",A,B\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n"
    data = parse_returns_csv(raw, EffectiveSettings(min_observations=2))
    assert data.tickers == ["A", "B"]
    np.testing.assert_allclose(data.returns, [[0.1, 0.2], [0.3, 0.4]])


def test_whitespace_bom_crlf_blank_return_row_and_unsorted_dates_accepted():
    raw = (
        "\ufeff Date , A , B \r\n,,\r\n 2024-01-02 , 0.3 , 0.4 \r\n 2024-01-01 , 0.1 , 0.2 \r\n"
    ).encode()
    data = parse_returns_csv(raw, EffectiveSettings(min_observations=2))
    assert data.tickers == ["A", "B"]
    assert data.dates == [date(2024, 1, 1), date(2024, 1, 2)]
    np.testing.assert_allclose(data.returns, [[0.1, 0.2], [0.3, 0.4]])


def test_empty_file_raises_empty_file_error():
    with pytest.raises(EmptyFileError) as exc:
        parse_returns_csv(b"", EffectiveSettings())
    assert exc.value.status_code == 422


def test_header_only_raises_insufficient_data():
    with pytest.raises(InsufficientDataError) as exc:
        parse_returns_csv(b"date,A,B\n", EffectiveSettings())
    assert exc.value.status_code == 422


def test_garbage_raises_blank_ticker_error():
    with pytest.raises(BlankTickerError) as exc:
        parse_returns_csv(b"hello world", EffectiveSettings())
    assert exc.value.code == "blank_ticker"


def _small():
    return EffectiveSettings(min_observations=2)


@pytest.mark.parametrize(
    "raw",
    [
        b"date,A,A\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n",
        b"date,A,A,A\n2024-01-01,0.1,0.2,0.3\n2024-01-02,0.1,0.2,0.3\n",
        b"date, A ,A\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n",
        b"date,A_duplicated_0,A,A\n2024-01-01,0.1,0.2,0.3\n",
        b"date,A_duplicated_0,B\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n",
    ],
)
def test_duplicate_or_reserved_tickers_rejected(raw):
    with pytest.raises(DuplicateTickerError) as exc:
        parse_returns_csv(raw, _small())
    assert exc.value.code == "duplicate_ticker"


def test_blank_ticker_header_rejected():
    raw = b"date,,B\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n"
    with pytest.raises(BlankTickerError):
        parse_returns_csv(raw, _small())


def test_incomplete_cell_reports_columns():
    raw = b"date,A,B\n2024-01-01,0.1,\n2024-01-02,0.1,0.2\n"
    with pytest.raises(IncompleteDataError) as exc:
        parse_returns_csv(raw, _small())
    assert exc.value.code == "incomplete_data"
    assert exc.value.context == {"columns": {"B": 1}}


def test_empty_date_with_returns_is_incomplete():
    raw = b"date,A,B\n,0.1,0.2\n2024-01-02,0.1,0.2\n"
    with pytest.raises(IncompleteDataError):
        parse_returns_csv(raw, _small())


def test_invalid_numeric_reports_columns():
    raw = b"date,A,B\n2024-01-01,0.1,abc\n2024-01-02,0.1,0.2\n"
    with pytest.raises(InvalidNumericError) as exc:
        parse_returns_csv(raw, _small())
    assert exc.value.code == "invalid_numeric"
    assert exc.value.context == {"columns": {"B": 1}}


@pytest.mark.parametrize(
    "literal,kind", [(b"NaN", "NaN"), (b"inf", "Infinity"), (b"-inf", "-Infinity")]
)
def test_non_finite_value_alerts_with_ticker_date_and_kind(literal, kind):
    raw = b"date,A,B\n2024-01-01,0.1," + literal + b"\n2024-01-02,0.1,0.2\n"
    with pytest.raises(NonFiniteValueError) as exc:
        parse_returns_csv(raw, _small())
    assert exc.value.code == "non_finite_value"
    assert kind in exc.value.message
    assert "ticker 'B'" in exc.value.message
    assert "date '2024-01-01'" in exc.value.message
    assert exc.value.context["violations"] == [{"ticker": "B", "date": "2024-01-01", "kind": kind}]
    assert exc.value.context["total_violations"] == 1


def test_non_finite_violations_are_capped():
    rows = "".join(f"2024-01-{i:02d},NaN,NaN\n" for i in range(1, 13))
    raw = ("date,A,B\n" + rows + "2024-01-13,0.1,0.2\n2024-01-14,0.1,0.2\n").encode()
    with pytest.raises(NonFiniteValueError) as exc:
        parse_returns_csv(raw, _small())
    assert len(exc.value.context["violations"]) == 10
    assert exc.value.context["total_violations"] == 24


@pytest.mark.parametrize(
    "raw",
    [
        b"date,A,B\nnot-a-date,0.1,0.2\n2024-01-02,0.1,0.2\n",
        b"date,A,B\n2024-01-01,0.1,0.2\n2024-01-01,0.1,0.2\n",
    ],
)
def test_invalid_or_duplicate_dates_rejected(raw):
    with pytest.raises(InvalidDateError) as exc:
        parse_returns_csv(raw, _small())
    assert exc.value.code == "invalid_date"


def test_malformed_extra_cell_and_invalid_utf8_rejected():
    with pytest.raises(MalformedCSVError):
        parse_returns_csv(b"date,A,B\n2024-01-01,0.1,0.2,0.3\n2024-01-02,0.1,0.2\n", _small())
    with pytest.raises(MalformedCSVError):
        parse_returns_csv(b"date,A,B\n2024-01-01,\xff,0.2\n2024-01-02,0.1,0.2\n", _small())


def test_limits_honored_from_effective_settings():
    raw = b"date,A,B,C\n2024-01-01,0.1,0.2,0.3\n2024-01-02,0.1,0.2,0.3\n2024-01-03,0.1,0.2,0.3\n"
    with pytest.raises(LimitExceededError) as exc:
        parse_returns_csv(raw, EffectiveSettings(max_assets=2))
    assert exc.value.context["limit_name"] == "max_assets"
    with pytest.raises(LimitExceededError):
        parse_returns_csv(raw, EffectiveSettings(min_observations=2, max_observations=2))
    with pytest.raises(LimitExceededError):
        parse_returns_csv(raw, EffectiveSettings(min_observations=2, max_cells=6))
    with pytest.raises(InsufficientDataError):
        parse_returns_csv(raw, EffectiveSettings(min_observations=4))


def test_quoted_ticker_with_comma_and_unicode_round_trips():
    raw = 'date,"A, Inc","Café"\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n'.encode()
    data = parse_returns_csv(raw, _small())
    assert data.tickers == ["A, Inc", "Café"]
    np.testing.assert_allclose(data.returns, [[0.1, 0.2], [0.3, 0.4]])
