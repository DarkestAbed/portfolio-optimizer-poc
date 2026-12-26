from datetime import date
from pathlib import Path

import numpy as np
import pytest

from app.config import EffectiveSettings
from app.domain.csv_parser import parse_returns_csv
from app.errors import BlankTickerError, EmptyFileError, InsufficientDataError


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
    raw = "\ufeff Date , A , B \r\n,,\r\n 2024-01-02 , 0.3 , 0.4 \r\n 2024-01-01 , 0.1 , 0.2 \r\n".encode()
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
