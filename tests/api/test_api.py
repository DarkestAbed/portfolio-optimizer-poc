from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import EffectiveSettings, Settings
from app.domain.csv_parser import parse_returns_csv
from app.domain.cvar import empirical_cvar
from app.errors import SolverFailureError
from app.main import create_app

TICKERS = [
    "SPY US Equity", "FTEC US Equity", "KOMP US Equity", "QQQM US Equity",
    "SOXX US Equity", "FLCH US Equity", "VUG US Equity", "IAUM US Equity",
    "FLIN US Equity", "XLY US Equity", "BIL US Equity", "CEMB US Equity",
]


def post_sample(client, raw, risk="1.0", max_weight="0.15", filename="returns.csv", content_type="text/csv", headers=None):
    return client.post(
        "/optimize-portfolio",
        files={"file": (filename, raw, content_type)},
        data={"risk_level": risk, "max_weight": max_weight},
        headers=headers or {},
    )


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready"}


def test_sample_request_contract_body_headers_and_constraints(client, sample_csv_bytes):
    resp = post_sample(client, sample_csv_bytes)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"optimal_portfolio"}
    portfolio = body["optimal_portfolio"]
    assert list(portfolio) == TICKERS
    w = np.array(list(portfolio.values()), dtype=float)
    assert np.all(np.isfinite(w))
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= 0) and np.all(w <= 0.15 + 1e-6)
    data = parse_returns_csv(sample_csv_bytes, EffectiveSettings())
    assert empirical_cvar(data.returns, w) <= 1.0 + 1e-6
    assert resp.headers["X-Request-ID"]
    assert resp.headers["X-Optimization-Objective"] == "cvar_ratio"
    assert resp.headers["X-Optimization-Fallback"] == "none"
    assert float(resp.headers["X-CVaR95-Achieved"]) == pytest.approx(0.01314, abs=2e-4)
    resp2 = post_sample(client, sample_csv_bytes)
    assert resp2.json()["optimal_portfolio"] == portfolio


@pytest.mark.parametrize("risk,max_weight", [("0.015", "0.15"), ("0.10", "0.15"), ("1.0", "0.10")])
def test_binding_risk_and_weight_caps_enforced(fast_client, sample_csv_bytes, risk, max_weight):
    resp = post_sample(fast_client, sample_csv_bytes, risk=risk, max_weight=max_weight)
    assert resp.status_code == 200
    w = np.array(list(resp.json()["optimal_portfolio"].values()))
    data = parse_returns_csv(sample_csv_bytes, EffectiveSettings())
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= 0) and np.all(w <= float(max_weight) + 1e-6)
    assert empirical_cvar(data.returns, w) <= float(risk) + 1e-6


def test_default_min_observations_rejects_small_csv(client):
    raw = b"date,A,B\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n"
    resp = post_sample(client, raw)
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["code"] == "insufficient_data"
    assert detail["context"]["required_min"] == 60


@pytest.mark.parametrize("files,data", [
    (None, {"risk_level": "1.0", "max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "1.0"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "0", "max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "1.1", "max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "abc", "max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "1.0", "max_weight": "1.1"}),
])
def test_missing_or_invalid_form_fields_return_validation_error(fast_client, files, data):
    resp = fast_client.post("/optimize-portfolio", files=files, data=data)
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["code"] == "validation_error"
    assert isinstance(detail["context"], dict)


@pytest.mark.parametrize("filename", ["returns.txt", "returns", "returns.csv.exe", "../returns.csv", "dir/returns.csv"])
def test_non_csv_or_unsafe_filename_returns_415(fast_client, sample_csv_bytes, filename):
    resp = post_sample(fast_client, sample_csv_bytes, filename=filename)
    assert resp.status_code == 415
    assert resp.json()["detail"]["code"] == "unsupported_file_type"


def test_oversized_upload_returns_413(sample_csv_bytes):
    small = TestClient(create_app(replace(Settings(), max_upload_bytes=10)))
    resp = post_sample(small, sample_csv_bytes)
    assert resp.status_code == 413
    detail = resp.json()["detail"]
    assert detail["code"] == "file_too_large"
    assert detail["context"]["limit"] == 10


def test_csv_validation_errors_through_api_are_structured(fast_client):
    cases = [
        (b"date,A\n2024-01-01,NaN\n2024-01-02,0.2\n", "non_finite_value"),
        (b"date,A,B\n2024-01-01,0.1,\n2024-01-02,0.1,0.2\n", "incomplete_data"),
        (b"date,A,A\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n", "duplicate_ticker"),
        (b"date,A\nnot-a-date,0.1\n2024-01-02,0.2\n", "invalid_date"),
        (b"date,A\n2024-01-01,abc\n2024-01-02,0.2\n", "invalid_numeric"),
        (b"", "invalid_csv"),
    ]
    for raw, code in cases:
        resp = post_sample(fast_client, raw)
        assert resp.status_code == 422, (code, resp.text)
        detail = resp.json()["detail"]
        assert detail["code"] == code
        assert "Traceback" not in resp.text
        assert "\\xff" not in resp.text


def test_valid_csv_with_octet_stream_content_type_accepted(fast_client, sample_csv_bytes):
    resp = post_sample(fast_client, sample_csv_bytes, content_type="application/octet-stream")
    assert resp.status_code == 200


def test_invalid_utf8_with_csv_extension_returns_safe_422(fast_client):
    raw = b"date,A,B\n2024-01-01,\xff,0.2\n2024-01-02,0.1,0.2\n"
    resp = post_sample(fast_client, raw)
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] in {"invalid_csv", "malformed_csv"}
    assert "Traceback" not in resp.text
    assert "\\xff" not in resp.text


def test_quoted_comma_and_unicode_tickers_round_trip(fast_client):
    raw = 'date,"A, Inc","Café"\n2024-01-01,-0.02,0.01\n2024-01-02,0.01,-0.01\n'.encode()
    resp = post_sample(fast_client, raw, risk="0.02", max_weight="0.8")
    assert resp.status_code == 200
    assert list(resp.json()["optimal_portfolio"]) == ["A, Inc", "Café"]


def test_solver_failure_returns_generic_500_without_leaking_details(monkeypatch, client, sample_csv_bytes):
    def boom(*args, **kwargs):
        raise SolverFailureError("internal solver detail that must not leak")

    monkeypatch.setattr("app.api.routes.optimize_portfolio", boom)
    resp = post_sample(client, sample_csv_bytes)
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert detail["code"] == "solver_failure"
    assert "internal solver detail" not in resp.text
    assert "Traceback" not in resp.text
