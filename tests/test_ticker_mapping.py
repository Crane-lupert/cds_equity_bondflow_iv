"""Unit tests for ticker_mapping helper functions."""

from __future__ import annotations

from cds_equity_bondflow_iv.ticker_mapping import _normalize_name


def test_normalize_name_strips_corp_suffix():
    assert "AGILENT" in _normalize_name("Agilent Tech Inc")
    assert "INC" not in _normalize_name("Agilent Tech Inc")
    assert "CORP" not in _normalize_name("Apple Corp")


def test_normalize_name_handles_none():
    assert _normalize_name(None) == ""
    assert _normalize_name(123) == ""
    assert _normalize_name("") == ""


def test_normalize_name_uppercases():
    out = _normalize_name("Microsoft Corporation")
    assert out == out.upper()


def test_normalize_name_collapses_whitespace():
    out = _normalize_name("Foo   Bar   Inc")
    assert "   " not in out
    assert "  " not in out


def test_normalize_name_strips_llc_ltd_plc():
    assert "LLC" not in _normalize_name("Smith Holdings LLC")
    assert "LTD" not in _normalize_name("BHP Ltd")
    assert "PLC" not in _normalize_name("Vodafone PLC")
