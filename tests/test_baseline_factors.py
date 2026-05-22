"""Smoke tests for baseline_factors_loader module shape."""

from __future__ import annotations

from cds_equity_bondflow_iv import baseline_factors_loader as bfl


def test_module_exports_required_functions():
    assert callable(getattr(bfl, "build_ff5_mom_daily", None))
    assert callable(getattr(bfl, "build_sector_etf_daily", None))


def test_sector_etf_tickers_match_gics_buckets():
    """XLF/XLI/XLY/XLK per CLAUDE.md section-1 lock 12, 21."""
    assert "XLF" in bfl.SECTOR_ETF_TICKERS
    assert "XLI" in bfl.SECTOR_ETF_TICKERS
    assert "XLY" in bfl.SECTOR_ETF_TICKERS
    assert "XLK" in bfl.SECTOR_ETF_TICKERS
    assert len(bfl.SECTOR_ETF_TICKERS) == 4


def test_ken_french_urls_are_dartmouth():
    assert "dartmouth.edu" in bfl.FF5_DAILY_URL
    assert "dartmouth.edu" in bfl.MOM_DAILY_URL
    assert bfl.FF5_DAILY_URL.startswith("https://")
    assert bfl.MOM_DAILY_URL.startswith("https://")
