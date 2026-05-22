"""Smoke tests for fisd_metadata_loader module shape (no DB connection required)."""

from __future__ import annotations

from cds_equity_bondflow_iv import fisd_metadata_loader as fl


def test_cache_dir_under_data_cache():
    assert "data" in fl.CACHE_DIR.parts
    assert "cache" in fl.CACHE_DIR.parts


def test_module_exports_required_functions():
    assert callable(getattr(fl, "load_us_corporate_issuers", None))
    assert callable(getattr(fl, "load_us_corporate_issues", None))
    assert callable(getattr(fl, "build_fisd_metadata", None))
