"""Smoke tests for merged_panel_builder module shape."""

from __future__ import annotations

from cds_equity_bondflow_iv import merged_panel_builder as mpb


def test_module_exports_build_merged_panel():
    assert callable(getattr(mpb, "build_merged_panel", None))


def test_cache_dir_under_data_cache():
    assert "data" in mpb.CACHE_DIR.parts
    assert "cache" in mpb.CACHE_DIR.parts
