"""Unit tests for cds_universe_builder filter constants + module shape."""

from __future__ import annotations

from cds_equity_bondflow_iv import cds_universe_builder as cub


def test_filter_constants_are_us_senior_5y_usd():
    """Hypothesis-lock filter values (CLAUDE.md section-1 lock 11)."""
    assert cub.FILTER_TIER == "SNRFOR"
    assert cub.FILTER_CURRENCY == "USD"
    assert cub.FILTER_TENOR == "5Y"
    assert cub.FILTER_REGION == "N.Amer"
    assert cub.FILTER_COUNTRY == "United States"


def test_years_span_2002_to_2024():
    """22-year sample window (CLAUDE.md section-3)."""
    assert cub.YEARS[0] == 2002
    assert cub.YEARS[-1] == 2024
    assert len(cub.YEARS) == 23


def test_cache_dir_under_data_cache():
    """Cache writes go under data/cache (gitignored)."""
    assert "data" in cub.CACHE_DIR.parts
    assert "cache" in cub.CACHE_DIR.parts
