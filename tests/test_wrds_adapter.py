"""Unit tests for wrds_courier_adapter module."""

from __future__ import annotations

from pathlib import Path

import pytest

from cds_equity_bondflow_iv import wrds_courier_adapter as wca


def test_target_schemas_present():
    """All 7 target logical schemas declared (CLAUDE.md section-2)."""
    expected = {"markit_cds", "trace", "fisd", "crsp_a_stock",
                "comp_na_daily_all", "crsp_a_indexes", "crsp_mf"}
    assert set(wca.TARGET_SCHEMAS.keys()) == expected


def test_target_schema_physical_mapping_complete():
    """Each logical schema maps to a non-empty physical schema."""
    for logical, physical in wca.TARGET_SCHEMAS.items():
        assert isinstance(physical, str)
        assert len(physical) > 0


def test_table_usage_report_dataclass():
    """TableUsageReport.passed correctly aggregates step1..step4."""
    r = wca.TableUsageReport(
        schema="markit_cds", table="cds2010", path="x", bytes=1000,
        step1_size_ok=True, step2_header_ok=True,
        step3_duckdb_count=1000, step3_count_ok=True,
        step4_manifest_ok=True, error=None,
    )
    assert r.passed is True

    r2 = wca.TableUsageReport(
        schema="markit_cds", table="cds2010", path="x", bytes=1000,
        step1_size_ok=True, step2_header_ok=True,
        step3_duckdb_count=0, step3_count_ok=False,
        step4_manifest_ok=True, error=None,
    )
    assert r2.passed is False


def test_min_gz_bytes_constant():
    """Stub gzips are 57-72 bytes; threshold (200) excludes them."""
    assert wca.MIN_GZ_BYTES == 200


def test_project_db_path_under_data_cache():
    """Project DuckDB cache lives under data/cache (gitignored)."""
    assert "data" in wca.PROJECT_DB_PATH.parts
    assert "cache" in wca.PROJECT_DB_PATH.parts
