"""Smoke tests: every public module imports cleanly (no syntax/runtime errors)."""

from __future__ import annotations


def test_import_wrds_courier_adapter():
    from cds_equity_bondflow_iv import wrds_courier_adapter
    assert wrds_courier_adapter.PROJECT_DB_PATH


def test_import_cds_universe_builder():
    from cds_equity_bondflow_iv import cds_universe_builder
    assert cds_universe_builder.YEARS


def test_import_fisd_metadata_loader():
    from cds_equity_bondflow_iv import fisd_metadata_loader
    assert hasattr(fisd_metadata_loader, "build_fisd_metadata")


def test_import_trace_bond_loader():
    from cds_equity_bondflow_iv import trace_bond_loader
    assert hasattr(trace_bond_loader, "build_trace_panel")


def test_import_crsp_mf_holdings_loader():
    from cds_equity_bondflow_iv import crsp_mf_holdings_loader
    assert hasattr(crsp_mf_holdings_loader, "build_crsp_mf_caches")


def test_import_ticker_mapping():
    from cds_equity_bondflow_iv import ticker_mapping
    assert hasattr(ticker_mapping, "bridge_markit_to_cusip")


def test_import_equity_returns_loader():
    from cds_equity_bondflow_iv import equity_returns_loader
    assert hasattr(equity_returns_loader, "build_equity_returns_panel")


def test_import_coval_stafford_instrument():
    from cds_equity_bondflow_iv import coval_stafford_instrument
    assert hasattr(coval_stafford_instrument, "build_iv")


def test_import_merged_panel_builder():
    from cds_equity_bondflow_iv import merged_panel_builder
    assert hasattr(merged_panel_builder, "build_merged_panel")


def test_import_weak_instrument_check():
    from cds_equity_bondflow_iv import weak_instrument_check
    assert weak_instrument_check.STOCK_YOGO_10PCT_CRITICAL == 10.0
    assert weak_instrument_check.STOCK_YOGO_5PCT_CRITICAL == 16.38


def test_import_two_sls_estimator():
    from cds_equity_bondflow_iv import two_sls_estimator
    assert hasattr(two_sls_estimator, "run_2sls")


def test_import_pair_sufficiency_check():
    from cds_equity_bondflow_iv import pair_sufficiency_check
    assert hasattr(pair_sufficiency_check, "check_pair_sufficiency")


def test_import_hausman_test():
    from cds_equity_bondflow_iv import hausman_test
    assert hasattr(hausman_test, "hausman_single")
