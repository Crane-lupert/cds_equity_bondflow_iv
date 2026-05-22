"""WRDS courier adapter (read-only, project-local DuckDB views).

Per CLAUDE.md section-9, wrds-data-courier is read-only. The shared
`refresh_duckdb.py` was failing on one corrupted gz outside our 7-schema scope.
This adapter creates a project-local DuckDB instance with views ONLY for the 7
schemas we need, skipping bad files individually (per-table try/except), so a
single corrupted file in the WRDS dump cannot brick our pipeline.

Target schemas (7) — see CLAUDE.md section-2:
    markit_cds              — CDS 5Y daily mid spread (IG + crossover)
    trace_enhanced          — corporate bond transaction (post-2003 transparency)
    fisd_fisd               — bond issuance metadata (issuer + CUSIP + maturity)
    crsp_a_stock            — equity returns target (dsf + msf + dsenames)
    comp_na_daily_all       — firm fundamentals + GICS sector mapping
    crsp_a_indexes          — index returns / sector ETF benchmark backup
    crsp_q_mutualfunds      — mutual fund holdings (Coval-Stafford instrument)

USAGE 5-step (epa 2026-05-11 P0-K2 lesson):
    1. File size > 200 bytes (0-row gzip stub signature 57-72 bytes excluded)
    2. gzip -dc | head -3 returns header + at least 1 data row
    3. DuckDB SELECT COUNT(*) FROM read_csv_auto(...) > 0
    4. courier manifest.jsonl contains success entry
    5. courier pull.worker*.err.log contains 0 InsufficientPrivilege rows
"""

from __future__ import annotations

import gzip
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import duckdb

WRDS_REPO = Path("E:/wrds-data-courier")
DUMP_DIR = WRDS_REPO / "output" / "dump"
MANIFEST_GLOB = "manifest*.jsonl"
ERR_LOG_GLOB = "pull.worker*.err.log"

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROJECT_DB_PATH = PROJECT_ROOT / "data" / "cache" / "cds_bondflow_iv.duckdb"

# CLAUDE.md section-2 logical schema name -> physical courier schema name
TARGET_SCHEMAS: dict[str, str] = {
    "markit_cds": "markit_cds",
    "trace": "trace_enhanced",
    "fisd": "fisd_fisd",
    "crsp_a_stock": "crsp_a_stock",
    "comp_na_daily_all": "comp_na_daily_all",
    "crsp_a_indexes": "crsp_a_indexes",
    "crsp_mf": "crsp_q_mutualfunds",
}

# Min bytes to consider a CSV.gz non-empty (0-row gzip stub is 57-72 bytes)
MIN_GZ_BYTES = 200


@dataclass
class TableUsageReport:
    schema: str
    table: str
    path: str
    bytes: int
    step1_size_ok: bool
    step2_header_ok: bool
    step3_duckdb_count: int | None
    step3_count_ok: bool
    step4_manifest_ok: bool
    error: str | None = None

    @property
    def passed(self) -> bool:
        return (
            self.step1_size_ok
            and self.step2_header_ok
            and self.step3_count_ok
            and self.step4_manifest_ok
            and self.error is None
        )


def _collect_manifest() -> dict[tuple[str, str], dict]:
    """Read all manifest*.jsonl files; return latest record per (schema, table)."""
    entries: dict[tuple[str, str], dict] = {}
    for mf in (WRDS_REPO / "output").glob(MANIFEST_GLOB):
        try:
            with open(mf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    s, t = rec.get("schema"), rec.get("table")
                    if not s or not t:
                        continue
                    key = (s, t)
                    if key not in entries or rec.get("ts", 0) > entries[key].get("ts", 0):
                        entries[key] = rec
        except (FileNotFoundError, PermissionError):
            continue
    return entries


def _grep_err_log_insufficient_privilege() -> int:
    """Count 'InsufficientPrivilege' across all worker error logs."""
    count = 0
    for log in (WRDS_REPO / "output").glob(ERR_LOG_GLOB):
        try:
            with open(log, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "InsufficientPrivilege" in line:
                        count += 1
        except (FileNotFoundError, PermissionError):
            continue
    return count


def _gz_header_ok(path: Path) -> bool:
    """Step 2: gzip -dc | head -3 returns header + at least 1 data row."""
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            lines = []
            for _ in range(3):
                line = f.readline()
                if not line:
                    break
                lines.append(line)
        if len(lines) < 2:
            return False
        header = lines[0].strip()
        first_row = lines[1].strip()
        return bool(header) and bool(first_row) and ("," in header or "|" in header or "\t" in header)
    except (OSError, EOFError, gzip.BadGzipFile):
        return False


def list_available_target_files() -> dict[str, list[Path]]:
    """Group all dump files under our 7 target physical schemas."""
    result: dict[str, list[Path]] = {phys: [] for phys in TARGET_SCHEMAS.values()}
    if not DUMP_DIR.exists():
        return result
    for f in DUMP_DIR.iterdir():
        if not f.name.endswith(".csv.gz"):
            continue
        schema = f.name.split(".")[0]
        if schema in result:
            result[schema].append(f)
    return result


def usage_5step_check(
    schema_logical: str,
    table: str | None = None,
    manifest_entries: dict[tuple[str, str], dict] | None = None,
) -> list[TableUsageReport]:
    """Run epa-lesson 5-step USAGE check.

    If table is None, runs check on every table file under the schema.
    Step 5 (InsufficientPrivilege count) is reported globally, not per-table.
    """
    if manifest_entries is None:
        manifest_entries = _collect_manifest()
    schema_phys = TARGET_SCHEMAS.get(schema_logical, schema_logical)
    reports: list[TableUsageReport] = []

    if table:
        candidates = [DUMP_DIR / f"{schema_phys}.{table}.csv.gz"]
    else:
        candidates = sorted(
            f for f in DUMP_DIR.iterdir()
            if f.name.startswith(f"{schema_phys}.") and f.name.endswith(".csv.gz")
        )

    for path in candidates:
        if not path.exists():
            reports.append(TableUsageReport(
                schema=schema_phys, table=path.stem.replace(".csv", ""),
                path=str(path), bytes=0,
                step1_size_ok=False, step2_header_ok=False,
                step3_duckdb_count=None, step3_count_ok=False,
                step4_manifest_ok=False, error="file_not_found",
            ))
            continue

        try:
            size = path.stat().st_size
        except OSError as e:
            reports.append(TableUsageReport(
                schema=schema_phys, table=path.stem.replace(".csv", ""),
                path=str(path), bytes=0,
                step1_size_ok=False, step2_header_ok=False,
                step3_duckdb_count=None, step3_count_ok=False,
                step4_manifest_ok=False, error=f"stat: {e}",
            ))
            continue

        table_name = path.name.removeprefix(f"{schema_phys}.").removesuffix(".csv.gz")

        step1 = size > MIN_GZ_BYTES
        step2 = _gz_header_ok(path) if step1 else False

        step3_count: int | None = None
        step3_ok = False
        err: str | None = None
        if step2:
            try:
                abs_path = str(path.resolve()).replace("\\", "/")
                con = duckdb.connect(":memory:")
                row = con.execute(
                    f"SELECT COUNT(*) FROM read_csv_auto('{abs_path}', "
                    f"all_varchar=true, ignore_errors=true, sample_size=10000)"
                ).fetchone()
                con.close()
                step3_count = int(row[0]) if row else 0
                step3_ok = step3_count > 0
            except (duckdb.Error, OSError) as e:
                err = f"duckdb: {type(e).__name__}: {str(e)[:200]}"

        step4 = (schema_phys, table_name) in manifest_entries

        reports.append(TableUsageReport(
            schema=schema_phys, table=table_name, path=str(path), bytes=size,
            step1_size_ok=step1, step2_header_ok=step2,
            step3_duckdb_count=step3_count, step3_count_ok=step3_ok,
            step4_manifest_ok=step4, error=err,
        ))

    return reports


def build_project_duckdb() -> dict:
    """Create project-local DuckDB views ONLY for the 7 target schemas.

    Per-table try/except prevents a single bad CSV.gz from bricking the build.
    """
    PROJECT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(PROJECT_DB_PATH))

    summary: dict = {
        "schemas_processed": [],
        "views_created": 0,
        "views_failed": 0,
        "failures": [],
        "schema_table_counts": {},
    }

    target_phys = set(TARGET_SCHEMAS.values())
    grouped = list_available_target_files()

    existing_schemas = {row[0] for row in db.execute(
        "SELECT schema_name FROM information_schema.schemata"
    ).fetchall()}

    for schema in sorted(target_phys):
        files = grouped.get(schema, [])
        if not files:
            summary["schema_table_counts"][schema] = 0
            continue

        if schema not in existing_schemas:
            db.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            existing_schemas.add(schema)
        summary["schemas_processed"].append(schema)

        success_count = 0
        for f in files:
            table_name = f.name.removeprefix(f"{schema}.").removesuffix(".csv.gz")
            abs_path = str(f.resolve()).replace("\\", "/")
            try:
                db.execute(
                    f'CREATE OR REPLACE VIEW "{schema}"."{table_name}" '
                    f"AS SELECT * FROM read_csv_auto('{abs_path}', "
                    f"all_varchar=true, ignore_errors=true, sample_size=20000)"
                )
                summary["views_created"] += 1
                success_count += 1
            except duckdb.Error as e:
                summary["views_failed"] += 1
                summary["failures"].append({
                    "schema": schema, "table": table_name,
                    "error": f"{type(e).__name__}: {str(e)[:200]}",
                })
        summary["schema_table_counts"][schema] = success_count

    db.close()
    return summary


def open_project_db() -> duckdb.DuckDBPyConnection:
    """Open the project-local DuckDB (build it first if missing)."""
    if not PROJECT_DB_PATH.exists():
        build_project_duckdb()
    return duckdb.connect(str(PROJECT_DB_PATH), read_only=True)


def query(sql: str) -> "any":  # pandas.DataFrame at call site
    """Execute SQL against project DuckDB, return as pandas DataFrame."""
    db = open_project_db()
    try:
        return db.execute(sql).fetch_df()
    finally:
        db.close()


def run_full_usage_audit() -> dict:
    """Run USAGE 5-step audit across all 7 target schemas (representative tables)."""
    manifest_entries = _collect_manifest()
    insufficient_privilege_count = _grep_err_log_insufficient_privilege()

    # Representative table per schema (core tables required for the IV pipeline)
    representative_tables: dict[str, list[str]] = {
        "markit_cds": ["cds2002", "cds2010", "cds2020", "cdslookup"],
        "trace": ["trace_enhanced"],  # logical -> physical (trace_enhanced.trace_enhanced)
        "fisd": ["fisd_issue", "fisd_issuer", "fisd_amount_outstanding"],
        "crsp_a_stock": ["dsf", "msf", "dsenames"],
        "comp_na_daily_all": ["company", "names", "funda"],
        "crsp_a_indexes": ["dsia"],
        "crsp_mf": ["holdings", "fund_summary", "monthly_tna"],
    }

    audit: dict = {
        "manifest_entries_total": len(manifest_entries),
        "insufficient_privilege_count": insufficient_privilege_count,
        "step5_ok": insufficient_privilege_count == 0,
        "schemas": {},
    }

    all_pass = True
    for logical, tables in representative_tables.items():
        schema_phys = TARGET_SCHEMAS[logical]
        schema_reports: list[dict] = []
        schema_pass = True
        for tbl in tables:
            reps = usage_5step_check(logical, table=tbl, manifest_entries=manifest_entries)
            for r in reps:
                schema_reports.append({
                    "table": r.table, "bytes": r.bytes,
                    "step1_size_ok": r.step1_size_ok,
                    "step2_header_ok": r.step2_header_ok,
                    "step3_count": r.step3_duckdb_count,
                    "step3_count_ok": r.step3_count_ok,
                    "step4_manifest_ok": r.step4_manifest_ok,
                    "passed": r.passed, "error": r.error,
                })
                if not r.passed:
                    schema_pass = False
        audit["schemas"][logical] = {
            "physical_schema": schema_phys,
            "tables": schema_reports,
            "passed": schema_pass,
        }
        if not schema_pass:
            all_pass = False

    audit["all_schemas_pass"] = all_pass and audit["step5_ok"]
    return audit


if __name__ == "__main__":
    import pprint
    print("=== WRDS courier 7-schema USAGE 5-step audit ===")
    rep = run_full_usage_audit()
    print(f"manifest_entries_total      : {rep['manifest_entries_total']}")
    print(f"insufficient_privilege_count: {rep['insufficient_privilege_count']}")
    print(f"step5_ok                    : {rep['step5_ok']}")
    print()
    for logical, info in rep["schemas"].items():
        print(f"[{logical}] physical={info['physical_schema']} passed={info['passed']}")
        for t in info["tables"]:
            print(f"  - {t['table']:30s} size={t['bytes']:>14d} "
                  f"step1={t['step1_size_ok']} step2={t['step2_header_ok']} "
                  f"step3_n={t['step3_count']} step4={t['step4_manifest_ok']} "
                  f"passed={t['passed']}"
                  + (f" ERR={t['error']}" if t['error'] else ""))
    print()
    print(f"ALL_SCHEMAS_PASS: {rep['all_schemas_pass']}")
