#!/usr/bin/env python3
"""
Download Bird SQL Mini-Dev dataset and SQLite databases.

Usage:
    python data/download.py              # Download everything (skip if exists)
    python data/download.py --force      # Force re-download
    python data/download.py --verify     # Run verification checks only
"""

import argparse
import json
import os
import sqlite3
import sys
import zipfile
from pathlib import Path

import httpx
from datasets import load_dataset

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = SCRIPT_DIR
JSON_PATH = DATA_DIR / "mini_dev_sqlite.json"
DB_DIR = DATA_DIR / "dev_databases"
ZIP_PATH = DATA_DIR / "minidev.zip"
EVIDENCE_DIR = PROJECT_DIR / ".sisyphus" / "evidence"

HF_DATASET = "birdsql/bird_mini_dev"
HF_SPLIT = "mini_dev_sqlite"
ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"


def download_hf_dataset(force: bool = False) -> bool:
    if JSON_PATH.exists() and not force:
        print(f"[SKIP] {JSON_PATH} already exists. Use --force to re-download.")
        return True

    print(f"[DOWNLOAD] Loading dataset '{HF_DATASET}' split='{HF_SPLIT}' from HuggingFace...")
    try:
        ds = load_dataset(HF_DATASET, split=HF_SPLIT)
    except ConnectionError as e:
        print(f"[ERROR] Failed to connect to HuggingFace: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Loaded {len(ds)} records.")
    records = [dict(row) for row in ds]

    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"[SAVED] {len(records)} records → {JSON_PATH}")
    return True


def download_sqlite_databases(force: bool = False) -> bool:
    if DB_DIR.exists() and not force:
        existing_dbs = list(DB_DIR.glob("*/*.sqlite"))
        if existing_dbs:
            print(
                f"[SKIP] {len(existing_dbs)} databases already extracted "
                f"in {DB_DIR}. Use --force to re-download."
            )
            return True

    if ZIP_PATH.exists() and not force:
        print(f"[SKIP] {ZIP_PATH} already exists, skipping download.")
    else:
        print(f"[DOWNLOAD] Fetching {ZIP_URL} ...")
        DB_DIR.mkdir(parents=True, exist_ok=True)

        try:
            with httpx.stream("GET", ZIP_URL, follow_redirects=True, timeout=600) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0))
                downloaded = 0
                with open(ZIP_PATH, "wb") as f:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded * 100 // total
                            print(
                                f"\r  Progress: {pct}% "
                                f"({downloaded / 2**20:.0f}MB / {total / 2**20:.0f}MB)",
                                end="",
                            )
                print()
            print(f"[SAVED] Zip downloaded → {ZIP_PATH}")
        except httpx.HTTPError as e:
            print(f"[ERROR] HTTP error downloading zip: {e}", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"[ERROR] Failed to download zip: {e}", file=sys.stderr)
            sys.exit(1)

    print(f"[EXTRACT] Extracting {ZIP_PATH} → {DB_DIR} ...")
    try:
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(DB_DIR)
    except zipfile.BadZipFile as e:
        print(
            f"[ERROR] Corrupted zip file: {e}. Try --force to re-download.",
            file=sys.stderr,
        )
        sys.exit(1)

    dbs = list(DB_DIR.glob("*/*.sqlite"))
    print(f"[EXTRACTED] {len(dbs)} SQLite database files found in {DB_DIR}")
    for db in sorted(dbs):
        print(f"  - {db.relative_to(DATA_DIR)}")

    return True


def verify_all() -> int:
    errors = 0
    evidence_lines: list[str] = []

    records = _load_records(evidence_lines)
    if records is not None:
        errors += _check_record_count(records, evidence_lines)
        errors += _check_db_ids(records, evidence_lines)
    errors += _check_sqlite_validity(evidence_lines)

    if records is not None and DB_DIR.exists():
        errors += _check_query_execution(records, evidence_lines)
    elif not DB_DIR.exists():
        print("\n[VERIFY-4] SKIP: database directory not found")
        evidence_lines.append("CHECK-4: SKIP - database directory not found")

    _print_summary(errors, evidence_lines)
    save_evidence(evidence_lines)
    return 0 if errors == 0 else 1


def _load_records(evidence_lines: list[str]):
    if not JSON_PATH.exists():
        print(f"[VERIFY-1] FAIL: {JSON_PATH} not found")
        evidence_lines.append("CHECK-1: FAIL - JSON file not found")
        evidence_lines.append("CHECK-2: SKIP - JSON file missing")
        return None
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _check_record_count(records: list, evidence_lines: list[str]) -> int:
    print("\n[VERIFY-1] Checking JSON dataset...")
    count = len(records)
    if count == 500:
        print(f"  PASS: 500 records found")
        evidence_lines.append(f"CHECK-1: PASS - {count} records in {JSON_PATH}")
        return 0
    print(f"  FAIL: expected 500 records, got {count}")
    evidence_lines.append(f"CHECK-1: FAIL - expected 500, got {count}")
    return 1


def _check_db_ids(records: list, evidence_lines: list[str]) -> int:
    print("\n[VERIFY-2] Checking distinct db_id values...")
    db_ids = sorted(set(r["db_id"] for r in records))
    print(f"  Found {len(db_ids)} distinct db_id values:")
    for db_id in db_ids:
        print(f"    - {db_id}")
    evidence_lines.append(
        f"CHECK-2: {len(db_ids)} distinct db_ids: {', '.join(db_ids)}"
    )
    if len(db_ids) == 11:
        print("  PASS: 11 distinct db_id values")
        return 0
    print("  FAIL: expected 11 distinct db_id values")
    return 1


def _check_sqlite_validity(evidence_lines: list[str]) -> int:
    print("\n[VERIFY-3] Checking SQLite databases...")
    if not DB_DIR.exists():
        print(f"  FAIL: {DB_DIR} does not exist")
        evidence_lines.append("CHECK-3: FAIL - database directory not found")
        return 1

    sqlite_files = sorted(DB_DIR.glob("*/*.sqlite"))
    if not sqlite_files:
        print(f"  FAIL: no .sqlite files found in {DB_DIR}")
        evidence_lines.append("CHECK-3: FAIL - no .sqlite files found")
        return 1

    all_valid = True
    db_table_info: list[str] = []
    for sf in sqlite_files:
        try:
            conn = sqlite3.connect(str(sf))
            cursor = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            )
            tables = [row[0] for row in cursor.fetchall()]
            conn.close()
            rel = sf.relative_to(DATA_DIR)
            tbl_snippet = ", ".join(tables[:5])
            if len(tables) > 5:
                tbl_snippet += "..."
            db_table_info.append(f"  {rel}: {len(tables)} tables ({tbl_snippet})")
            print(f"  VALID: {rel} -> {len(tables)} tables")
            if not tables:
                print(f"    WARN: no user tables found")
        except sqlite3.Error as e:
            print(f"  INVALID: {sf.relative_to(DATA_DIR)} -> {e}")
            evidence_lines.append(f"  INVALID: {sf} - {e}")
            all_valid = False

    evidence_lines.append(
        "CHECK-3: Database validity:\n" + "\n".join(db_table_info)
    )
    if all_valid:
        print(f"  PASS: all {len(sqlite_files)} databases are valid")
        return 0
    return 1


def _check_query_execution(records: list, evidence_lines: list[str]) -> int:
    print("\n[VERIFY-4] Executing first 20 ground truth SQL queries...")
    passed = 0
    failed = 0
    for i, record in enumerate(records[:20]):
        db_id = record["db_id"]
        sql = record["SQL"]
        sqlite_path = DB_DIR / db_id / f"{db_id}.sqlite"

        if not sqlite_path.exists():
            print(f"  [{i}] SKIP: database {sqlite_path} not found")
            failed += 1
            continue

        try:
            conn = sqlite3.connect(str(sqlite_path))
            conn.execute(sql)
            conn.close()
            print(f"  [{i:2d}] PASS: {db_id} -- {sql[:80]}...")
            passed += 1
        except sqlite3.Error as e:
            print(f"  [{i:2d}] FAIL: {db_id} -- {sql[:80]}... | Error: {e}")
            failed += 1

    if failed == 0:
        print(
            f"  PASS: all {passed}/{len(records[:20])} queries executed successfully"
        )
        evidence_lines.append(
            f"CHECK-4: PASS - {passed}/{len(records[:20])} queries executed"
        )
    else:
        print(
            f"  RESULT: {passed} passed, {failed} failed "
            f"out of {len(records[:20])}"
        )
        evidence_lines.append(
            f"CHECK-4: PARTIAL - {passed}/{len(records[:20])} queries executed, "
            f"{failed} failed"
        )
        return 1
    return 0


def _print_summary(errors: int, evidence_lines: list[str]) -> None:
    print("\n" + "=" * 60)
    if errors == 0:
        print("VERIFICATION RESULT: ALL CHECKS PASSED")
        evidence_lines.append("FINAL: PASS")
    else:
        print(f"VERIFICATION RESULT: {errors} CHECK(S) FAILED")
        evidence_lines.append(f"FINAL: FAIL - {errors} checks failed")
    print("=" * 60)


def save_evidence(lines: list[str]) -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = EVIDENCE_DIR / "task-2-summary.txt"
    with open(summary_path, "w") as f:
        f.write("Bird SQL Mini-Dev Download & Verification Evidence\n")
        f.write("=" * 50 + "\n")
        for line in lines:
            f.write(line + "\n")
    print(f"\n[EVIDENCE] Saved -> {summary_path}")

    if not JSON_PATH.exists():
        return

    with open(JSON_PATH) as f:
        records = json.load(f)
    db_ids = sorted(set(r["db_id"] for r in records))

    detail_path = EVIDENCE_DIR / "task-2-databases.txt"
    with open(detail_path, "w") as f:
        f.write("Bird Mini-Dev SQLite Databases\n")
        f.write("=" * 50 + "\n")
        f.write(f"Dataset: {len(records)} records, {len(db_ids)} databases\n\n")
        for db_id in db_ids:
            sqlite_path = DB_DIR / db_id / f"{db_id}.sqlite"
            count = sum(1 for r in records if r["db_id"] == db_id)
            if sqlite_path.exists():
                try:
                    conn = sqlite3.connect(str(sqlite_path))
                    cursor = conn.execute(
                        "SELECT name FROM sqlite_master "
                        "WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                    )
                    tables = [r[0] for r in cursor]
                    conn.close()
                    f.write(
                        f"  {db_id}: {count} queries, "
                        f"{len(tables)} tables ({', '.join(tables)})\n"
                    )
                except Exception as e:
                    f.write(f"  {db_id}: {count} queries, ERROR: {e}\n")
            else:
                f.write(f"  {db_id}: {count} queries, MISSING .sqlite file\n")
    print(f"[EVIDENCE] Saved -> {detail_path}")

    query_path = EVIDENCE_DIR / "task-2-queries.txt"
    with open(query_path, "w") as f:
        f.write("First 20 Ground Truth SQL Query Results\n")
        f.write("=" * 50 + "\n\n")
        for i, record in enumerate(records[:20]):
            db_id = record["db_id"]
            sql = record["SQL"]
            sqlite_path = DB_DIR / db_id / f"{db_id}.sqlite"
            f.write(
                f"--- Query {i} (db={db_id}, id={record['question_id']}) ---\n"
            )
            f.write(f"  Question: {record['question']}\n")
            f.write(f"  SQL: {sql}\n")
            if sqlite_path.exists():
                try:
                    conn = sqlite3.connect(str(sqlite_path))
                    cursor = conn.execute(sql)
                    rows = cursor.fetchall()
                    conn.close()
                    f.write(f"  Result: {len(rows)} row(s)\n")
                    for r in rows[:5]:
                        f.write(f"    {r}\n")
                    if len(rows) > 5:
                        f.write(f"    ... ({len(rows) - 5} more rows)\n")
                except sqlite3.Error as e:
                    f.write(f"  ERROR: {e}\n")
            else:
                f.write(f"  SKIP: database not found\n")
            f.write("\n")
    print(f"[EVIDENCE] Saved -> {query_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and verify Bird SQL Mini-Dev dataset",
        epilog=(
            "Without --verify, downloads both the HF dataset and "
            "SQLite databases."
        ),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run verification checks only (skip download)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if files already exist",
    )
    args = parser.parse_args()

    os.chdir(PROJECT_DIR)

    if args.verify:
        sys.exit(verify_all())

    print("Bird SQL Mini-Dev Downloader")
    print("=" * 40)

    ok1 = download_hf_dataset(force=args.force)
    ok2 = download_sqlite_databases(force=args.force)

    if ok1 and ok2:
        print("\n[DONE] All downloads complete.")
        print(f"  JSON: {JSON_PATH}")
        print(f"  DBs:  {DB_DIR}")
        print("Run with --verify to validate.")
    else:
        print("\n[ERROR] Some downloads failed.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
