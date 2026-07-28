"""
db/verify_schema.py
-------------------
Verifies the ODEE pipeline schema by:
  1. Running the migration SQL against an in-memory SQLite database
     (PostgreSQL-specific syntax is translated before execution).
  2. Asserting that every expected table, column, CHECK constraint, and index exists.

Run with:
    python db/verify_schema.py
"""

import sqlite3
import re
import sys

# ---------------------------------------------------------------------------
# Load and translate the migration SQL
# ---------------------------------------------------------------------------

MIGRATION_FILE = "db/migrations/0001_initial_schema.sql"


def load_and_translate(path: str) -> str:
    """Read the migration file and adapt PostgreSQL syntax to SQLite."""
    with open(path, "r", encoding="utf-8") as f:
        sql = f.read()

    # Type substitutions
    sql = re.sub(r"\bTIMESTAMPTZ\b", "TEXT", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bBIGSERIAL\b", "INTEGER", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bDECIMAL\(\d+,\s*\d+\)\b", "NUMERIC", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bJSONB\b", "TEXT", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bBOOLEAN\b", "INTEGER", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\bVARCHAR\(\d+\)\b", "TEXT", sql, flags=re.IGNORECASE)

    # DEFAULT function calls SQLite doesn't accept as column defaults
    sql = re.sub(r"\bDEFAULT\s+NOW\(\)", "DEFAULT CURRENT_TIMESTAMP", sql, flags=re.IGNORECASE)

    # Remove named constraint prefixes that SQLite ignores (keeps the CHECK body)
    # SQLite supports CONSTRAINT name CHECK(...) inline, so this is fine as-is.

    return sql


# ---------------------------------------------------------------------------
# Run migration
# ---------------------------------------------------------------------------

def split_sql_statements(sql: str) -> list:
    """
    Split SQL into individual statements on semicolons, correctly
    ignoring semicolons that appear inside -- line comments or /* */ block comments.
    """
    statements = []
    current = []
    i = 0
    n = len(sql)
    in_block_comment = False
    in_line_comment = False

    while i < n:
        ch = sql[i]
        peek = sql[i + 1] if i + 1 < n else ""

        if in_line_comment:
            current.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
        elif in_block_comment:
            current.append(ch)
            if ch == "*" and peek == "/":
                current.append(peek)
                i += 2
                in_block_comment = False
            else:
                i += 1
        elif ch == "-" and peek == "-":
            in_line_comment = True
            current.append(ch)
            i += 1
        elif ch == "/" and peek == "*":
            in_block_comment = True
            current.append(ch)
            i += 1
        elif ch == ";":
            stmt = "".join(current).strip()
            if stmt:
                statements.append(stmt)
            current = []
            i += 1
        else:
            current.append(ch)
            i += 1

    # Catch any trailing statement without a terminating semicolon
    stmt = "".join(current).strip()
    if stmt:
        statements.append(stmt)

    return statements


def create_schema(conn: sqlite3.Connection, sql: str) -> None:
    """Execute the full migration SQL statement by statement."""
    statements = split_sql_statements(sql)
    for stmt in statements:
        try:
            conn.execute(stmt)
        except sqlite3.Error as exc:
            print(f"[FAIL] Error executing statement:\n  {stmt[:200]}\n  Error: {exc}")
            sys.exit(1)
    conn.commit()


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------

def get_tables(conn: sqlite3.Connection) -> set:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    return {r[0] for r in rows}


def get_columns(conn: sqlite3.Connection, table: str) -> dict:
    """Return {column_name: column_info_dict} for the given table."""
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {r[1]: {"type": r[2], "notnull": r[3], "dflt_value": r[4], "pk": r[5]}
            for r in rows}


def get_indexes(conn: sqlite3.Connection) -> set:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index'"
    ).fetchall()
    return {r[0] for r in rows}


def get_create_sql(conn: sqlite3.Connection, name: str) -> str:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name=?", (name,)
    ).fetchone()
    return row[0] if row else ""


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------

EXPECTED_TABLES = {"curriculum_master", "questions", "error_log"}

EXPECTED_INDEXES = {
    "idx_questions_partition",
    "idx_questions_source",
    "idx_error_log_source",
    "idx_error_log_stage",
    "idx_curriculum_partition",
    "idx_curriculum_heading",
}

# Required columns per table: (column_name, notnull_expected)
QUESTIONS_REQUIRED_COLUMNS = [
    ("question_id",           True),
    ("board_id",              True),
    ("grade",                 True),
    ("subject",               True),
    ("language",              True),
    ("curriculum_id",         True),
    ("unit",                  False),
    ("topic",                 False),
    ("question_type",         True),
    ("question_text_en",      True),
    ("options",               False),
    ("correct_answer",        True),
    ("marks",                 True),
    ("difficulty",            True),
    ("cognitive_level",       True),
    ("riasec_tag",            False),
    ("answer_explanation_en", False),
    ("easy_explanation",      False),
    ("memory_tip",            False),
    ("common_mistakes",       False),
    ("source",                False),
    ("source_reference",      True),
    ("validation_status",     True),
    ("validated_at",          False),
    ("validated_by",          False),
    ("curriculum_status",     True),
    ("created_at",            True),
    ("updated_at",            True),
]

ERROR_LOG_REQUIRED_COLUMNS = [
    ("id",               True),
    ("source_reference", True),
    ("stage",            True),
    ("question_id",      False),
    ("reason",           True),
    ("raw_output",       False),
    ("field_name",       False),
    ("invalid_value",    False),
    ("timestamp",        True),
]

CURRICULUM_MASTER_REQUIRED_COLUMNS = [
    ("curriculum_id",   True),
    ("board_id",        True),
    ("grade",           True),
    ("subject",         True),
    ("chapter_heading", True),
    ("unit",            False),
    ("topic",           False),
    ("language",        True),
    ("is_active",       True),
    ("created_at",      True),
    ("updated_at",      True),
]


def assert_true(condition: bool, message: str, errors: list) -> None:
    if not condition:
        errors.append(f"[FAIL] {message}")
    else:
        print(f"  [OK]  {message}")


def verify_columns(conn, table, expected_columns, errors):
    cols = get_columns(conn, table)
    for col_name, notnull in expected_columns:
        if col_name not in cols:
            errors.append(f"[FAIL] {table}: missing column '{col_name}'")
        else:
            print(f"  [OK]  {table}.{col_name} exists")
            if notnull:
                # SQLite PRAGMA notnull: 1 = NOT NULL, 0 = nullable
                # Primary key columns implicitly NOT NULL
                is_pk = cols[col_name]["pk"] > 0
                is_notnull = cols[col_name]["notnull"] == 1 or is_pk
                assert_true(
                    is_notnull,
                    f"{table}.{col_name} is NOT NULL",
                    errors,
                )


def verify_check_in_sql(create_sql: str, values: list, label: str, errors: list) -> None:
    """Check that a CHECK constraint references all expected IN-list values."""
    for val in values:
        assert_true(
            val in create_sql,
            f"CHECK constraint contains '{val}' ({label})",
            errors,
        )


def verify_index_columns(conn, index_name, expected_cols_substr, errors):
    """Verify an index references the expected column(s) by inspecting its SQL."""
    sql = get_create_sql(conn, index_name)
    assert_true(bool(sql), f"Index '{index_name}' has CREATE INDEX SQL", errors)
    for col in expected_cols_substr:
        assert_true(
            col in sql,
            f"Index '{index_name}' references column '{col}'",
            errors,
        )


# ---------------------------------------------------------------------------
# Main verification routine
# ---------------------------------------------------------------------------

def run_verification() -> bool:
    errors = []

    # --- Build in-memory DB ---
    sql = load_and_translate(MIGRATION_FILE)
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    create_schema(conn, sql)
    print("Schema migration executed successfully.\n")

    # --- Tables ---
    print("=== Tables ===")
    actual_tables = get_tables(conn)
    for tbl in EXPECTED_TABLES:
        assert_true(tbl in actual_tables, f"Table '{tbl}' exists", errors)

    # --- Columns ---
    print("\n=== questions columns ===")
    verify_columns(conn, "questions", QUESTIONS_REQUIRED_COLUMNS, errors)

    print("\n=== error_log columns ===")
    verify_columns(conn, "error_log", ERROR_LOG_REQUIRED_COLUMNS, errors)

    print("\n=== curriculum_master columns ===")
    verify_columns(conn, "curriculum_master", CURRICULUM_MASTER_REQUIRED_COLUMNS, errors)

    # --- CHECK constraints (verified via CREATE TABLE SQL in sqlite_master) ---
    print("\n=== CHECK constraints ===")

    questions_sql = get_create_sql(conn, "questions")
    verify_check_in_sql(
        questions_sql,
        ["PENDING", "APPROVED", "REJECTED"],
        "validation_status",
        errors,
    )
    verify_check_in_sql(
        questions_sql,
        ["ACTIVE", "ORPHAN"],
        "curriculum_status",
        errors,
    )

    error_log_sql = get_create_sql(conn, "error_log")
    verify_check_in_sql(
        error_log_sql,
        ["INGEST", "EXTRACT", "NORMALIZE", "VALIDATE", "UPSERT"],
        "stage",
        errors,
    )

    # --- Indexes ---
    print("\n=== Indexes ===")
    actual_indexes = get_indexes(conn)
    for idx in EXPECTED_INDEXES:
        assert_true(idx in actual_indexes, f"Index '{idx}' exists", errors)

    # Spot-check key index columns
    verify_index_columns(conn, "idx_questions_partition",
                         ["board_id", "grade", "subject", "language"], errors)
    verify_index_columns(conn, "idx_questions_source",
                         ["source_reference"], errors)
    verify_index_columns(conn, "idx_error_log_source",
                         ["source_reference"], errors)
    verify_index_columns(conn, "idx_error_log_stage",
                         ["stage"], errors)
    verify_index_columns(conn, "idx_curriculum_partition",
                         ["board_id", "grade", "subject", "language"], errors)
    verify_index_columns(conn, "idx_curriculum_heading",
                         ["board_id", "grade", "subject", "chapter_heading"], errors)

    # --- Runtime constraint smoke-tests ---
    print("\n=== Runtime constraint smoke-tests ===")

    # validation_status CHECK
    try:
        conn.execute("""
            INSERT INTO questions
              (question_id, board_id, grade, subject, language, curriculum_id,
               question_type, question_text_en, correct_answer, marks,
               difficulty, cognitive_level, source_reference, validation_status,
               curriculum_status, created_at, updated_at)
            VALUES
              ('qid1','B','G','S','en','C1',
               'MCQ','Q text','A',1.0,
               'EASY','REMEMBER','src_ref_1','INVALID_STATUS',
               'ACTIVE',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)
        """)
        errors.append("[FAIL] validation_status CHECK should have rejected 'INVALID_STATUS'")
    except sqlite3.IntegrityError:
        print("  [OK]  validation_status CHECK rejects invalid values")

    # curriculum_status CHECK
    try:
        conn.execute("""
            INSERT INTO questions
              (question_id, board_id, grade, subject, language, curriculum_id,
               question_type, question_text_en, correct_answer, marks,
               difficulty, cognitive_level, source_reference, validation_status,
               curriculum_status, created_at, updated_at)
            VALUES
              ('qid2','B','G','S','en','C1',
               'MCQ','Q text','A',1.0,
               'EASY','REMEMBER','src_ref_1','PENDING',
               'INVALID_CURR',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)
        """)
        errors.append("[FAIL] curriculum_status CHECK should have rejected 'INVALID_CURR'")
    except sqlite3.IntegrityError:
        print("  [OK]  curriculum_status CHECK rejects invalid values")

    # error_log stage CHECK
    try:
        conn.execute("""
            INSERT INTO error_log (source_reference, stage, reason, timestamp)
            VALUES ('src', 'BAD_STAGE', 'reason', CURRENT_TIMESTAMP)
        """)
        errors.append("[FAIL] error_log.stage CHECK should have rejected 'BAD_STAGE'")
    except sqlite3.IntegrityError:
        print("  [OK]  error_log.stage CHECK rejects invalid values")

    # pipe character rejected in natural key fields
    for col, val in [
        ("board_id",         "BOARD|BAD"),
        ("grade",            "GR|ADE"),
        ("subject",          "SUB|JECT"),
        ("source_reference", "src|ref"),
    ]:
        try:
            conn.execute(f"""
                INSERT INTO questions
                  (question_id, board_id, grade, subject, language, curriculum_id,
                   question_type, question_text_en, correct_answer, marks,
                   difficulty, cognitive_level, source_reference, validation_status,
                   curriculum_status, created_at, updated_at)
                VALUES
                  ('qid_pipe_{col}',
                   {repr("BOARD|BAD") if col == "board_id" else repr("B")},
                   {repr("GR|ADE") if col == "grade" else repr("G")},
                   {repr("SUB|JECT") if col == "subject" else repr("S")},
                   'en','C1','MCQ','Q','A',1.0,'EASY','REMEMBER',
                   {repr("src|ref") if col == "source_reference" else repr("src")},
                   'PENDING','ACTIVE',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)
            """)
            errors.append(f"[FAIL] pipe-char CHECK on {col} should have rejected value with '|'")
        except sqlite3.IntegrityError:
            print(f"  [OK]  pipe-char CHECK on {col} rejects '|' values")

    conn.close()

    # --- Summary ---
    print()
    if errors:
        print("VERIFICATION FAILED:")
        for e in errors:
            print(" ", e)
        return False
    else:
        print("All checks passed. Schema is correct.")
        return True


if __name__ == "__main__":
    ok = run_verification()
    sys.exit(0 if ok else 1)
