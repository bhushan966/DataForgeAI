"""
File Parser — converts ANY format to pandas DataFrame.
This is a utility called before any agent runs.
Handles: CSV, Excel, JSON, SQL, Parquet, TSV, TXT, SQLite
"""
import pandas as pd
import json
import re
import chardet
from pathlib import Path
from app.core.logging import get_logger

logger = get_logger(__name__)


def parse_any_file(file_path: str) -> pd.DataFrame:
    """
    Master parser — detects format and routes to correct parser.
    Returns a clean pandas DataFrame regardless of input format.
    """
    path = Path(file_path)
    ext = path.suffix.lower().strip(".")

    logger.info(f"[FileParser] Parsing {path.name} | ext={ext}")

    parsers = {
        "csv":     _parse_csv,
        "tsv":     _parse_tsv,
        "xlsx":    _parse_excel,
        "xls":     _parse_excel,
        "json":    _parse_json,
        "parquet": _parse_parquet,
        "sql":     _parse_sql,
        "txt":     _parse_txt,
        "db":      _parse_sqlite,
        "sqlite":  _parse_sqlite,
        "sqlite3": _parse_sqlite,
    }

    parser = parsers.get(ext)
    if not parser:
        # Last resort — try CSV with auto-detection
        logger.warning(f"[FileParser] Unknown extension {ext} — attempting auto-detect")
        return _parse_txt(path)

    df = parser(path)
    logger.info(f"[FileParser] Parsed successfully | shape={df.shape}")
    return df


def parse_multiple_files(file_paths: list[dict]) -> list[dict]:
    """
    Parse multiple uploaded files.
    Returns: [{"name": str, "df": DataFrame}, ...]
    """
    results = []
    for file_info in file_paths:
        try:
            df = parse_any_file(file_info["path"])
            results.append({
                "name": file_info["name"],
                "df": df,
                "shape": df.shape,
                "columns": df.columns.tolist(),
            })
            logger.info(f"[FileParser] Parsed {file_info['name']} | shape={df.shape}")
        except Exception as e:
            logger.error(f"[FileParser] Failed to parse {file_info['name']}: {e}")
    return results


# ── Individual parsers ─────────────────────────────────────

def _detect_encoding(path: Path) -> str:
    with open(path, "rb") as f:
        raw = f.read(100_000)
    result = chardet.detect(raw)
    encoding = result.get("encoding") or "utf-8"
    logger.info(f"[FileParser] Encoding detected: {encoding}")
    return encoding


def _parse_csv(path: Path) -> pd.DataFrame:
    encoding = _detect_encoding(path)
    # Auto-detect delimiter
    with open(path, "r", encoding=encoding, errors="replace") as f:
        sample = f.read(8192)
    import csv
    try:
        dialect = csv.Sniffer().sniff(sample)
        delimiter = dialect.delimiter
    except Exception:
        delimiter = ","
    logger.info(f"[FileParser] CSV delimiter: {repr(delimiter)}")
    return pd.read_csv(
        path,
        sep=delimiter,
        encoding=encoding,
        on_bad_lines="skip",
        low_memory=False,
    )


def _parse_tsv(path: Path) -> pd.DataFrame:
    encoding = _detect_encoding(path)
    return pd.read_csv(path, sep="\t", encoding=encoding, on_bad_lines="skip")


def _parse_excel(path: Path) -> pd.DataFrame:
    xl = pd.ExcelFile(path)
    # Pick sheet with most rows
    best_sheet, best_rows = None, -1
    for sheet in xl.sheet_names:
        df = xl.parse(sheet, nrows=5)
        row_count = len(xl.parse(sheet))
        if row_count > best_rows:
            best_rows = row_count
            best_sheet = sheet
    logger.info(f"[FileParser] Excel: selected sheet='{best_sheet}' | rows={best_rows}")
    return xl.parse(best_sheet)


def _parse_json(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)

    if isinstance(data, list):
        return pd.json_normalize(data)

    if isinstance(data, dict):
        # Try common wrapper keys
        for key in ["data", "records", "rows", "results", "items", "values"]:
            if key in data and isinstance(data[key], list):
                return pd.json_normalize(data[key])
        # Single record dict
        return pd.json_normalize([data])

    raise ValueError(f"Cannot parse JSON structure: {type(data)}")


def _parse_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def _parse_sql(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    # Extract INSERT INTO statements
    pattern = re.compile(
        r"INSERT\s+INTO\s+[`\"']?(\w+)[`\"']?\s*\(([^)]+)\)\s*VALUES\s*(.+?);",
        re.IGNORECASE | re.DOTALL
    )
    matches = pattern.findall(content)

    if not matches:
        raise ValueError("No INSERT INTO statements found in SQL file")

    # Group by table name
    tables = {}
    for table_name, cols_str, vals_str in matches:
        columns = [c.strip().strip("`\"'") for c in cols_str.split(",")]
        rows = re.findall(r"\(([^)]+)\)", vals_str)
        data = []
        for row in rows:
            vals = [v.strip().strip("'\"") for v in row.split(",")]
            if len(vals) == len(columns):
                data.append(vals)
        if table_name not in tables:
            tables[table_name] = {"columns": columns, "data": []}
        tables[table_name]["data"].extend(data)

    if len(tables) == 1:
        table = list(tables.values())[0]
        return pd.DataFrame(table["data"], columns=table["columns"])

    # Multiple tables — return largest
    largest = max(tables.items(), key=lambda x: len(x[1]["data"]))
    logger.info(f"[FileParser] SQL: multiple tables found, using '{largest[0]}'")
    return pd.DataFrame(largest[1]["data"], columns=largest[1]["columns"])


def _parse_txt(path: Path) -> pd.DataFrame:
    encoding = _detect_encoding(path)
    for sep in [",", "\t", "|", ";", " "]:
        try:
            df = pd.read_csv(path, sep=sep, encoding=encoding, on_bad_lines="skip")
            if len(df.columns) > 1:
                logger.info(f"[FileParser] TXT: delimiter={repr(sep)}")
                return df
        except Exception:
            continue
    # Single column fallback
    return pd.read_csv(path, encoding=encoding)


def _parse_sqlite(path: Path) -> pd.DataFrame:
    import sqlite3
    conn = sqlite3.connect(str(path))
    # Get all tables
    tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)
    if tables.empty:
        raise ValueError("No tables found in SQLite database")
    # Use largest table
    best_table, best_rows = None, -1
    for table_name in tables["name"].tolist():
        count = pd.read_sql(f"SELECT COUNT(*) as cnt FROM {table_name}", conn)["cnt"][0]
        if count > best_rows:
            best_rows = count
            best_table = table_name
    logger.info(f"[FileParser] SQLite: selected table='{best_table}' | rows={best_rows}")
    df = pd.read_sql(f"SELECT * FROM {best_table}", conn)
    conn.close()
    return df