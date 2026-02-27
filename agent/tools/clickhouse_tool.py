import csv
import io
import json
import logging
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, Optional, Tuple

import yaml
from chdb import session as chdb_session
from agno.tools import Toolkit
from pydantic import BaseModel

logger = logging.getLogger(__name__)

SCHEMA_DIR = Path(__file__).parent.parent / "knowledge" / "schema"
DATA_DIR = Path(__file__).parent.parent.parent / "data"
TEMP_DIR = Path(__file__).parent.parent.parent / "tmp"
CHDB_DIR = Path(__file__).parent.parent.parent / "tmp" / "chdb_data"

# Table configs: filename, ORDER BY, optional PARTITION BY
TABLE_CONFIGS = {
    "order_level_metrics": {
        "file": "order_level_metrics.parquet",
        "order_by": "store_id",
        "partition_by": "toYYYYMM(order_date)",
    },
    "campaign_kpi": {
        "file": "campaign_kpi.parquet",
        "order_by": "store_id",
        "partition_by": "toYYYYMM(campaign_date)",
    },
    "campaign_order_mapping": {
        "file": "campaign_order_mapping.parquet",
        "order_by": "store_id",
        "partition_by": "toYYYYMM(campaign_date)",
    },
    "store_details": {
        "file": "store_details.parquet",
        "order_by": "store_id",
    },
}


class ColumnDef(BaseModel):
    name: str
    type: str
    description: str = ""


class TableSchemaDef(BaseModel):
    table: str
    description: str = ""
    when_to_use: str = ""
    unique_key: List[str] = []
    columns: List[ColumnDef] = []
    relationships: Optional[Dict[str, Any]] = None
    derived_metrics: Optional[Dict[str, str]] = None
    important_notes: str = ""


class SchemaManager:
    """Loads YAML schema files from the knowledge/schema directory."""

    def __init__(self, schema_dir: Path = SCHEMA_DIR):
        self.schema_dir = schema_dir
        self._registry: Dict[str, TableSchemaDef] = {}
        self._discover()

    def _discover(self) -> None:
        if not self.schema_dir.exists():
            logger.warning(f"Schema directory does not exist: {self.schema_dir}")
            return
        for yaml_file in self.schema_dir.glob("*.yaml"):
            if yaml_file.name.startswith("__"):
                continue
            try:
                with open(yaml_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                schema = TableSchemaDef.model_validate(data)
                self._registry[schema.table] = schema
            except Exception as e:
                logger.error(f"Failed to load {yaml_file}: {e}")

    def get_table_names(self) -> List[str]:
        return list(self._registry.keys())

    def get_schema(self, table_name: str) -> Optional[TableSchemaDef]:
        return self._registry.get(table_name)

    def get_schema_yaml(self, table_name: str) -> str:
        schema = self.get_schema(table_name)
        if not schema:
            return f"# No schema found for table '{table_name}'"
        return yaml.dump(schema.model_dump(exclude_none=True), default_flow_style=False, sort_keys=False)

    def get_summaries(self) -> str:
        parts = []
        for name, schema in self._registry.items():
            desc = schema.description.strip().split("\n")[0] if schema.description else ""
            parts.append(f"<{name}>\nDescription: {desc}\nWhen to use: {schema.when_to_use.strip()}\n</{name}>")
        return "\n".join(parts)


def _create_session(data_dir: Path, chdb_dir: Path = CHDB_DIR) -> chdb_session.Session:
    """Create a persistent chdb Session. Only loads parquet data on first run."""
    chdb_dir.mkdir(parents=True, exist_ok=True)
    sess = chdb_session.Session(path=str(chdb_dir))
    sess.query("CREATE DATABASE IF NOT EXISTS db")

    for table_name, config in TABLE_CONFIGS.items():
        # Check if table already has data (persistent from previous run)
        existing = sess.query(
            f"SELECT count() FROM db.{table_name}", "CSV"
        ).bytes().decode().strip() if _table_exists(sess, table_name) else "0"

        if int(existing) > 0:
            print(f"  db.{table_name}: {existing} rows (cached)")
            continue

        parquet_path = data_dir / config["file"]
        if not parquet_path.exists():
            logger.warning(f"Parquet file not found: {parquet_path}")
            continue
        abs_path = str(parquet_path.resolve())
        order_by = config.get("order_by", "tuple()")
        partition_by = config.get("partition_by")
        try:
            partition_clause = f"PARTITION BY {partition_by}" if partition_by else ""
            sess.query(
                f"CREATE TABLE IF NOT EXISTS db.{table_name} "
                f"ENGINE = MergeTree() ORDER BY ({order_by}) {partition_clause} "
                f"SETTINGS allow_nullable_key = 1, index_granularity = 8192 "
                f"AS SELECT * FROM file('{abs_path}', Parquet) WHERE 1=0"
            )
            sess.query(
                f"INSERT INTO db.{table_name} "
                f"SELECT * FROM file('{abs_path}', Parquet)"
            )
            row_count = sess.query(
                f"SELECT count() FROM db.{table_name}", "CSV"
            ).bytes().decode().strip()
            logger.info(f"Loaded {row_count} rows into db.{table_name}")
            print(f"  Loaded db.{table_name}: {row_count} rows")
        except Exception as e:
            logger.error(f"Failed to load {table_name}: {e}")
            print(f"  FAILED to load db.{table_name}: {e}")

    return sess


def _table_exists(sess: chdb_session.Session, table_name: str) -> bool:
    """Check if a table exists in the db database."""
    try:
        result = sess.query(
            f"SELECT 1 FROM system.tables WHERE database='db' AND name='{table_name}'",
            "CSV"
        ).bytes().decode().strip()
        return bool(result)
    except Exception:
        return False


def _parse_csv_text(csv_text: str) -> Tuple[List[str], List[List[str]]]:
    """Parse CSV text into headers and rows."""
    reader = csv.reader(io.StringIO(csv_text))
    rows = list(reader)
    if not rows:
        return [], []
    return rows[0], rows[1:]


def _format_preview(headers: List[str], rows: List[List[str]], limit: int = 10) -> str:
    """Format first N rows as a readable table string."""
    preview_rows = rows[:limit]
    lines = [",".join(headers)]
    for row in preview_rows:
        lines.append(",".join(row))
    return "\n".join(lines)


class ClickHouseTool(Toolkit):
    """In-memory ClickHouse toolkit using chdb.

    Loads parquet data files on init and provides SQL query execution,
    schema discovery, keyword search, and local temp file management.
    Query results are saved as CSV files in the tmp/ directory.
    """

    def __init__(self, data_dir: Path = DATA_DIR, temp_dir: Path = TEMP_DIR):
        self.schema_manager = SchemaManager()
        self._temp_dir = temp_dir
        self._temp_dir.mkdir(parents=True, exist_ok=True)

        # Create a persistent chdb session with loaded data
        print("Loading data into in-memory ClickHouse...")
        self._session = _create_session(data_dir)
        print("Data loading complete.")

        tools: List[Any] = [
            self.run_query,
            self.get_table_schema,
            self.search_keyword,
            self.list_temp_files,
        ]
        super().__init__(
            name="clickhouse_toolkit",
            tools=tools,
            instructions=self._get_instructions(),
            add_instructions=True,
        )

    def _save_csv(self, csv_text: str, prefix: str = "result") -> str:
        """Save CSV text to a local temp file and return the absolute path."""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
        filename = f"{prefix}_{timestamp}.csv"
        filepath = self._temp_dir / filename
        filepath.write_text(csv_text, encoding="utf-8")
        return str(filepath.resolve())

    def run_query(self, query: str, description: str = "") -> str:
        """Execute a SQL query against the in-memory ClickHouse engine.

        Tables live in the 'db' database. Use db.table_name in your queries
        (e.g., db.order_level_metrics, db.store_details, db.campaign_kpi).

        Results are saved as CSV files in the tmp/ directory. The response
        includes a data preview, row/column count, and the csv_path to the
        full dataset.

        :param query: The ClickHouse SQL query to execute
        :param description: Brief description of what this query computes
        :return: JSON with csv_path, data_shape, data_head, and metadata
        """
        try:
            result = self._session.query(query, "CSVWithNames")
            csv_text = result.bytes().decode("utf-8")

            if not csv_text.strip():
                return json.dumps({"result": "Query returned 0 rows.", "query": query})

            # Parse and compute metadata
            headers, rows = _parse_csv_text(csv_text)
            row_count = len(rows)
            col_count = len(headers)

            # Save full result to local CSV
            view_name = description.lower().replace(" ", "_")[:40] if description else "result"
            csv_path = self._save_csv(csv_text, prefix=view_name)

            # Build preview (first 10 rows)
            preview_limit = min(10, row_count)
            data_head = _format_preview(headers, rows, limit=preview_limit)

            response: Dict[str, Any] = {
                "csv_path": csv_path,
                "data_shape": [row_count, col_count],
                "data_head": data_head,
                "data_preview_rows": preview_limit,
                "description": description,
                "query": query,
            }

            if row_count > preview_limit:
                response["note"] = (
                    f"Preview shows first {preview_limit} of {row_count} rows. "
                    f"Full dataset saved to: {csv_path}"
                )

            return json.dumps(response)
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            return json.dumps({"error": str(e), "query": query})

    def list_temp_files(self, limit: int = 10) -> str:
        """List recently saved query result CSV files.

        Use this to find previously saved datasets when you need to
        reference or re-read them.

        :param limit: Maximum number of files to return (default 10)
        :return: JSON list of temp files with name, size, and path
        """
        csv_files = sorted(
            self._temp_dir.glob("*.csv"),
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )[:limit]

        entries = []
        for f in csv_files:
            size_kb = round(f.stat().st_size / 1024, 1)
            entries.append({
                "name": f.name,
                "size_kb": size_kb,
                "path": str(f.resolve()),
            })

        return json.dumps({"temp_files": entries, "count": len(entries)})

    def get_table_schema(self, table_name: str) -> str:
        """Get complete schema information for a table.

        Returns the YAML schema definition including columns, relationships,
        derived metrics, and usage notes. Always call this before writing
        queries against a table.

        :param table_name: Name of the table (e.g., 'order_level_metrics', 'store_details')
        :return: YAML-formatted schema or error JSON
        """
        schema_yaml = self.schema_manager.get_schema_yaml(table_name)

        if schema_yaml.startswith("# No schema found"):
            available = self.schema_manager.get_table_names()
            return json.dumps({
                "error": f"Table '{table_name}' not found",
                "available_tables": available,
            })

        return schema_yaml

    def search_keyword(self, table_name: str, column: str, patterns: List[str]) -> str:
        """Search a string column for keyword matches using multiMatchAny.

        Use this to discover exact values in a column before filtering.
        For example, search store_details.location for a city keyword.

        :param table_name: Name of the table to search
        :param column: Column name to search (must be a string column)
        :param patterns: List of search patterns (strings or regex)
        :return: CSV result with matching values or error JSON
        """
        try:
            if table_name not in self.schema_manager.get_table_names():
                return json.dumps({
                    "error": f"Table '{table_name}' not found",
                    "available_tables": self.schema_manager.get_table_names(),
                })

            if not column or not patterns:
                return json.dumps({"error": "'column' and 'patterns' are required"})

            regex_patterns: List[str] = []
            for p in patterns:
                if not p or not p.strip():
                    continue
                escaped = p.replace("'", "''")
                regex_patterns.append(f"(?i){escaped}")

            if not regex_patterns:
                return json.dumps({"error": "No valid patterns provided"})

            pattern_array = "[" + ", ".join(f"'{p}'" for p in regex_patterns) + "]"

            query = f"""
            SELECT
                {column} AS match_value,
                max(toFloat64(multiMatchAny(toString({column}), {pattern_array}))) AS match_score
            FROM db.{table_name}
            WHERE {column} IS NOT NULL
            GROUP BY {column}
            HAVING max(toFloat64(multiMatchAny(toString({column}), {pattern_array}))) > 0
            ORDER BY match_score DESC, match_value
            LIMIT 50
            """

            result = self._session.query(query, "CSVWithNames")
            csv_text = result.bytes().decode("utf-8")

            if not csv_text.strip():
                return "No matches found."

            return csv_text

        except Exception as e:
            logger.error(f"Error searching {table_name}.{column}: {e}")
            return json.dumps({"error": str(e)})

    def _get_instructions(self) -> str:
        """Build toolkit instructions including table summaries."""
        summaries = self.schema_manager.get_summaries()

        return dedent("""
            <clickhouse_toolkit_instructions>
            ## Overview
            In-memory ClickHouse toolkit for querying business data loaded from parquet files.

            **IMPORTANT: All tables are in the `db` database. Always use `db.table_name` in queries.**
            Example: `SELECT * FROM db.store_details LIMIT 5`

            ## Tools
            - `run_query(query, description)` — Execute SQL, save result as local CSV, return preview + path
            - `get_table_schema(table_name)` — Get full schema definition for a table
            - `search_keyword(table_name, column, patterns)` — Search string columns for keyword matches
            - `list_temp_files(limit)` — List previously saved CSV result files

            ## Workflow
            1. **Discovery** — Call `get_table_schema` before querying a table for the first time
            2. **Search** — Use `search_keyword` when values are ambiguous (e.g., locations, campaign names)
            3. **Query** — Build and run SQL with confirmed column names and values using `db.table_name`

            ## Query Results
            Each `run_query` call returns JSON with:
            - `csv_path`: Local filesystem path to the full CSV dataset
            - `data_shape`: [rows, columns]
            - `data_head`: Preview of first rows (up to 10)
            - `data_preview_rows`: Number of preview rows shown
            - Use `list_temp_files()` to find previously saved datasets

            ## ClickHouse SQL Best Practices
            - **Always prefix tables with `db.`** (e.g., `db.order_level_metrics`)
            - **Always alias every column** using `AS`
            - Qualify columns in JOINs and CTEs (e.g., `t.column`)
            - Keep aggregate aliases distinct from raw columns
            - For ratios: `SUM(numerator) / NULLIF(SUM(denominator), 0)`
            - Each call executes a single statement (no semicolons)
            - Use `toDate(column)` or date functions for timestamp columns

            ## Available Tables
            """) + summaries + "\n</clickhouse_toolkit_instructions>"
