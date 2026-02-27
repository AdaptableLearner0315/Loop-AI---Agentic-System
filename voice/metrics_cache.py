"""Pre-aggregate parquet data into an in-memory dict for instant voice lookups.

Uses the same chdb session approach as the existing ClickHouseTool to load
parquet data, then runs aggregation queries to build a nested dict of
per-store KPIs (daily/weekly/monthly sales, order counts, top items, etc.).

This simulates a Redis cache — all lookups are O(1) dict access.
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chdb import session as chdb_session

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
CHDB_DIR = Path(__file__).parent.parent / "tmp" / "chdb_voice"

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
    "store_details": {
        "file": "store_details.parquet",
        "order_by": "store_id",
    },
}


def _table_exists(sess: chdb_session.Session, table_name: str) -> bool:
    try:
        result = (
            sess.query(
                f"SELECT 1 FROM system.tables WHERE database='db' AND name='{table_name}'",
                "CSV",
            )
            .bytes()
            .decode()
            .strip()
        )
        return bool(result)
    except Exception:
        return False


def _create_session(data_dir: Path) -> chdb_session.Session:
    """Create a chdb session and load parquet data for voice metrics."""
    CHDB_DIR.mkdir(parents=True, exist_ok=True)
    sess = chdb_session.Session(path=str(CHDB_DIR))
    sess.query("CREATE DATABASE IF NOT EXISTS db")

    for table_name, config in TABLE_CONFIGS.items():
        existing = (
            sess.query(f"SELECT count() FROM db.{table_name}", "CSV")
            .bytes()
            .decode()
            .strip()
            if _table_exists(sess, table_name)
            else "0"
        )
        if int(existing) > 0:
            logger.info(f"  db.{table_name}: {existing} rows (cached)")
            continue

        parquet_path = data_dir / config["file"]
        if not parquet_path.exists():
            logger.warning(f"Parquet file not found: {parquet_path}")
            continue

        abs_path = str(parquet_path.resolve())
        order_by = config.get("order_by", "tuple()")
        partition_by = config.get("partition_by")
        partition_clause = f"PARTITION BY {partition_by}" if partition_by else ""

        try:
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
            row_count = (
                sess.query(f"SELECT count() FROM db.{table_name}", "CSV")
                .bytes()
                .decode()
                .strip()
            )
            logger.info(f"  Loaded db.{table_name}: {row_count} rows")
        except Exception as e:
            logger.error(f"  FAILED to load db.{table_name}: {e}")

    return sess


def _query_to_rows(
    sess: chdb_session.Session, query: str
) -> List[Dict[str, str]]:
    """Run a query and return list of dicts (one per row)."""
    try:
        result = sess.query(query, "JSONEachRow")
        text = result.bytes().decode("utf-8").strip()
        if not text:
            return []
        rows = []
        for line in text.split("\n"):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    except Exception as e:
        logger.error(f"Query failed: {e}\nQuery: {query}")
        return []


def _safe_float(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


class MetricsCache:
    """In-memory pre-aggregated metrics for instant voice lookups."""

    def __init__(self, data_dir: Path = DATA_DIR):
        print("Voice metrics cache: loading data...")
        self._sess = _create_session(data_dir)
        self._cache: Dict[str, Any] = {}
        self._store_ids: List[int] = []
        self._default_store_id: Optional[int] = None
        self._data_date_range: Tuple[str, str] = ("", "")
        self._build_cache()
        print("Voice metrics cache: ready.")

    def _build_cache(self) -> None:
        """Pre-aggregate all metrics from loaded data."""
        # Discover store IDs
        stores = _query_to_rows(self._sess, "SELECT DISTINCT store_id FROM db.store_details ORDER BY store_id")
        self._store_ids = [int(r["store_id"]) for r in stores]
        if self._store_ids:
            self._default_store_id = self._store_ids[0]

        # Get date range of data
        date_range = _query_to_rows(
            self._sess,
            "SELECT min(toDate(order_date)) AS min_date, max(toDate(order_date)) AS max_date FROM db.order_level_metrics",
        )
        if date_range:
            self._data_date_range = (
                date_range[0].get("min_date", ""),
                date_range[0].get("max_date", ""),
            )

        # Use the max date in data as "today" for relative period calculations
        ref_date = self._data_date_range[1] if self._data_date_range[1] else datetime.now().strftime("%Y-%m-%d")

        # Build per-store metrics
        for store_id in self._store_ids:
            self._cache[str(store_id)] = self._aggregate_store(store_id, ref_date)

        # Build aggregate (all-stores) metrics
        self._cache["all"] = self._aggregate_all_stores(ref_date)

    def _aggregate_store(self, store_id: int, ref_date: str) -> Dict[str, Any]:
        """Aggregate KPIs for a single store."""
        metrics: Dict[str, Any] = {"store_id": store_id}

        # --- Sales by period ---
        for period_name, date_expr in [
            ("today", f"toDate(order_date) = toDate('{ref_date}')"),
            ("this_week", f"toDate(order_date) >= toStartOfWeek(toDate('{ref_date}'), 1) AND toDate(order_date) <= toDate('{ref_date}')"),
            ("last_week", f"toDate(order_date) >= toStartOfWeek(toDate('{ref_date}') - INTERVAL 7 DAY, 1) AND toDate(order_date) < toStartOfWeek(toDate('{ref_date}'), 1)"),
            ("this_month", f"toDate(order_date) >= toStartOfMonth(toDate('{ref_date}')) AND toDate(order_date) <= toDate('{ref_date}')"),
            ("last_month", f"toDate(order_date) >= toStartOfMonth(toDate('{ref_date}') - INTERVAL 1 MONTH) AND toDate(order_date) < toStartOfMonth(toDate('{ref_date}'))"),
            ("last_7_days", f"toDate(order_date) >= toDate('{ref_date}') - INTERVAL 7 DAY AND toDate(order_date) <= toDate('{ref_date}')"),
            ("last_30_days", f"toDate(order_date) >= toDate('{ref_date}') - INTERVAL 30 DAY AND toDate(order_date) <= toDate('{ref_date}')"),
        ]:
            rows = _query_to_rows(
                self._sess,
                f"""
                SELECT
                    sum(subtotal) AS total_sales,
                    count() AS order_count,
                    avg(subtotal) AS avg_order_value,
                    sum(net_payout) AS total_payout
                FROM db.order_level_metrics
                WHERE store_id = {store_id} AND {date_expr}
                """,
            )
            if rows:
                metrics[f"sales_{period_name}"] = _safe_float(rows[0].get("total_sales"))
                metrics[f"orders_{period_name}"] = int(_safe_float(rows[0].get("order_count")))
                metrics[f"aov_{period_name}"] = _safe_float(rows[0].get("avg_order_value"))
                metrics[f"payout_{period_name}"] = _safe_float(rows[0].get("total_payout"))

        # --- WoW comparison ---
        this_week_sales = metrics.get("sales_this_week", 0)
        last_week_sales = metrics.get("sales_last_week", 0)
        if last_week_sales > 0:
            metrics["sales_wow_change_pct"] = round(
                ((this_week_sales - last_week_sales) / last_week_sales) * 100, 1
            )
        else:
            metrics["sales_wow_change_pct"] = None

        # --- MoM comparison ---
        this_month_sales = metrics.get("sales_this_month", 0)
        last_month_sales = metrics.get("sales_last_month", 0)
        if last_month_sales > 0:
            metrics["sales_mom_change_pct"] = round(
                ((this_month_sales - last_month_sales) / last_month_sales) * 100, 1
            )
        else:
            metrics["sales_mom_change_pct"] = None

        # --- Top items (last 30 days) ---
        top_items = _query_to_rows(
            self._sess,
            f"""
            SELECT
                arrayJoin(item_list).item_name AS item_name,
                count() AS item_count,
                sum(subtotal) AS item_revenue
            FROM db.order_level_metrics
            WHERE store_id = {store_id}
                AND toDate(order_date) >= toDate('{ref_date}') - INTERVAL 30 DAY
            GROUP BY item_name
            ORDER BY item_count DESC
            LIMIT 5
            """,
        )
        metrics["top_items"] = [
            {
                "name": r.get("item_name", ""),
                "count": int(_safe_float(r.get("item_count"))),
                "revenue": _safe_float(r.get("item_revenue")),
            }
            for r in top_items
        ]

        # --- Delivery / fulfillment breakdown (last 30 days) ---
        fulfillment = _query_to_rows(
            self._sess,
            f"""
            SELECT
                fulfillment,
                count() AS cnt,
                sum(subtotal) AS revenue
            FROM db.order_level_metrics
            WHERE store_id = {store_id}
                AND toDate(order_date) >= toDate('{ref_date}') - INTERVAL 30 DAY
            GROUP BY fulfillment
            ORDER BY cnt DESC
            """,
        )
        metrics["fulfillment_breakdown"] = [
            {
                "type": r.get("fulfillment", ""),
                "orders": int(_safe_float(r.get("cnt"))),
                "revenue": _safe_float(r.get("revenue")),
            }
            for r in fulfillment
        ]

        # --- Channel breakdown (last 30 days) ---
        channels = _query_to_rows(
            self._sess,
            f"""
            SELECT
                channel,
                count() AS cnt,
                sum(subtotal) AS revenue
            FROM db.order_level_metrics
            WHERE store_id = {store_id}
                AND toDate(order_date) >= toDate('{ref_date}') - INTERVAL 30 DAY
            GROUP BY channel
            ORDER BY cnt DESC
            """,
        )
        metrics["channel_breakdown"] = [
            {
                "channel": r.get("channel", ""),
                "orders": int(_safe_float(r.get("cnt"))),
                "revenue": _safe_float(r.get("revenue")),
            }
            for r in channels
        ]

        # --- Error rate (last 30 days) ---
        errors = _query_to_rows(
            self._sess,
            f"""
            SELECT
                count() AS total_orders,
                countIf(error_category IS NOT NULL AND error_category != '') AS error_orders
            FROM db.order_level_metrics
            WHERE store_id = {store_id}
                AND toDate(order_date) >= toDate('{ref_date}') - INTERVAL 30 DAY
            """,
        )
        if errors:
            total = int(_safe_float(errors[0].get("total_orders")))
            errs = int(_safe_float(errors[0].get("error_orders")))
            metrics["error_rate_30d"] = round((errs / total) * 100, 1) if total > 0 else 0
            metrics["error_count_30d"] = errs
            metrics["total_orders_30d"] = total

        # --- Marketing spend (last 30 days) ---
        marketing = _query_to_rows(
            self._sess,
            f"""
            SELECT
                sum(campaign_cost) AS total_spend,
                sum(campaign_sales) AS campaign_revenue,
                sum(campaign_orders) AS campaign_order_count
            FROM db.campaign_kpi
            WHERE store_id = {store_id}
                AND toDate(campaign_date) >= toDate('{ref_date}') - INTERVAL 30 DAY
            """,
        )
        if marketing:
            spend = _safe_float(marketing[0].get("total_spend"))
            rev = _safe_float(marketing[0].get("campaign_revenue"))
            metrics["marketing_spend_30d"] = spend
            metrics["marketing_revenue_30d"] = rev
            metrics["marketing_roi_30d"] = round(rev / spend, 2) if spend > 0 else None

        return metrics

    def _aggregate_all_stores(self, ref_date: str) -> Dict[str, Any]:
        """Aggregate KPIs across all stores."""
        metrics: Dict[str, Any] = {"store_id": "all"}

        for period_name, date_expr in [
            ("this_week", f"toDate(order_date) >= toStartOfWeek(toDate('{ref_date}'), 1) AND toDate(order_date) <= toDate('{ref_date}')"),
            ("last_week", f"toDate(order_date) >= toStartOfWeek(toDate('{ref_date}') - INTERVAL 7 DAY, 1) AND toDate(order_date) < toStartOfWeek(toDate('{ref_date}'), 1)"),
            ("this_month", f"toDate(order_date) >= toStartOfMonth(toDate('{ref_date}')) AND toDate(order_date) <= toDate('{ref_date}')"),
            ("last_month", f"toDate(order_date) >= toStartOfMonth(toDate('{ref_date}') - INTERVAL 1 MONTH) AND toDate(order_date) < toStartOfMonth(toDate('{ref_date}'))"),
            ("last_7_days", f"toDate(order_date) >= toDate('{ref_date}') - INTERVAL 7 DAY AND toDate(order_date) <= toDate('{ref_date}')"),
            ("last_30_days", f"toDate(order_date) >= toDate('{ref_date}') - INTERVAL 30 DAY AND toDate(order_date) <= toDate('{ref_date}')"),
        ]:
            rows = _query_to_rows(
                self._sess,
                f"""
                SELECT
                    sum(subtotal) AS total_sales,
                    count() AS order_count,
                    avg(subtotal) AS avg_order_value,
                    sum(net_payout) AS total_payout
                FROM db.order_level_metrics
                WHERE {date_expr}
                """,
            )
            if rows:
                metrics[f"sales_{period_name}"] = _safe_float(rows[0].get("total_sales"))
                metrics[f"orders_{period_name}"] = int(_safe_float(rows[0].get("order_count")))
                metrics[f"aov_{period_name}"] = _safe_float(rows[0].get("avg_order_value"))

        # WoW
        tw = metrics.get("sales_this_week", 0)
        lw = metrics.get("sales_last_week", 0)
        if lw > 0:
            metrics["sales_wow_change_pct"] = round(((tw - lw) / lw) * 100, 1)

        # MoM
        tm = metrics.get("sales_this_month", 0)
        lm = metrics.get("sales_last_month", 0)
        if lm > 0:
            metrics["sales_mom_change_pct"] = round(((tm - lm) / lm) * 100, 1)

        return metrics

    @property
    def store_ids(self) -> List[int]:
        return self._store_ids

    @property
    def default_store_id(self) -> Optional[int]:
        return self._default_store_id

    @property
    def data_date_range(self) -> Tuple[str, str]:
        return self._data_date_range

    def get_metric(
        self,
        metric: str,
        period: str = "this_week",
        store_id: Optional[int] = None,
    ) -> Any:
        """Look up a single pre-computed metric.

        Args:
            metric: One of "sales", "orders", "aov", "payout"
            period: One of "today", "this_week", "last_week", "this_month",
                    "last_month", "last_7_days", "last_30_days"
            store_id: Specific store or None for all-stores aggregate.

        Returns:
            The metric value or None if not found.
        """
        key = str(store_id) if store_id else "all"
        store_data = self._cache.get(key, {})
        return store_data.get(f"{metric}_{period}")

    def get_store_metrics(self, store_id: Optional[int] = None) -> Dict[str, Any]:
        """Get all pre-computed metrics for a store (or all stores)."""
        key = str(store_id) if store_id else "all"
        return self._cache.get(key, {})

    def get_headline(
        self,
        topic: str,
        store_id: Optional[int] = None,
    ) -> str:
        """Generate a voice-friendly headline for a topic.

        Args:
            topic: One of "sales", "orders", "marketing", "errors", "top_items",
                   "channels", "fulfillment"
            store_id: Specific store or None for aggregate.

        Returns:
            A concise, voice-friendly summary string.
        """
        key = str(store_id) if store_id else "all"
        data = self._cache.get(key, {})
        if not data:
            return "I don't have data for that store yet."

        if topic == "sales":
            return self._headline_sales(data)
        elif topic == "orders":
            return self._headline_orders(data)
        elif topic == "marketing":
            return self._headline_marketing(data)
        elif topic == "errors":
            return self._headline_errors(data)
        elif topic == "top_items":
            return self._headline_top_items(data)
        elif topic == "channels":
            return self._headline_channels(data)
        elif topic == "fulfillment":
            return self._headline_fulfillment(data)
        else:
            return f"I have data on sales, orders, marketing, errors, top items, channels, and fulfillment."

    def _headline_sales(self, data: Dict[str, Any]) -> str:
        week_sales = data.get("sales_this_week", 0)
        wow = data.get("sales_wow_change_pct")
        month_sales = data.get("sales_this_month", 0)

        parts = []
        if week_sales:
            parts.append(f"This week's sales are at ${week_sales:,.0f}")
        if wow is not None:
            direction = "up" if wow > 0 else "down"
            parts.append(f"{direction} {abs(wow):.1f}% from last week")
        if month_sales:
            parts.append(f"Month to date is ${month_sales:,.0f}")

        return ". ".join(parts) + "." if parts else "No sales data available for this period."

    def _headline_orders(self, data: Dict[str, Any]) -> str:
        week_orders = data.get("orders_this_week", 0)
        aov = data.get("aov_this_week", 0)
        parts = []
        if week_orders:
            parts.append(f"You've had {week_orders:,} orders this week")
        if aov:
            parts.append(f"with an average order value of ${aov:,.2f}")
        return ", ".join(parts) + "." if parts else "No order data available."

    def _headline_marketing(self, data: Dict[str, Any]) -> str:
        spend = data.get("marketing_spend_30d", 0)
        rev = data.get("marketing_revenue_30d", 0)
        roi = data.get("marketing_roi_30d")
        parts = []
        if spend:
            parts.append(f"You've spent ${spend:,.0f} on marketing in the last 30 days")
        if rev:
            parts.append(f"generating ${rev:,.0f} in campaign revenue")
        if roi is not None:
            parts.append(f"That's a {roi:.1f}x return on investment")
        return ". ".join(parts) + "." if parts else "No marketing data available."

    def _headline_errors(self, data: Dict[str, Any]) -> str:
        rate = data.get("error_rate_30d", 0)
        count = data.get("error_count_30d", 0)
        total = data.get("total_orders_30d", 0)
        if total:
            return f"Your error rate is {rate}% over the last 30 days, with {count} errors out of {total:,} orders."
        return "No error data available."

    def _headline_top_items(self, data: Dict[str, Any]) -> str:
        items = data.get("top_items", [])
        if not items:
            return "No item data available."
        top3 = items[:3]
        item_strs = [f"{it['name']} with {it['count']} orders" for it in top3]
        return "Your top sellers are " + ", ".join(item_strs) + "."

    def _headline_channels(self, data: Dict[str, Any]) -> str:
        channels = data.get("channel_breakdown", [])
        if not channels:
            return "No channel data available."
        top = channels[0]
        return f"Your top channel is {top['channel']} with {top['orders']:,} orders and ${top['revenue']:,.0f} in revenue."

    def _headline_fulfillment(self, data: Dict[str, Any]) -> str:
        breakdown = data.get("fulfillment_breakdown", [])
        if not breakdown:
            return "No fulfillment data available."
        top = breakdown[0]
        return f"Most orders are {top['type'].replace('_', ' ').lower()}, accounting for {top['orders']:,} orders."

    def get_tangential_insight(self, store_id: Optional[int] = None, exclude_topic: str = "") -> str:
        """Return an interesting insight about a different topic than the current one.

        Used as filler content during long Tier 2 analyses.

        Args:
            store_id: Store to get insight for (or all stores).
            exclude_topic: Topic currently being discussed (will pick a different one).

        Returns:
            A voice-friendly insight string.
        """
        key = str(store_id) if store_id else "all"
        data = self._cache.get(key, {})
        if not data:
            return ""

        # Map topics to insight generators
        insights = []

        if exclude_topic != "top_items":
            items = data.get("top_items", [])
            if items:
                top = items[0]
                insights.append(f"your top seller lately is {top['name']} with {top['count']} orders")

        if exclude_topic != "marketing":
            roi = data.get("marketing_roi_30d")
            if roi is not None and roi > 0:
                insights.append(f"your marketing is returning {roi:.1f}x on investment")

        if exclude_topic != "sales":
            wow = data.get("sales_wow_change_pct")
            if wow is not None:
                direction = "up" if wow > 0 else "down"
                insights.append(f"week over week sales are {direction} {abs(wow):.1f} percent")

        if exclude_topic != "channels":
            channels = data.get("channel_breakdown", [])
            if channels:
                top_ch = channels[0]
                insights.append(f"your top channel is {top_ch['channel']} with {top_ch['orders']} orders")

        if exclude_topic != "errors":
            rate = data.get("error_rate_30d", 0)
            if rate and rate > 0:
                insights.append(f"your error rate is sitting at {rate}% over the last 30 days")

        if not insights:
            return ""

        import random
        return insights[random.randint(0, len(insights) - 1)]

    def run_adhoc_query(self, query: str) -> List[Dict[str, str]]:
        """Run an ad-hoc SQL query against the voice chdb session.

        Used by Tier 2 handler for deep analysis that goes beyond cached metrics.
        """
        return _query_to_rows(self._sess, query)
