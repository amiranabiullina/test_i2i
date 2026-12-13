"""Вспомогательные запросы для разбора исходных данных."""
import runtime
from pathlib import Path
import duckdb

HOUR = 3_600_000_000
DAY = 24 * HOUR


def connect(data_dir="public_dataset"):
    db = duckdb.connect(config={"threads": 4, "memory_limit": "5GB"})
    db.execute("SET enable_progress_bar=false")
    for name in ("catalog", "history", "requests", "requests_extra"):
        db.read_parquet(str(Path(data_dir) / f"{name}.parquet")).create_view(name)
    return db


def historical_requests(db, cutoff, user_mod=1):
    """Детерминированная выборка пользователей до вычисления меток."""
    db.execute(f"""
        CREATE TEMP TABLE q AS
        WITH anchors AS (
            SELECT h.user_id, c.microcat_id, c.region_id,
                   first(c.item_id ORDER BY event_time_offset_us DESC, c.item_id) anchor,
                   max(event_time_offset_us) anchor_t
            FROM history h JOIN catalog c USING (item_id)
            WHERE event_type='view' AND event_time_offset_us >= {cutoff - 6 * HOUR}
              AND event_time_offset_us < {cutoff} AND c.region_id IS NOT NULL
              AND hash(h.user_id) % {int(user_mod)} = 0
            GROUP BY h.user_id, c.microcat_id, c.region_id
        )
        SELECT row_number() OVER (ORDER BY a.user_id, a.anchor)::INTEGER qid,
               a.*, c.location_id anchor_location
        FROM anchors a JOIN catalog c ON c.item_id=a.anchor
    """)
