"""SQLite database operations for BTC data."""

import sqlite3
from pathlib import Path
from typing import Optional
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


def get_db_path() -> Path:
    """Get path to SQLite database."""
    db_dir = Path(__file__).parent.parent / "data" / "database"
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir / "btc_data.db"


def get_engine() -> Engine:
    """Create SQLAlchemy engine for database."""
    db_path = get_db_path()
    return create_engine(f"sqlite:///{db_path}", echo=False)


def init_database() -> None:
    """Initialize database - table will be created dynamically if needed."""
    # Table creation is now handled dynamically in save_data
    pass


def get_data(
    start_time: Optional[int] = None,
    end_time: Optional[int] = None,
    limit: Optional[int] = None
) -> pd.DataFrame:
    """Get data from database."""
    engine = get_engine()
    
    query = "SELECT * FROM btc_data WHERE 1=1"
    params = {}
    
    if start_time is not None:
        query += " AND time >= :start_time"
        params["start_time"] = start_time
    
    if end_time is not None:
        query += " AND time <= :end_time"
        params["end_time"] = end_time
    
    query += " ORDER BY time ASC"
    
    if limit is not None:
        query += " LIMIT :limit"
        params["limit"] = limit
    
    return pd.read_sql(query, engine, params=params)


def save_data(df: pd.DataFrame, if_exists: str = "append", chunk_size: int = 1000) -> None:
    """Save DataFrame to database in chunks to avoid parameter limits."""
    engine = get_engine()
    
    # Get existing table columns if table exists
    with engine.connect() as conn:
        result = conn.execute(text("SELECT name FROM sqlite_master WHERE type='table' AND name='btc_data'"))
        table_exists = result.fetchone() is not None
        
        if table_exists and if_exists == "replace":
            conn.execute(text("DROP TABLE IF EXISTS btc_data"))
            conn.commit()
            table_exists = False
        
        if not table_exists:
            # Create table dynamically based on DataFrame columns
            create_table_dynamic(df, conn)
            if_exists = "append"
    
    # Filter DataFrame to only include columns that exist in table
    with engine.connect() as conn:
        result = conn.execute(text("PRAGMA table_info(btc_data)"))
        table_columns = [row[1] for row in result.fetchall()]
    
    # Only keep columns that exist in table
    available_columns = [col for col in df.columns if col in table_columns]
    df_filtered = df[available_columns].copy()
    
    if len(available_columns) == 0:
        raise ValueError("No matching columns between DataFrame and database table")
    
    # Save in chunks to avoid SQL parameter limits
    total_rows = len(df_filtered)
    for i in range(0, total_rows, chunk_size):
        chunk = df_filtered.iloc[i:i + chunk_size]
        chunk.to_sql(
            "btc_data",
            engine,
            if_exists=if_exists,
            index=False,
            method=None  # Use default method instead of multi
        )
        if_exists = "append"  # After first chunk, always append


def create_table_dynamic(df: pd.DataFrame, conn) -> None:
    """Create table with columns matching DataFrame."""
    columns_sql = []
    
    # Map pandas dtypes to SQLite types
    type_map = {
        "int64": "INTEGER",
        "int32": "INTEGER",
        "float64": "REAL",
        "float32": "REAL",
        "object": "TEXT",
        "bool": "INTEGER"
    }
    
    for col in df.columns:
        dtype = str(df[col].dtype)
        sql_type = type_map.get(dtype, "TEXT")
        
        if col == "time":
            columns_sql.append(f"{col} INTEGER NOT NULL UNIQUE")
        elif col == "close":
            columns_sql.append(f"{col} REAL NOT NULL")
        else:
            columns_sql.append(f"{col} {sql_type}")
    
    create_sql = f"""
        CREATE TABLE btc_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            {', '.join(columns_sql)},
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """
    
    conn.execute(text(create_sql))
    conn.execute(text("CREATE INDEX IF NOT EXISTS idx_time ON btc_data(time)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS idx_close ON btc_data(close)"))
    conn.commit()


def get_data_count() -> int:
    """Get total number of records in database."""
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) FROM btc_data"))
        return result.scalar() or 0
