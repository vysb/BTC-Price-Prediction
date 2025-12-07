"""Utility functions for date parsing and conversion."""

from datetime import datetime
from typing import Union
import pandas as pd


def parse_date_to_timestamp(date_str: str) -> int:
    """Parse date string to Unix timestamp.
    
    Supports multiple formats:
    - ISO format: '2021-01-01' or '2021-01-01T12:00:00'
    - Timestamp: '1612027363' (as string)
    - Various date formats
    
    Args:
        date_str: Date string in various formats
        
    Returns:
        Unix timestamp (integer)
    """
    # Try to parse as timestamp first
    try:
        timestamp = int(date_str)
        # Validate it's a reasonable timestamp (between 2000 and 2100)
        if 946684800 <= timestamp <= 4102444800:
            return timestamp
    except ValueError:
        pass
    
    # Try various date formats
    date_formats = [
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%d.%m.%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%Y/%m/%d",
    ]
    
    for fmt in date_formats:
        try:
            dt = datetime.strptime(date_str, fmt)
            return int(dt.timestamp())
        except ValueError:
            continue
    
    # Try pandas parsing as last resort
    try:
        dt = pd.to_datetime(date_str, utc=True)
        return int(dt.timestamp())
    except Exception:
        pass
    
    raise ValueError(f"Could not parse date: {date_str}. Supported formats: YYYY-MM-DD, timestamp, or various date formats")


def timestamp_to_datetime(timestamp: Union[int, float]) -> datetime:
    """Convert Unix timestamp to datetime object."""
    return datetime.fromtimestamp(timestamp)


def format_timestamp(timestamp: Union[int, float], format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Format timestamp to readable string."""
    dt = timestamp_to_datetime(timestamp)
    return dt.strftime(format_str)
