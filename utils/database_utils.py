"""
Database utility functions
"""

from sqlalchemy import create_engine, text, inspect
from sqlalchemy.engine import Engine
from typing import Dict, List, Optional
import pandas as pd


def create_db_connection(database_url: str) -> Engine:
    """
    Create a database connection
    
    Args:
        database_url: Database connection URL
    
    Returns:
        SQLAlchemy engine
    """
    return create_engine(database_url, pool_pre_ping=True)


def get_schema_info(engine: Engine, database_name: Optional[str] = None) -> Dict[str, List[Dict]]:
    """
    Get schema information for all tables
    
    Args:
        engine: Database engine
        database_name: Optional database name
    
    Returns:
        Dictionary mapping table names to column information
    """
    inspector = inspect(engine)
    schema_info = {}
    
    for table_name in inspector.get_table_names(schema=database_name):
        columns = []
        for column in inspector.get_columns(table_name, schema=database_name):
            columns.append({
                "name": column["name"],
                "type": str(column["type"]),
                "nullable": column["nullable"],
                "default": column.get("default")
            })
        schema_info[table_name] = columns
    
    return schema_info


def format_schema_string(schema_info: Dict[str, List[Dict]]) -> str:
    """
    Format schema information as a string
    
    Args:
        schema_info: Schema information dictionary
    
    Returns:
        Formatted schema string
    """
    schema_str = ""
    for table_name, columns in schema_info.items():
        schema_str += f"Table: {table_name}\n"
        for col in columns:
            nullable = "NULL" if col["nullable"] else "NOT NULL"
            schema_str += f"  - {col['name']} ({col['type']}) {nullable}\n"
        schema_str += "\n"
    return schema_str


def execute_query(engine: Engine, query: str) -> pd.DataFrame:
    """
    Execute a SQL query and return results as DataFrame
    
    Args:
        engine: Database engine
        query: SQL query to execute
    
    Returns:
        Query results as DataFrame
    """
    with engine.connect() as conn:
        result = conn.execute(text(query))
        return pd.DataFrame(result.fetchall(), columns=result.keys())


def test_connection(database_url: str) -> bool:
    """
    Test database connection
    
    Args:
        database_url: Database connection URL
    
    Returns:
        True if connection successful, False otherwise
    """
    try:
        engine = create_db_connection(database_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        print(f"Connection failed: {e}")
        return False

