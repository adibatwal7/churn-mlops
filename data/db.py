"""
db.py · Shared database connection helper.

Every script (simulate, features, train, serving) imports get_engine()
from here so the connection logic lives in exactly one place.
"""
import os
from sqlalchemy import create_engine, Engine
from dotenv import load_dotenv
from loguru import logger

load_dotenv()  # reads .env from project root


def get_engine() -> Engine:
    """Return a SQLAlchemy engine built from DATABASE_URL in .env."""
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL not set. Copy .env.example to .env and fill it in."
        )
    # pool_pre_ping avoids stale-connection errors after the DB restarts
    engine = create_engine(url, pool_pre_ping=True)
    return engine


def test_connection() -> bool:
    """Quick connectivity check. Returns True if the DB answers."""
    from sqlalchemy import text
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.success("Database connection OK")
        return True
    except Exception as e:
        logger.error(f"Database connection FAILED: {e}")
        return False


if __name__ == "__main__":
    # Running `python data/db.py` directly tests the connection
    test_connection()
