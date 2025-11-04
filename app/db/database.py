# app/db/database.py
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Base
from app.utils.logger import get_logger

from dotenv import load_dotenv

load_dotenv()

# Get database URL from environment, default to SQLite for local development
DATABASE_URL = os.getenv("DATABASE_URL", None)
logger = get_logger(__name__)

if DATABASE_URL is None:
    raise Exception("DATABASE_URL is not set")

if DATABASE_URL.startswith("postgresql"):
    # PostgreSQL/Supabase configuration
    engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_recycle=300)
else:
    # Default configuration for other databases
    engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    logger.info("Initializing database", extra={"database_url": "***"})
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialization completed")

def get_db():
    db = SessionLocal()
    try:
        logger.debug("Database session created")
        yield db
    finally:
        logger.debug("Database session closed")
        db.close()