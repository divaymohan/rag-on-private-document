#!/usr/bin/env python3
"""
Script to initialize Supabase database with required extensions and tables.
This script runs during Docker container initialization when using Supabase.
"""

import os
import sys
import time
from sqlalchemy import create_engine, text

# Add the app directory to Python path
sys.path.insert(0, '/app')

# Import logging utilities
from app.utils.logger import get_logger, setup_logging

# Setup logging
setup_logging(log_level="INFO", log_format="text")
logger = get_logger(__name__)

def wait_for_database(database_url, max_attempts=60, delay=5):
    """Wait for the database to be ready."""
    logger.info("Waiting for database connection...")
    logger.info(f"Database URL: {database_url}")
    
    # First, test basic network connectivity
    logger.info("Testing network connectivity...")
    try:
        import socket
        from urllib.parse import urlparse
        
        parsed = urlparse(database_url)
        hostname = parsed.hostname
        port = parsed.port or 5432
        
        logger.info(f"Testing connection to {hostname}:{port}")
        
        # Test DNS resolution
        try:
            ip = socket.gethostbyname(hostname)
            logger.info(f"DNS resolution successful: {hostname} -> {ip}")
        except socket.gaierror as e:
            logger.warning(f"DNS resolution failed: {e}")
            logger.warning("This might be a network connectivity issue.")
        
        # Test TCP connection
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(10)
            result = sock.connect_ex((hostname, port))
            sock.close()
            
            if result == 0:
                logger.info("TCP connection test successful")
            else:
                logger.warning(f"TCP connection test failed (error code: {result})")
        except Exception as e:
            logger.error(f"TCP connection test error: {e}")
            
    except Exception as e:
        logger.error(f"Network test error: {e}")
    
    # Now try database connection
    logger.info("Attempting database connection...")
    for attempt in range(max_attempts):
        try:
            # Create engine with connection pooling and timeout settings
            engine = create_engine(
                database_url,
                pool_pre_ping=True,
                pool_recycle=300,
                connect_args={
                    "connect_timeout": 10,
                    "application_name": "rag-pipeline"
                }
            )
            
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Database connection established!")
            return True
            
        except Exception as e:
            error_msg = str(e)
            logger.warning(f"Attempt {attempt + 1}/{max_attempts}: {error_msg}")
            
            # Provide specific troubleshooting hints
            if "Network is unreachable" in error_msg:
                logger.warning(" Network connectivity issue detected")
                logger.warning("  Check your internet connection and firewall settings")
            elif "connection refused" in error_msg.lower():
                logger.warning(" Connection refused - check if Supabase is active")
            elif "authentication failed" in error_msg.lower():
                logger.warning(" Authentication failed - check your database password")
            elif "timeout" in error_msg.lower():
                logger.warning(" Connection timeout - check network latency")
            
            time.sleep(delay)
    
    logger.error("Database failed to connect within the expected time")
    logger.error("Troubleshooting suggestions:")
    logger.error("1. Verify your Supabase project is active")
    logger.error("2. Check your DATABASE_URL is correct")
    logger.error("3. Ensure your IP is whitelisted in Supabase")
    logger.error("4. Try running the network test: python docker/network_test.py")
    logger.error("5. Check Docker network configuration")
    return False

def initialize_supabase():
    """Initialize Supabase database with required extensions and tables."""
    database_url = os.getenv('DATABASE_URL')
    
    if not database_url or not database_url.startswith("postgresql"):
        logger.info("Not using Supabase/PostgreSQL, skipping Supabase initialization")
        return True
    
    logger.info("Initializing Supabase database...")
    # logger.info(f"Database URL: {database_url[:50]}...")  # Show only first 50 chars for security
    
    try:
        # Wait for database to be ready
        if not wait_for_database(database_url):
            return False
        
        # Create engine
        engine = create_engine(database_url, pool_pre_ping=True, pool_recycle=300)
        
        with engine.connect() as conn:
            # Enable pgvector extension
            logger.info("Enabling pgvector extension...")
            try:
                # Create the extension
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.commit()
                logger.info("pgvector extension created successfully")
                
                # Move extension to public schema if needed
                try:
                    conn.execute(text("ALTER EXTENSION vector SET SCHEMA public"))
                    conn.commit()
                    logger.info("pgvector extension moved to public schema")
                except Exception as e:
                    logger.info(f"pgvector extension already in public schema or move not needed: {e}")
                
                # Verify extension is working
                result = conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).fetchone()
                if result:
                    logger.info("pgvector extension verified and working")
                else:
                    logger.warning("pgvector extension not found after creation")
                    
            except Exception as e:
                logger.warning(f"Warning: Could not enable pgvector extension: {e}")
                logger.warning("This might be normal if the extension already exists")
                # Continue anyway, the extension might already exist
            
            # Create tables
            logger.info("Creating database tables...")
            try:
                from app.db.models import Base
                Base.metadata.create_all(bind=engine)
                logger.info("Database tables created successfully")
            except Exception as e:
                logger.error(f"Error creating tables: {e}")
                raise
            
            # Add vector column to chunks table if it doesn't exist
            logger.info("Ensuring vector column exists...")
            try:
                # Check if vector column exists
                result = conn.execute(text("""
                    SELECT column_name, data_type, udt_name
                    FROM information_schema.columns 
                    WHERE table_name = 'chunks' AND column_name = 'vector'
                """)).fetchone()
                
                if not result:
                    # Add vector column with 1536 dimensions (OpenAI embedding size)
                    logger.info("Adding vector column with 1536 dimensions...")
                    conn.execute(text("""
                        ALTER TABLE chunks 
                        ADD COLUMN vector vector(1536)
                    """))
                    conn.commit()
                    logger.info("Added vector column to chunks table")
                else:
                    logger.info(f"Vector column already exists (type: {result[2]})")
                    
                # Verify the vector column type
                verify_result = conn.execute(text("""
                    SELECT column_name, data_type, udt_name
                    FROM information_schema.columns 
                    WHERE table_name = 'chunks' AND column_name = 'vector'
                """)).fetchone()
                
                if verify_result:
                    logger.info(f"Vector column verified: {verify_result[0]} ({verify_result[2]})")
                    
                    # Test if vector operators are available
                    try:
                        test_result = conn.execute(text("""
                            SELECT vector_dims(vector) as dims
                            FROM chunks 
                            WHERE vector IS NOT NULL 
                            LIMIT 1
                        """)).fetchone()
                        if test_result:
                            logger.info(f"Vector operators working, sample vector has {test_result[0]} dimensions")
                        else:
                            logger.info("Vector operators working (no vectors in table yet)")
                    except Exception as e:
                        logger.warning(f"Vector operators test failed: {e}")
                        
            except Exception as e:
                logger.warning(f"Warning: Could not ensure vector column: {e}")
                logger.warning("This might be normal if the column already exists")
                # Continue anyway, the column might already exist
        
        logger.info("Supabase initialization completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Error during Supabase initialization: {e}")
        return False

def main():
    """Main function to initialize Supabase."""
    logger.info("Supabase Database Initializer")
    logger.info("=" * 50)
    
    success = initialize_supabase()
    
    if success:
        logger.info("Supabase initialization completed successfully!")
    else:
        logger.error("Supabase initialization failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
