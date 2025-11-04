#!/bin/bash

echo "Starting RAG Pipeline Application..."

# Check if using Supabase
if [[ "$DATABASE_URL" == postgresql* ]]; then
    echo "Detected Supabase/PostgreSQL database"
#    echo "Database URL: ${DATABASE_URL:0:50}..."

    
    if [ $? -ne 0 ]; then
        echo "❌ Supabase connection test failed"
        echo "Please check your DATABASE_URL and network connectivity"
        exit 1
    fi
    
    # Initialize Supabase database
    echo "Initializing Supabase database..."
    python /app/docker/init_supabase.py
    
    if [ $? -ne 0 ]; then
        echo "❌ Failed to initialize Supabase database"
        exit 1
    fi
else
    echo "Using SQLite database"
    
    # Initialize SQLite database
    echo "Initializing SQLite database..."
    python -c "from app.db.database import init_db; init_db(); print('Database initialized successfully')"
fi

# Start the FastAPI application in background
echo "Starting FastAPI server..."
python -m app.main &

# Wait a moment for the server to start
sleep 5

# Upload sample data
echo "Uploading sample data..."
python /app/docker/upload_sample_data.py

# Keep container alive (attach to FastAPI logs)
wait
