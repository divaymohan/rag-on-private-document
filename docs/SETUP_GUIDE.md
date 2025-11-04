# RAG Pipeline - Docker Setup

This document explains how to run the RAG Pipeline application using Docker and Docker Compose.

## Prerequisites

- Docker
- Docker Compose

## Quick Start

1. **Clone and navigate to the project directory:**
   ```bash
   cd rag-pipeline-challenge-main
   ```
2. **Copy .env.example to .env file and change openai key and database url with the specifications given below in this document**
3. **Build and start the application:**
   ```bash
   docker-compose up --build
   ```

3. **Access the application:**
   - API: http://localhost:8000
   - API Documentation: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health

## What Happens on Startup

The Docker container automatically:

1. **Initializes the database** with all required tables
2. **Uploads all sample data** from the `sample_data/` directory
3. **Starts the FastAPI server** on port 8000

## Sample Data

The following PDF files are automatically uploaded during startup:

- `Amendment_to_MSA_1.pdf`
- `Amendment_to_MSA_2.pdf` 
- `Amendment_to_MSA_3.pdf`
- `MSA_Docsum_Google.pdf`
- `MutualNDA_Docsum_Google.pdf`
- `ORDER_FORM.pdf`

## Environment Variables

You can set the following environment variables:

- `OPENAI_API_KEY`: Your OpenAI API key for AI-generated responses (optional)
- `DATABASE_URL`: Database connection string (defaults to SQLite)

Example with OpenAI API key:
```bash
OPENAI_API_KEY=your-key-here 
```

Example with Supabase:
```bash
DATABASE_URL=postgresql+psycopg2://user:password@host:port/database_name?sslmode=require
```

## API Endpoints

Once running, you can use these endpoints:

- `GET /health` - Health check
- `GET /documents` - List uploaded documents
- `POST /documents/upload` - Upload new documents
- `POST /search` - Search documents
- `POST /chat` - Chat with the RAG system
- `POST /conversations` - Create new conversation
- `GET /conversations/{id}/messages` - Get conversation messages

## Development

To rebuild after code changes:
```bash
docker-compose up --build
```

To view logs:
```bash
docker-compose logs -f rag-app
```

To stop the application:
```bash
docker-compose down
```

## Supabase Integration

This RAG pipeline now supports Supabase as a backend database with vector similarity search using pgvector.

### Setting up Supabase

1. **Create a Supabase project:**
   - Go to [supabase.com](https://supabase.com)
   - Create a new project
   - Note down your project URL and API keys

2. **Enable pgvector extension:**
   - In your Supabase dashboard, go to SQL Editor
   - Run: `CREATE EXTENSION IF NOT EXISTS vector;`

3. **Configure environment variables:**
   ```bash
   # Edit env with your Supabase credentials
   DATABASE_URL=postgresql+psycopg2://user:password@host:port/database_name?sslmode=require
   ```

4. **Run with Docker:**
   ```bash
   # Using Supabase-specific compose file
   docker-compose -f docker-compose.supabase.yml up --build
   
   # Or using main compose file with environment variables
   docker-compose up --build
   ```



## Production Considerations

For production deployment, consider:

1. Using Supabase or a proper database (PostgreSQL/MySQL)
2. Setting up proper environment variable management
3. Adding health checks and monitoring
4. Using a reverse proxy (nginx) for production
5. Enabling Supabase Row Level Security (RLS) for data protection
