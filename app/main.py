import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router as rag_pipeline_router
from app.middleware.logging_middleware import LoggingMiddleware
from app.utils.logger import get_logger

app = FastAPI(
    title="Docsum RAG Pipeline API",
    description="API for the RAG Pipeline technical challenge",
    version="0.1.0",
)

# Add logging middleware first
app.add_middleware(LoggingMiddleware)

# TODO: Add origins for production use
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(rag_pipeline_router)

# Initialize logger for the main app
logger = get_logger(__name__)


@app.get("/health")
async def health_check():
    """Health check endpoint to verify the API is running."""
    logger.info("Health check requested")
    return {"status": "ok", "version": app.version}


@app.get("/")
async def root():
    """Redirect to the API documentation."""
    logger.info("Root endpoint accessed")
    return {"message": "Welcome to the RAG Pipeline API", "docs_url": "/docs"}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
