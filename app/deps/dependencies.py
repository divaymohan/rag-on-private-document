from fastapi import Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import IngestionService
from app.services.rag_service import RAGService
from app.services.storage_service import StorageService


def get_storage_service(db: Session = Depends(get_db)):
    return StorageService(db_session=db)

def get_embedding_service():
    return EmbeddingService()

def get_rag_service(db: Session = Depends(get_db), emb_service: EmbeddingService=Depends(get_embedding_service)):
    return RAGService(db_session=db, emb_service=emb_service)

def get_ingestion_service(db: Session = Depends(get_db), storage_service: StorageService = Depends(get_storage_service)):
    return IngestionService(db_session=db, storage_service=storage_service)
