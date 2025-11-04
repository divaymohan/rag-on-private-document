# /app/services/ingestion_service.py
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import StorageService
from app.db.models import Document, Chunk
from app.db.supabase_vector_store import VectorStore
import numpy as np
import PyPDF2
import io
from fastapi import UploadFile
from app.utils.logger import get_logger, log_function_call, log_function_result, log_error

class IngestionService:
    def __init__(self, db_session, storage_service: StorageService):
        self.logger = get_logger(__name__)
        self.db = db_session
        self.chunker = ChunkingService()
        self.embedder = EmbeddingService()
        self.storage = storage_service
        self.vector_store = VectorStore(db_session, self.embedder)
        self.logger.info("IngestionService initialized")

    def ingest_file(self, file: UploadFile):
        """Ingest a PDF file and create document with chunks."""
        log_function_call(self.logger, "ingest_file", 
                         filename=file.filename, content_type=file.content_type)
        
        try:
            # Read PDF content
            content = file.file.read()
            file.file.seek(0)  # Reset file pointer
            
            self.logger.debug("Read file content", extra={
                "file_size": len(content),
                "document_name": file.filename
            })
            
            # Extract text from PDF
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            
            self.logger.debug("Extracted text from PDF", extra={
                "pages": len(pdf_reader.pages),
                "text_length": len(text)
            })
            
            # Create document
            doc = self.storage.create_document(
                title=file.filename,
                filename=file.filename,
                source_url=None,
                metadata={"file_type": "pdf", "pages": len(pdf_reader.pages)},
                doc_type="pdf"
            )
            
            # Chunk the text
            chunks = self.chunker.chunk_text(text)
            self.logger.debug("Chunked text", extra={"chunks_count": len(chunks)})
            
            # Generate embeddings
            embeddings = self.embedder.embed_batch(chunks)
            self.logger.debug("Generated embeddings", extra={"embeddings_count": len(embeddings)})
            
            # Store chunks with embeddings
            for i, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
                chunk = self.storage.create_chunk(
                    document_id=doc.id,
                    text=chunk_text,
                    start_pos=i * 500,  # Approximate position
                    end_pos=(i + 1) * 500,
                    token_count=len(chunk_text.split())
                )
                # Store embedding in vector column using VectorStore
                self.vector_store.upsert(str(chunk.id), np.array(embedding, dtype=np.float32))
            
            self.logger.info("Successfully ingested file", extra={
                "document_id": doc.id,
                "document_name": file.filename,
                "chunks_created": len(chunks),
                "pages": len(pdf_reader.pages)
            })
            
            log_function_result(self.logger, "ingest_file", result=doc, 
                              document_id=doc.id, chunks_created=len(chunks))
            return doc
            
        except Exception as e:
            log_error(self.logger, e, {"document_name": file.filename})
            raise

    def ingest_document(self, file_path: str):
        # Save document metadata
        doc = Document(title=file_path.split("/")[-1], filename=file_path)
        self.db.add(doc)
        self.db.commit()
        self.db.refresh(doc)

        # Read and chunk the text
        text = open(file_path, "r", encoding="utf-8").read()
        chunks = self.chunker.chunk_text(text)

        # Generate embeddings
        embeddings = self.embedder.embed_batch(chunks)

        # Store chunks + embeddings
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            chunk_obj = Chunk(
                document_id=doc.id,
                index=i,
                text=chunk,
                start_pos=i * 500,
                end_pos=(i + 1) * 500
            )
            self.db.add(chunk_obj)
            self.db.commit()
            self.db.refresh(chunk_obj)
            
            # Store embedding in vector column using VectorStore
            self.vector_store.upsert(str(chunk_obj.id), np.array(emb, dtype=np.float32))
        
        return {"document_id": doc.id, "chunks_stored": len(chunks)}
