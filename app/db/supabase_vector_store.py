# app/db/supabase_vector_store.py
import numpy as np
from typing import List, Tuple, Optional
from sqlalchemy.orm import Session
from sqlalchemy import text
from app.db.models import Chunk
from app.services.embedding_service import EmbeddingService
from app.utils.logger import get_logger, log_function_call, log_function_result, log_error

class VectorStore:
    """Vector store implementation using Supabase with pgvector extension"""
    
    def __init__(self, db_session: Session, emb_service: EmbeddingService):
        self.logger = get_logger(__name__)
        self.db = db_session
        self.emb = emb_service
        self.logger.info("SupabaseVectorStore initialized")

    def upsert(self, chunk_id: str, vector: np.ndarray):
        """Upsert a vector for a chunk"""
        log_function_call(self.logger, "upsert", chunk_id=chunk_id, vector_dim=len(vector))
        
        try:
            # Convert numpy array to list for storage
            vector_list = vector.tolist()
            
            # Update the chunk with the vector using explicit type casting
            self.db.execute(text("""
                UPDATE chunks 
                SET vector = CAST(:vector AS vector)
                WHERE id = :chunk_id
            """), {
                'vector': vector_list,
                'chunk_id': chunk_id
            })
            
            self.db.commit()
            
            log_function_result(self.logger, "upsert", result=None, chunk_id=chunk_id)
            
        except Exception as e:
            self.db.rollback()
            log_error(self.logger, e, {"chunk_id": chunk_id})
            raise

    def similarity_search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """Perform similarity search using pgvector"""
        log_function_call(self.logger, "similarity_search", 
                         query_vector_dim=len(query_vector), top_k=top_k)
        
        try:
            query_vector_list = query_vector.tolist()
            
            # Use pgvector's cosine similarity operator with explicit type casting
            # We need to cast the parameter to vector type in the SQL
            result = self.db.execute(text("""
                SELECT id, 1 - (vector <=> CAST(:query_vector AS vector)) as similarity
                FROM chunks 
                WHERE vector IS NOT NULL
                ORDER BY vector <=> CAST(:query_vector AS vector)
                LIMIT :top_k
            """), {
                'query_vector': query_vector_list,
                'top_k': top_k
            })
            
            results = [(str(row[0]), float(row[1])) for row in result.fetchall()]
            
            self.logger.debug("Similarity search completed", extra={
                "results_count": len(results),
                "top_similarity": results[0][1] if results else 0.0
            })
            
            log_function_result(self.logger, "similarity_search", result=results, 
                              results_count=len(results), 
                              top_similarity=results[0][1] if results else 0.0)
            return results
            
        except Exception as e:
            log_error(self.logger, e, {"top_k": top_k})
            raise

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """Get a chunk by its ID"""
        try:
            return self.db.query(Chunk).filter(Chunk.id == chunk_id).first()
        except Exception as e:
            log_error(self.logger, e, {"chunk_id": chunk_id})
            return None

    def delete_vector(self, chunk_id: str):
        """Delete a vector for a chunk"""
        log_function_call(self.logger, "delete_vector", chunk_id=chunk_id)
        
        try:
            self.db.execute(text("""
                UPDATE chunks 
                SET vector = NULL, embedding = NULL
                WHERE id = :chunk_id
            """), {'chunk_id': chunk_id})
            
            self.db.commit()
            
            log_function_result(self.logger, "delete_vector", result=None, chunk_id=chunk_id)
            
        except Exception as e:
            self.db.rollback()
            log_error(self.logger, e, {"chunk_id": chunk_id})
            raise

    def get_vector_count(self) -> int:
        """Get the total number of vectors in the store"""
        try:
            result = self.db.execute(text("""
                SELECT COUNT(*) 
                FROM chunks 
                WHERE vector IS NOT NULL
            """)).fetchone()
            
            return result[0] if result else 0
        except Exception as e:
            log_error(self.logger, e)
            return 0
