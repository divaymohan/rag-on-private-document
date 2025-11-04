import os

import numpy as np
import openai
from typing import List, Dict, Any
from app.utils.logger import get_logger, log_function_call, log_function_result, log_error

class EmbeddingService:
    """
    Service for generating embeddings using OpenAI, tailored for contract-chunks.
    """

    def __init__(self, api_key: str = None, model: str = "text-embedding-3-small"):
        """
        Initialize the embedding service.
        :param api_key: Your OpenAI API key (or rely on env var OPENAI_API_KEY)
        :param model: Embedding model to use
        """
        self.logger = get_logger(__name__)
        if api_key:
            openai.api_key = api_key
        else:
            # assumes environment variable OPENAI_API_KEY is set
            openai.api_key = os.getenv("OPENAI_API_KEY")
        self.model = model
        
        self.logger.info("EmbeddingService initialized", extra={
            "model": self.model,
            "has_api_key": bool(api_key or os.getenv("OPENAI_API_KEY"))
        })

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a batch of texts.
        :param texts: List of strings, each is a chunk of a contract (or other doc)
        :return: List of embedding vectors (list of floats)
        """
        log_function_call(self.logger, "embed_batch", texts_count=len(texts))
        
        try:
            if not texts:
                log_function_result(self.logger, "embed_batch", result=[], empty_input=True)
                return []

            # Check if API key is available
            if not openai.api_key and not os.getenv("OPENAI_API_KEY"):
                self.logger.warning("No OpenAI API key available, returning dummy embeddings")
                dummy_embeddings = [[0.1] * 1536 for _ in texts]
                log_function_result(self.logger, "embed_batch", result=dummy_embeddings, dummy_embeddings=True)
                return dummy_embeddings

            # Call OpenAI embeddings API
            self.logger.debug("Calling OpenAI embeddings API", extra={
                "model": self.model,
                "texts_count": len(texts),
                "total_chars": sum(len(text) for text in texts)
            })
            
            resp = openai.embeddings.create(
                model=self.model,
                input=texts
            )
            # Extract embeddings
            embeddings = [d.embedding for d in resp.data]
            
            log_function_result(self.logger, "embed_batch", result=embeddings, 
                              embeddings_count=len(embeddings), embedding_dim=len(embeddings[0]) if embeddings else 0)
            return embeddings
            
        except Exception as e:
            log_error(self.logger, e, {"texts_count": len(texts)})
            raise

    def embed_with_metadata(self,
                            chunks: List[Dict[str, Any]]
                            ) -> List[Dict[str, Any]]:
        """
        Embed chunks that include metadata, return a list of dicts enriched with embedding.
        :param chunks: List of dicts, each dict must include keys like:
                       - "id": unique id for chunk
                       - "text": the chunk text
                       - optionally other metadata (contract_id, page, heading etc.)
        :return: List of dicts, each dict has original metadata + "embedding"
        """
        log_function_call(self.logger, "embed_with_metadata", chunks_count=len(chunks))
        
        try:
            texts = [c["text"] for c in chunks]
            embeddings = self.embed_batch(texts)
            results = []
            for c, emb in zip(chunks, embeddings):
                new_obj = dict(c)  # copy metadata
                new_obj["embedding"] = emb
                results.append(new_obj)
            
            log_function_result(self.logger, "embed_with_metadata", result=results, 
                              results_count=len(results))
            return results
            
        except Exception as e:
            log_error(self.logger, e, {"chunks_count": len(chunks)})
            raise

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query (e.g., user's question) for retrieval.
        :param query: String question or search text
        :return: Embedding vector
        """
        log_function_call(self.logger, "embed_query", query=query, query_length=len(query))
        
        try:
            # Check if API key is available
            if not openai.api_key and not os.getenv("OPENAI_API_KEY"):
                self.logger.warning("No OpenAI API key available, returning dummy embedding")
                dummy_embedding = [0.1] * 1536
                log_function_result(self.logger, "embed_query", result=dummy_embedding, dummy_embedding=True)
                return dummy_embedding
                
            resp = openai.embeddings.create(
                model=self.model,
                input=[query]
            )
            embedding = resp.data[0].embedding
            
            log_function_result(self.logger, "embed_query", result=embedding, 
                              embedding_dim=len(embedding))
            return embedding
            
        except Exception as e:
            log_error(self.logger, e, {"query": query})
            raise

    @staticmethod
    def vector_to_blob(vec: List[float]) -> bytes:
        return np.asarray(vec, dtype=np.float32).tobytes()

    @staticmethod
    def blob_to_vector(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Alias for embed_batch for compatibility."""
        return self.embed_batch(texts)

