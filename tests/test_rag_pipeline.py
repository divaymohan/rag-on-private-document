"""
Comprehensive test suite for RAG pipeline
"""
from unittest.mock import Mock, patch, AsyncMock

import numpy as np
import pytest

from app.db.supabase_vector_store import VectorStore
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import IngestionService
from app.services.rag_service import RAGService
from app.services.storage_service import StorageService


class TestRAGPipelineIntegration:
    """Integration tests for the complete RAG pipeline"""
    
    def test_embedding_service_initialization(self):
        """Test that the embedding service can be instantiated."""
        with patch('app.services.embedding_service.openai'):
            service = EmbeddingService()
            assert service is not None
            assert service.model == "text-embedding-3-small"
    
    def test_chunking_service_initialization(self):
        """Test that the chunking service can be instantiated."""
        service = ChunkingService()
        assert service is not None
        assert service.chunk_size == 500
        assert service.overlap == 50
    
    def test_storage_service_initialization(self, mock_db_session):
        """Test that the storage service can be instantiated."""
        service = StorageService(mock_db_session)
        assert service is not None
        assert service.db == mock_db_session
    
    def test_rag_service_initialization(self, mock_db_session, mock_embedding_service):
        """Test that the RAG service can be instantiated."""
        with patch('app.services.rag_service.VectorStore'), \
             patch('app.services.rag_service.StorageService'), \
             patch('app.services.rag_service.AsyncOpenAI'):
            service = RAGService(mock_db_session, mock_embedding_service)
            assert service is not None
            assert service.db == mock_db_session
            assert service.emb == mock_embedding_service
    
    def test_ingestion_service_initialization(self, mock_db_session, mock_storage_service):
        """Test that the ingestion service can be instantiated."""
        with patch('app.services.ingestion_service.ChunkingService'), \
             patch('app.services.ingestion_service.EmbeddingService'), \
             patch('app.services.ingestion_service.VectorStore'):
            service = IngestionService(mock_db_session, mock_storage_service)
            assert service is not None
            assert service.db == mock_db_session
            assert service.storage == mock_storage_service
    
    def test_vector_store_initialization(self, mock_db_session, mock_embedding_service):
        """Test that the vector store can be instantiated."""
        store = VectorStore(mock_db_session, mock_embedding_service)
        assert store is not None
        assert store.db == mock_db_session
        assert store.emb == mock_embedding_service


class TestServiceIntegration:
    """Test integration between different services"""
    
    @pytest.mark.asyncio
    async def test_rag_service_with_storage_service(self, mock_db_session, mock_embedding_service, mock_storage_service):
        """Test RAG service integration with storage service"""
        with patch('app.services.rag_service.VectorStore'), \
             patch('app.services.rag_service.StorageService', return_value=mock_storage_service), \
             patch('app.services.rag_service.AsyncOpenAI'):
            
            rag_service = RAGService(mock_db_session, mock_embedding_service)
            
            # Mock storage service methods
            mock_storage_service.get_conversation_messages.return_value = []
            mock_storage_service.create_message = AsyncMock()
            
            # Mock vector store
            mock_vector_store = Mock()
            mock_vector_store.similarity_search.return_value = [("chunk1", 0.9)]
            rag_service.vs = mock_vector_store
            
            # Mock chunks
            mock_chunk = Mock()
            mock_chunk.id = "chunk1"
            mock_chunk.text = "Test chunk"
            mock_chunk.document_id = "doc1"
            mock_storage_service.get_chunks_by_ids.return_value = [mock_chunk]
            
            # Mock OpenAI response
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "Test answer"
            mock_response.usage = Mock()
            mock_response.usage.prompt_tokens = 100
            mock_response.usage.completion_tokens = 50
            mock_response.usage.total_tokens = 150
            rag_service.openai_client.chat.completions.create = AsyncMock(return_value=mock_response)
            
            # Test ask method
            result = await rag_service.ask("conv1", "What is machine learning?")
            
            assert result[0] == "Test answer"  # answer
            assert len(result[1]) == 1  # similarities
            assert result[1][0][0] == "chunk1"
            assert result[1][0][1] == 0.9
    
    def test_ingestion_service_with_chunking_and_embedding(self, mock_db_session, mock_storage_service, mock_chunking_service, mock_embedding_service, mock_vector_store):
        """Test ingestion service integration with chunking and embedding services"""
        with patch('app.services.ingestion_service.ChunkingService', return_value=mock_chunking_service), \
             patch('app.services.ingestion_service.EmbeddingService', return_value=mock_embedding_service), \
             patch('app.services.ingestion_service.VectorStore', return_value=mock_vector_store):
            
            ingestion_service = IngestionService(mock_db_session, mock_storage_service)
            
            # Mock document creation
            mock_document = Mock()
            mock_document.id = "doc1"
            mock_storage_service.create_document.return_value = mock_document
            
            # Mock chunk creation
            mock_chunk = Mock()
            mock_chunk.id = "chunk1"
            mock_storage_service.create_chunk.return_value = mock_chunk
            
            # Mock file
            mock_file = Mock()
            mock_file.filename = "test.pdf"
            mock_file.content_type = "application/pdf"
            mock_file.file = Mock()
            mock_file.file.read.return_value = b"fake pdf content"
            mock_file.file.seek = Mock()
            
            # Mock PDF reader
            mock_pdf_reader = Mock()
            mock_page = Mock()
            mock_page.extract_text.return_value = "Test content"
            mock_pdf_reader.pages = [mock_page]
            
            with patch('PyPDF2.PdfReader', return_value=mock_pdf_reader):
                result = ingestion_service.ingest_file(mock_file)
            
            assert result == mock_document
            mock_storage_service.create_document.assert_called_once()
            mock_chunking_service.chunk_text.assert_called_once()
            mock_embedding_service.embed_batch.assert_called_once()
            mock_storage_service.create_chunk.assert_called_once()
            mock_vector_store.upsert.assert_called_once()


class TestEndToEndWorkflow:
    """Test complete end-to-end workflows"""
    
    @pytest.mark.asyncio
    async def test_document_ingestion_to_search_workflow(self, mock_db_session, mock_storage_service, mock_embedding_service, mock_vector_store):
        """Test complete workflow from document ingestion to search"""
        # Step 1: Document ingestion
        with patch('app.services.ingestion_service.ChunkingService'), \
             patch('app.services.ingestion_service.EmbeddingService', return_value=mock_embedding_service), \
             patch('app.services.ingestion_service.VectorStore', return_value=mock_vector_store):
            
            ingestion_service = IngestionService(mock_db_session, mock_storage_service)
            
            # Mock document and chunk creation
            mock_document = Mock()
            mock_document.id = "doc1"
            mock_storage_service.create_document.return_value = mock_document
            
            mock_chunk = Mock()
            mock_chunk.id = "chunk1"
            mock_storage_service.create_chunk.return_value = mock_chunk
            
            # Mock file
            mock_file = Mock()
            mock_file.filename = "test.pdf"
            mock_file.content_type = "application/pdf"
            mock_file.file = Mock()
            mock_file.file.read.return_value = b"fake pdf content"
            mock_file.file.seek = Mock()
            
            # Mock PDF reader
            mock_pdf_reader = Mock()
            mock_page = Mock()
            mock_page.extract_text.return_value = "Machine learning is a subset of AI"
            mock_pdf_reader.pages = [mock_page]
            
            with patch('PyPDF2.PdfReader', return_value=mock_pdf_reader):
                document = ingestion_service.ingest_file(mock_file)
            
            assert document == mock_document
        
        # Step 2: Search for similar content
        with patch('app.services.rag_service.VectorStore', return_value=mock_vector_store), \
             patch('app.services.rag_service.StorageService', return_value=mock_storage_service), \
             patch('app.services.rag_service.AsyncOpenAI'):
            
            rag_service = RAGService(mock_db_session, mock_embedding_service)
            
            # Mock similarity search
            mock_vector_store.similarity_search.return_value = [("chunk1", 0.95)]
            
            # Mock chunk retrieval
            mock_chunk = Mock()
            mock_chunk.id = "chunk1"
            mock_chunk.text = "Machine learning is a subset of AI"
            mock_chunk.document_id = "doc1"
            mock_storage_service.get_chunks_by_ids.return_value = [mock_chunk]
            
            # Test retrieval
            chunks, similarities = await rag_service.retrieve("What is machine learning?", top_k=5)
            
            assert len(chunks) == 1
            assert chunks[0].text == "Machine learning is a subset of AI"
            assert similarities[0][0] == "chunk1"
            assert similarities[0][1] == 0.95
    
    @pytest.mark.asyncio
    async def test_conversation_workflow(self, mock_db_session, mock_storage_service, mock_embedding_service, mock_vector_store):
        """Test complete conversation workflow"""
        with patch('app.services.rag_service.VectorStore', return_value=mock_vector_store), \
             patch('app.services.rag_service.StorageService', return_value=mock_storage_service), \
             patch('app.services.rag_service.AsyncOpenAI'):
            
            rag_service = RAGService(mock_db_session, mock_embedding_service)
            
            # Mock conversation creation
            mock_conversation = Mock()
            mock_conversation.id = "conv1"
            mock_storage_service.create_conversation.return_value = mock_conversation
            
            # Mock conversation messages
            mock_storage_service.get_conversation_messages.return_value = []
            mock_storage_service.create_message = AsyncMock()
            
            # Mock similarity search
            mock_vector_store.similarity_search.return_value = [("chunk1", 0.9)]
            
            # Mock chunk retrieval
            mock_chunk = Mock()
            mock_chunk.id = "chunk1"
            mock_chunk.text = "Machine learning is a subset of AI"
            mock_chunk.document_id = "doc1"
            mock_storage_service.get_chunks_by_ids.return_value = [mock_chunk]
            
            # Mock OpenAI response
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "Machine learning is a subset of artificial intelligence."
            mock_response.usage = Mock()
            mock_response.usage.prompt_tokens = 100
            mock_response.usage.completion_tokens = 50
            mock_response.usage.total_tokens = 150
            rag_service.openai_client.chat.completions.create = AsyncMock(return_value=mock_response)
            
            # Test complete ask workflow
            answer, similarities, response = await rag_service.ask("conv1", "What is machine learning?")
            
            assert "Machine learning" in answer
            assert len(similarities) == 1
            assert similarities[0][0] == "chunk1"
            assert similarities[0][1] == 0.9
            
            # Verify storage operations
            mock_storage_service.create_message.assert_any_call("conv1", "user", "What is machine learning?", [])
            mock_storage_service.create_message.assert_any_call("conv1", "assistant", answer, ["chunk1"])


class TestErrorHandling:
    """Test error handling across the pipeline"""
    
    def test_embedding_service_error_handling(self):
        """Test embedding service error handling"""
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.side_effect = Exception("API error")
            
            service = EmbeddingService(api_key="test-key")
            
            with pytest.raises(Exception, match="API error"):
                service.embed_batch(["test text"])
    
    def test_chunking_service_error_handling(self):
        """Test chunking service error handling"""
        service = ChunkingService()
        
        with pytest.raises(Exception):
            service.chunk_text(None)
    
    def test_storage_service_error_handling(self, mock_db_session):
        """Test storage service error handling"""
        service = StorageService(mock_db_session)
        
        # Mock database error
        mock_db_session.add.side_effect = Exception("Database error")
        
        with pytest.raises(Exception, match="Database error"):
            service.create_document("Test Document", doc_type="pdf")
    
    @pytest.mark.asyncio
    async def test_rag_service_error_handling(self, mock_db_session, mock_embedding_service):
        """Test RAG service error handling"""
        with patch('app.services.rag_service.VectorStore'), \
             patch('app.services.rag_service.StorageService'), \
             patch('app.services.rag_service.AsyncOpenAI'):
            
            rag_service = RAGService(mock_db_session, mock_embedding_service)
            
            # Mock embedding service error
            mock_embedding_service.embed.side_effect = Exception("Embedding error")
            
            with pytest.raises(Exception, match="Embedding error"):
                await rag_service.retrieve("test query")


class TestPerformanceAndScalability:
    """Test performance and scalability aspects"""
    
    def test_chunking_service_performance(self):
        """Test chunking service performance with large text"""
        service = ChunkingService(chunk_size=100, overlap=10)
        
        # Create large text
        large_text = "This is a test sentence. " * 1000  # ~25,000 characters
        
        # Should handle large text efficiently
        chunks = service.chunk_text(large_text)
        
        assert len(chunks) > 100  # Should create many chunks
        assert all(len(chunk) <= 100 for chunk in chunks)  # All chunks should respect size limit
    
    def test_embedding_service_batch_processing(self):
        """Test embedding service batch processing"""
        with patch('app.services.embedding_service.openai') as mock_openai:
            # Mock response for batch processing
            mock_response = Mock()
            mock_response.data = [Mock(embedding=[0.1] * 1536) for _ in range(100)]
            mock_openai.embeddings.create.return_value = mock_response
            
            service = EmbeddingService(api_key="test-key")
            
            # Test batch processing
            texts = [f"Document {i}" for i in range(100)]
            embeddings = service.embed_batch(texts)
            
            assert len(embeddings) == 100
            assert all(len(embedding) == 1536 for embedding in embeddings)
    
    def test_vector_store_performance(self, mock_db_session, mock_embedding_service):
        """Test vector store performance"""
        store = VectorStore(mock_db_session, mock_embedding_service)
        
        # Mock database operations
        mock_result = Mock()
        mock_result.fetchall.return_value = [(f"chunk{i}", 0.9) for i in range(1000)]
        mock_db_session.execute.return_value = mock_result
        
        # Test similarity search with large result set
        query_vector = np.array([0.1] * 1536)
        results = store.similarity_search(query_vector, top_k=1000)
        
        assert len(results) == 1000
        assert all(isinstance(result[0], str) for result in results)
        assert all(isinstance(result[1], float) for result in results)


# Legacy tests for backward compatibility
def test_embedding_service():
    """Test that the embedding service can be instantiated."""
    with patch('app.services.embedding_service.openai'):
        service = EmbeddingService()
        assert service is not None


def test_chunking_service():
    """Test that the chunking service can be instantiated."""
    service = ChunkingService()
    assert service is not None


def test_storage_service():
    """Test that the storage service can be instantiated."""
    mock_db_session = Mock()
    service = StorageService(mock_db_session)
    assert service is not None
