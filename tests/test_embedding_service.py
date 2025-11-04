"""
Unit tests for EmbeddingService
"""
import pytest
from unittest.mock import Mock, patch
import numpy as np
import os

from app.services.embedding_service import EmbeddingService


class TestEmbeddingService:
    """Test EmbeddingService functionality"""
    
    def test_embedding_service_initialization_with_api_key(self):
        """Test EmbeddingService initialization with API key"""
        api_key = "test-api-key"
        model = "text-embedding-3-small"
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            service = EmbeddingService(api_key=api_key, model=model)
            
            assert service.model == model
            mock_openai.api_key = api_key
    
    def test_embedding_service_initialization_without_api_key(self):
        """Test EmbeddingService initialization without API key (uses env var)"""
        model = "text-embedding-3-small"
        
        with patch('app.services.embedding_service.openai') as mock_openai, \
             patch.dict(os.environ, {'OPENAI_API_KEY': 'env-api-key'}):
            service = EmbeddingService(model=model)
            
            assert service.model == model
            # Should use environment variable
            assert mock_openai.api_key == 'env-api-key'
    
    def test_embedding_service_initialization_default_model(self):
        """Test EmbeddingService initialization with default model"""
        with patch('app.services.embedding_service.openai'):
            service = EmbeddingService()
            
            assert service.model == "text-embedding-3-small"
    
    def test_embed_batch_empty_list(self):
        """Test embedding batch with empty list"""
        with patch('app.services.embedding_service.openai'):
            service = EmbeddingService()
            
            result = service.embed_batch([])
            
            assert result == []
    
    def test_embed_batch_success(self):
        """Test successful batch embedding"""
        texts = [
            "This is a test document about machine learning.",
            "Another document about artificial intelligence.",
            "A third document about natural language processing."
        ]
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.data = [
            Mock(embedding=[0.1] * 1536),
            Mock(embedding=[0.2] * 1536),
            Mock(embedding=[0.3] * 1536)
        ]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed_batch(texts)
            
            assert len(result) == 3
            assert len(result[0]) == 1536
            assert len(result[1]) == 1536
            assert len(result[2]) == 1536
            assert result[0][0] == 0.1
            assert result[1][0] == 0.2
            assert result[2][0] == 0.3
            
            # Verify OpenAI API call
            mock_openai.embeddings.create.assert_called_once_with(
                model="text-embedding-3-small",
                input=texts
            )
    
    def test_embed_batch_without_api_key(self):
        """Test batch embedding without API key (returns dummy embeddings)"""
        texts = [
            "This is a test document.",
            "Another test document."
        ]
        
        with patch('app.services.embedding_service.openai') as mock_openai, \
             patch.dict(os.environ, {}, clear=True):
            mock_openai.api_key = None
            service = EmbeddingService()
            
            result = service.embed_batch(texts)
            
            assert len(result) == 2
            assert len(result[0]) == 1536
            assert len(result[1]) == 1536
            assert result[0][0] == 0.1  # Dummy value
            assert result[1][0] == 0.1  # Dummy value
            
            # Should not call OpenAI API
            mock_openai.embeddings.create.assert_not_called()
    
    def test_embed_batch_openai_error(self):
        """Test batch embedding with OpenAI API error"""
        texts = ["Test document"]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.side_effect = Exception("OpenAI API error")
            service = EmbeddingService(api_key="test-key")
            
            with pytest.raises(Exception, match="OpenAI API error"):
                service.embed_batch(texts)
    
    def test_embed_batch_single_text(self):
        """Test batch embedding with single text"""
        texts = ["Single test document"]
        
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.5] * 1536)]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed_batch(texts)
            
            assert len(result) == 1
            assert len(result[0]) == 1536
            assert result[0][0] == 0.5
    
    def test_embed_batch_large_batch(self):
        """Test batch embedding with large batch"""
        texts = [f"Document {i}" for i in range(100)]
        
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1] * 1536) for _ in range(100)]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed_batch(texts)
            
            assert len(result) == 100
            assert all(len(embedding) == 1536 for embedding in result)
    
    def test_embed_with_metadata_success(self):
        """Test embedding with metadata"""
        chunks = [
            {
                "id": "chunk1",
                "text": "First chunk about machine learning",
                "document_id": "doc1",
                "page": 1
            },
            {
                "id": "chunk2", 
                "text": "Second chunk about AI",
                "document_id": "doc1",
                "page": 2
            }
        ]
        
        mock_response = Mock()
        mock_response.data = [
            Mock(embedding=[0.1] * 1536),
            Mock(embedding=[0.2] * 1536)
        ]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed_with_metadata(chunks)
            
            assert len(result) == 2
            
            # Check first result
            assert result[0]["id"] == "chunk1"
            assert result[0]["text"] == "First chunk about machine learning"
            assert result[0]["document_id"] == "doc1"
            assert result[0]["page"] == 1
            assert len(result[0]["embedding"]) == 1536
            assert result[0]["embedding"][0] == 0.1
            
            # Check second result
            assert result[1]["id"] == "chunk2"
            assert result[1]["text"] == "Second chunk about AI"
            assert result[1]["document_id"] == "doc1"
            assert result[1]["page"] == 2
            assert len(result[1]["embedding"]) == 1536
            assert result[1]["embedding"][0] == 0.2
    
    def test_embed_with_metadata_empty_list(self):
        """Test embedding with metadata with empty list"""
        with patch('app.services.embedding_service.openai'):
            service = EmbeddingService()
            
            result = service.embed_with_metadata([])
            
            assert result == []
    
    def test_embed_with_metadata_without_api_key(self):
        """Test embedding with metadata without API key"""
        chunks = [
            {
                "id": "chunk1",
                "text": "Test chunk",
                "document_id": "doc1"
            }
        ]
        
        with patch('app.services.embedding_service.openai') as mock_openai, \
             patch.dict(os.environ, {}, clear=True):
            mock_openai.api_key = None
            service = EmbeddingService()
            
            result = service.embed_with_metadata(chunks)
            
            assert len(result) == 1
            assert result[0]["id"] == "chunk1"
            assert result[0]["text"] == "Test chunk"
            assert result[0]["document_id"] == "doc1"
            assert len(result[0]["embedding"]) == 1536
            assert result[0]["embedding"][0] == 0.1  # Dummy value
    
    def test_embed_with_metadata_error(self):
        """Test embedding with metadata with error"""
        chunks = [
            {
                "id": "chunk1",
                "text": "Test chunk"
            }
        ]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.side_effect = Exception("API error")
            service = EmbeddingService(api_key="test-key")
            
            with pytest.raises(Exception, match="API error"):
                service.embed_with_metadata(chunks)
    
    def test_embed_query_success(self):
        """Test successful query embedding"""
        query = "What is machine learning?"
        
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.7] * 1536)]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed_query(query)
            
            assert len(result) == 1536
            assert result[0] == 0.7
            
            # Verify OpenAI API call
            mock_openai.embeddings.create.assert_called_once_with(
                model="text-embedding-3-small",
                input=[query]
            )
    
    def test_embed_query_without_api_key(self):
        """Test query embedding without API key"""
        query = "What is machine learning?"
        
        with patch('app.services.embedding_service.openai') as mock_openai, \
             patch.dict(os.environ, {}, clear=True):
            mock_openai.api_key = None
            service = EmbeddingService()
            
            result = service.embed_query(query)
            
            assert len(result) == 1536
            assert result[0] == 0.1  # Dummy value
            
            # Should not call OpenAI API
            mock_openai.embeddings.create.assert_not_called()
    
    def test_embed_query_error(self):
        """Test query embedding with error"""
        query = "What is machine learning?"
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.side_effect = Exception("API error")
            service = EmbeddingService(api_key="test-key")
            
            with pytest.raises(Exception, match="API error"):
                service.embed_query(query)
    
    def test_embed_query_empty_string(self):
        """Test query embedding with empty string"""
        query = ""
        
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.0] * 1536)]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed_query(query)
            
            assert len(result) == 1536
            assert result[0] == 0.0
    
    def test_vector_to_blob(self):
        """Test vector to blob conversion"""
        vector = [0.1, 0.2, 0.3, 0.4]
        
        blob = EmbeddingService.vector_to_blob(vector)
        
        assert isinstance(blob, bytes)
        assert len(blob) == len(vector) * 4  # 4 bytes per float32
    
    def test_blob_to_vector(self):
        """Test blob to vector conversion"""
        vector = [0.1, 0.2, 0.3, 0.4]
        blob = EmbeddingService.vector_to_blob(vector)
        
        result = EmbeddingService.blob_to_vector(blob)
        
        assert isinstance(result, np.ndarray)
        assert len(result) == len(vector)
        assert np.allclose(result, vector, atol=1e-6)
    
    def test_vector_to_blob_roundtrip(self):
        """Test vector to blob and back conversion"""
        original_vector = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        blob = EmbeddingService.vector_to_blob(original_vector)
        result_vector = EmbeddingService.blob_to_vector(blob)
        
        assert np.allclose(result_vector, original_vector, atol=1e-6)
    
    def test_embed_alias(self):
        """Test that embed method is an alias for embed_batch"""
        texts = ["Test document"]
        
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1] * 1536)]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed(texts)
            
            assert len(result) == 1
            assert len(result[0]) == 1536
            assert result[0][0] == 0.1
    
    def test_different_models(self):
        """Test embedding service with different models"""
        models = ["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"]
        
        for model in models:
            with patch('app.services.embedding_service.openai') as mock_openai:
                service = EmbeddingService(api_key="test-key", model=model)
                
                assert service.model == model
    
    def test_embedding_dimensions(self):
        """Test that embeddings have correct dimensions for different models"""
        # Note: This test assumes the service uses text-embedding-3-small by default
        # which has 1536 dimensions
        texts = ["Test document"]
        
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1] * 1536)]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed_batch(texts)
            
            assert len(result[0]) == 1536
    
    def test_embedding_consistency(self):
        """Test that same text produces same embedding"""
        text = "Consistent test text"
        
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1] * 1536)]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result1 = service.embed_query(text)
            result2 = service.embed_query(text)
            
            # In real scenario, same text should produce same embedding
            # Here we're testing the mock behavior
            assert result1 == result2
    
    def test_embedding_with_special_characters(self):
        """Test embedding with special characters"""
        texts = [
            "Text with émojis 🚀 and unicode ñáéíóú",
            "Text with symbols: @#$%^&*()",
            "Text with numbers: 1234567890"
        ]
        
        mock_response = Mock()
        mock_response.data = [
            Mock(embedding=[0.1] * 1536),
            Mock(embedding=[0.2] * 1536),
            Mock(embedding=[0.3] * 1536)
        ]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed_batch(texts)
            
            assert len(result) == 3
            assert all(len(embedding) == 1536 for embedding in result)
    
    def test_embedding_with_very_long_text(self):
        """Test embedding with very long text"""
        long_text = "This is a very long text. " * 1000  # ~25,000 characters
        
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1] * 1536)]
        
        with patch('app.services.embedding_service.openai') as mock_openai:
            mock_openai.embeddings.create.return_value = mock_response
            service = EmbeddingService(api_key="test-key")
            
            result = service.embed_query(long_text)
            
            assert len(result) == 1536
            assert result[0] == 0.1
