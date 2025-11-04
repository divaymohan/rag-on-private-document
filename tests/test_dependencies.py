"""
Unit tests for dependency injection
"""
import pytest
from unittest.mock import Mock, patch
from fastapi import Depends
from sqlalchemy.orm import Session

from app.deps.dependencies import (
    get_storage_service,
    get_embedding_service,
    get_rag_service,
    get_ingestion_service
)
from app.services.storage_service import StorageService
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RAGService
from app.services.ingestion_service import IngestionService


class TestDependencies:
    """Test dependency injection functions"""
    
    def test_get_storage_service(self):
        """Test get_storage_service dependency"""
        # Arrange
        mock_db_session = Mock(spec=Session)
        
        # Act
        with patch('app.deps.dependencies.StorageService') as mock_storage_service_class:
            mock_storage_service = Mock(spec=StorageService)
            mock_storage_service_class.return_value = mock_storage_service
            
            result = get_storage_service(mock_db_session)
        
        # Assert
        assert result == mock_storage_service
        mock_storage_service_class.assert_called_once_with(db_session=mock_db_session)
    
    def test_get_embedding_service(self):
        """Test get_embedding_service dependency"""
        # Act
        with patch('app.deps.dependencies.EmbeddingService') as mock_embedding_service_class:
            mock_embedding_service = Mock(spec=EmbeddingService)
            mock_embedding_service_class.return_value = mock_embedding_service
            
            result = get_embedding_service()
        
        # Assert
        assert result == mock_embedding_service
        mock_embedding_service_class.assert_called_once_with()
    
    def test_get_rag_service(self):
        """Test get_rag_service dependency"""
        # Arrange
        mock_db_session = Mock(spec=Session)
        mock_embedding_service = Mock(spec=EmbeddingService)
        
        # Act
        with patch('app.deps.dependencies.RAGService') as mock_rag_service_class:
            mock_rag_service = Mock(spec=RAGService)
            mock_rag_service_class.return_value = mock_rag_service
            
            result = get_rag_service(mock_db_session, mock_embedding_service)
        
        # Assert
        assert result == mock_rag_service
        mock_rag_service_class.assert_called_once_with(
            db_session=mock_db_session,
            emb_service=mock_embedding_service
        )
    
    def test_get_ingestion_service(self):
        """Test get_ingestion_service dependency"""
        # Arrange
        mock_db_session = Mock(spec=Session)
        mock_storage_service = Mock(spec=StorageService)
        
        # Act
        with patch('app.deps.dependencies.IngestionService') as mock_ingestion_service_class:
            mock_ingestion_service = Mock(spec=IngestionService)
            mock_ingestion_service_class.return_value = mock_ingestion_service
            
            result = get_ingestion_service(mock_db_session, mock_storage_service)
        
        # Assert
        assert result == mock_ingestion_service
        mock_ingestion_service_class.assert_called_once_with(
            db_session=mock_db_session,
            storage_service=mock_storage_service
        )
    
    def test_dependency_chain_storage_service(self):
        """Test that storage service dependency works in chain"""
        # Arrange
        mock_db_session = Mock(spec=Session)
        
        # Act
        with patch('app.deps.dependencies.StorageService') as mock_storage_service_class:
            mock_storage_service = Mock(spec=StorageService)
            mock_storage_service_class.return_value = mock_storage_service
            
            # Test that the dependency can be called multiple times
            result1 = get_storage_service(mock_db_session)
            result2 = get_storage_service(mock_db_session)
        
        # Assert
        assert result1 == mock_storage_service
        assert result2 == mock_storage_service
        assert mock_storage_service_class.call_count == 2
    
    def test_dependency_chain_embedding_service(self):
        """Test that embedding service dependency works in chain"""
        # Act
        with patch('app.deps.dependencies.EmbeddingService') as mock_embedding_service_class:
            mock_embedding_service = Mock(spec=EmbeddingService)
            mock_embedding_service_class.return_value = mock_embedding_service
            
            # Test that the dependency can be called multiple times
            result1 = get_embedding_service()
            result2 = get_embedding_service()
        
        # Assert
        assert result1 == mock_embedding_service
        assert result2 == mock_embedding_service
        assert mock_embedding_service_class.call_count == 2
    
    def test_dependency_chain_rag_service(self):
        """Test that RAG service dependency works with its dependencies"""
        # Arrange
        mock_db_session = Mock(spec=Session)
        mock_embedding_service = Mock(spec=EmbeddingService)
        
        # Act
        with patch('app.deps.dependencies.RAGService') as mock_rag_service_class:
            mock_rag_service = Mock(spec=RAGService)
            mock_rag_service_class.return_value = mock_rag_service
            
            result = get_rag_service(mock_db_session, mock_embedding_service)
        
        # Assert
        assert result == mock_rag_service
        mock_rag_service_class.assert_called_once_with(
            db_session=mock_db_session,
            emb_service=mock_embedding_service
        )
    
    def test_dependency_chain_ingestion_service(self):
        """Test that ingestion service dependency works with its dependencies"""
        # Arrange
        mock_db_session = Mock(spec=Session)
        mock_storage_service = Mock(spec=StorageService)
        
        # Act
        with patch('app.deps.dependencies.IngestionService') as mock_ingestion_service_class:
            mock_ingestion_service = Mock(spec=IngestionService)
            mock_ingestion_service_class.return_value = mock_ingestion_service
            
            result = get_ingestion_service(mock_db_session, mock_storage_service)
        
        # Assert
        assert result == mock_ingestion_service
        mock_ingestion_service_class.assert_called_once_with(
            db_session=mock_db_session,
            storage_service=mock_storage_service
        )
    
    def test_dependency_with_fastapi_depends(self):
        """Test that dependencies work with FastAPI's Depends"""
        # This test verifies that the dependency functions are compatible with FastAPI's Depends
        from fastapi import FastAPI
        
        app = FastAPI()
        
        # Test that we can use the dependencies in FastAPI
        @app.get("/test")
        def test_endpoint(
            storage_service: StorageService = Depends(get_storage_service),
            embedding_service: EmbeddingService = Depends(get_embedding_service),
            rag_service: RAGService = Depends(get_rag_service),
            ingestion_service: IngestionService = Depends(get_ingestion_service)
        ):
            return {
                "storage_service": type(storage_service).__name__,
                "embedding_service": type(embedding_service).__name__,
                "rag_service": type(rag_service).__name__,
                "ingestion_service": type(ingestion_service).__name__
            }
        
        # The test passes if the function can be defined without errors
        assert test_endpoint is not None
    
    def test_dependency_error_handling(self):
        """Test dependency error handling"""
        # Arrange
        mock_db_session = Mock(spec=Session)
        
        # Test storage service dependency with error
        with patch('app.deps.dependencies.StorageService', side_effect=Exception("Service error")):
            with pytest.raises(Exception, match="Service error"):
                get_storage_service(mock_db_session)
        
        # Test embedding service dependency with error
        with patch('app.deps.dependencies.EmbeddingService', side_effect=Exception("Service error")):
            with pytest.raises(Exception, match="Service error"):
                get_embedding_service()
        
        # Test RAG service dependency with error
        mock_embedding_service = Mock(spec=EmbeddingService)
        with patch('app.deps.dependencies.RAGService', side_effect=Exception("Service error")):
            with pytest.raises(Exception, match="Service error"):
                get_rag_service(mock_db_session, mock_embedding_service)
        
        # Test ingestion service dependency with error
        mock_storage_service = Mock(spec=StorageService)
        with patch('app.deps.dependencies.IngestionService', side_effect=Exception("Service error")):
            with pytest.raises(Exception, match="Service error"):
                get_ingestion_service(mock_db_session, mock_storage_service)
    
    def test_dependency_with_none_values(self):
        """Test dependency functions with None values"""
        # Test storage service with None db_session
        with patch('app.deps.dependencies.StorageService') as mock_storage_service_class:
            mock_storage_service = Mock(spec=StorageService)
            mock_storage_service_class.return_value = mock_storage_service
            
            result = get_storage_service(None)
        
        assert result == mock_storage_service
        mock_storage_service_class.assert_called_once_with(db_session=None)
    
    def test_dependency_service_initialization(self):
        """Test that services are properly initialized through dependencies"""
        # Arrange
        mock_db_session = Mock(spec=Session)
        
        # Test storage service initialization
        with patch('app.deps.dependencies.StorageService') as mock_storage_service_class:
            mock_storage_service = Mock(spec=StorageService)
            mock_storage_service_class.return_value = mock_storage_service
            
            storage_service = get_storage_service(mock_db_session)
        
        # Test embedding service initialization
        with patch('app.deps.dependencies.EmbeddingService') as mock_embedding_service_class:
            mock_embedding_service = Mock(spec=EmbeddingService)
            mock_embedding_service_class.return_value = mock_embedding_service
            
            embedding_service = get_embedding_service()
        
        # Test RAG service initialization
        with patch('app.deps.dependencies.RAGService') as mock_rag_service_class:
            mock_rag_service = Mock(spec=RAGService)
            mock_rag_service_class.return_value = mock_rag_service
            
            rag_service = get_rag_service(mock_db_session, embedding_service)
        
        # Test ingestion service initialization
        with patch('app.deps.dependencies.IngestionService') as mock_ingestion_service_class:
            mock_ingestion_service = Mock(spec=IngestionService)
            mock_ingestion_service_class.return_value = mock_ingestion_service
            
            ingestion_service = get_ingestion_service(mock_db_session, storage_service)
        
        # Assert all services were initialized
        assert storage_service is not None
        assert embedding_service is not None
        assert rag_service is not None
        assert ingestion_service is not None
    
    def test_dependency_caching_behavior(self):
        """Test dependency caching behavior (if implemented)"""
        # Note: This test assumes no caching is implemented
        # If caching is added, this test should be updated accordingly
        
        mock_db_session = Mock(spec=Session)
        
        with patch('app.deps.dependencies.StorageService') as mock_storage_service_class:
            mock_storage_service = Mock(spec=StorageService)
            mock_storage_service_class.return_value = mock_storage_service
            
            # Call dependency multiple times
            result1 = get_storage_service(mock_db_session)
            result2 = get_storage_service(mock_db_session)
        
        # Without caching, each call should create a new instance
        assert result1 == mock_storage_service
        assert result2 == mock_storage_service
        assert mock_storage_service_class.call_count == 2
    
    def test_dependency_with_different_parameters(self):
        """Test dependencies with different parameter combinations"""
        # Test storage service with different db sessions
        mock_db1 = Mock(spec=Session)
        mock_db2 = Mock(spec=Session)
        
        with patch('app.deps.dependencies.StorageService') as mock_storage_service_class:
            mock_storage_service = Mock(spec=StorageService)
            mock_storage_service_class.return_value = mock_storage_service
            
            result1 = get_storage_service(mock_db1)
            result2 = get_storage_service(mock_db2)
        
        assert result1 == mock_storage_service
        assert result2 == mock_storage_service
        assert mock_storage_service_class.call_count == 2
        
        # Verify different db sessions were passed
        calls = mock_storage_service_class.call_args_list
        assert calls[0][1]['db_session'] == mock_db1
        assert calls[1][1]['db_session'] == mock_db2
