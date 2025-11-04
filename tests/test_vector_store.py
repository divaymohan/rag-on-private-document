"""
Unit tests for VectorStore
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import uuid

from app.db.supabase_vector_store import VectorStore
from app.services.embedding_service import EmbeddingService
from app.db.models import Chunk


class TestVectorStore:
    """Test VectorStore functionality"""
    
    @pytest.fixture
    def mock_db_session(self):
        """Mock database session"""
        session = Mock()
        session.execute = Mock()
        session.commit = Mock()
        session.rollback = Mock()
        session.query = Mock()
        return session
    
    @pytest.fixture
    def mock_embedding_service(self):
        """Mock embedding service"""
        service = Mock(spec=EmbeddingService)
        return service
    
    @pytest.fixture
    def vector_store(self, mock_db_session, mock_embedding_service):
        """Create VectorStore instance with mocked dependencies"""
        return VectorStore(mock_db_session, mock_embedding_service)
    
    def test_vector_store_initialization(self, mock_db_session, mock_embedding_service):
        """Test VectorStore initialization"""
        store = VectorStore(mock_db_session, mock_embedding_service)
        
        assert store.db == mock_db_session
        assert store.emb == mock_embedding_service
    
    def test_upsert_success(self, vector_store, mock_db_session):
        """Test successful vector upsert"""
        # Arrange
        chunk_id = str(uuid.uuid4())
        vector = np.array([0.1, 0.2, 0.3, 0.4])
        
        mock_result = Mock()
        mock_db_session.execute.return_value = mock_result
        
        # Act
        vector_store.upsert(chunk_id, vector)
        
        # Assert
        mock_db_session.execute.assert_called_once()
        call_args = mock_db_session.execute.call_args
        
        # Check SQL query
        sql_query = call_args[0][0]
        assert "UPDATE chunks" in str(sql_query)
        assert "SET vector = CAST(:vector AS vector)" in str(sql_query)
        assert "WHERE id = :chunk_id" in str(sql_query)
        
        # Check parameters
        params = call_args[0][1]
        assert params['chunk_id'] == chunk_id
        assert params['vector'] == vector.tolist()
        
        mock_db_session.commit.assert_called_once()
    
    def test_upsert_database_error(self, vector_store, mock_db_session):
        """Test vector upsert with database error"""
        # Arrange
        chunk_id = str(uuid.uuid4())
        vector = np.array([0.1, 0.2, 0.3])
        
        mock_db_session.execute.side_effect = Exception("Database error")
        
        # Act & Assert
        with pytest.raises(Exception, match="Database error"):
            vector_store.upsert(chunk_id, vector)
        
        mock_db_session.rollback.assert_called_once()
    
    def test_upsert_large_vector(self, vector_store, mock_db_session):
        """Test vector upsert with large vector"""
        # Arrange
        chunk_id = str(uuid.uuid4())
        vector = np.random.rand(1536)  # Standard embedding size
        
        mock_result = Mock()
        mock_db_session.execute.return_value = mock_result
        
        # Act
        vector_store.upsert(chunk_id, vector)
        
        # Assert
        mock_db_session.execute.assert_called_once()
        call_args = mock_db_session.execute.call_args
        params = call_args[0][1]
        
        assert len(params['vector']) == 1536
        assert params['vector'] == vector.tolist()
    
    def test_similarity_search_success(self, vector_store, mock_db_session):
        """Test successful similarity search"""
        # Arrange
        query_vector = np.array([0.1, 0.2, 0.3, 0.4])
        top_k = 5
        
        # Mock database result
        mock_result = Mock()
        mock_result.fetchall.return_value = [
            (uuid.uuid4(), 0.95),
            (uuid.uuid4(), 0.87),
            (uuid.uuid4(), 0.82),
            (uuid.uuid4(), 0.78),
            (uuid.uuid4(), 0.75)
        ]
        mock_db_session.execute.return_value = mock_result
        
        # Act
        results = vector_store.similarity_search(query_vector, top_k)
        
        # Assert
        assert len(results) == 5
        assert all(isinstance(result[0], str) for result in results)  # chunk_id as string
        assert all(isinstance(result[1], float) for result in results)  # similarity as float
        assert results[0][1] == 0.95  # Highest similarity first
        assert results[4][1] == 0.75  # Lowest similarity last
        
        # Verify SQL query
        call_args = mock_db_session.execute.call_args
        sql_query = call_args[0][0]
        assert "SELECT id, 1 - (vector <=> CAST(:query_vector AS vector)) as similarity" in str(sql_query)
        assert "FROM chunks" in str(sql_query)
        assert "WHERE vector IS NOT NULL" in str(sql_query)
        assert "ORDER BY vector <=> CAST(:query_vector AS vector)" in str(sql_query)
        assert "LIMIT :top_k" in str(sql_query)
        
        # Verify parameters
        params = call_args[0][1]
        assert params['query_vector'] == query_vector.tolist()
        assert params['top_k'] == top_k
    
    def test_similarity_search_no_results(self, vector_store, mock_db_session):
        """Test similarity search with no results"""
        # Arrange
        query_vector = np.array([0.1, 0.2, 0.3])
        top_k = 5
        
        mock_result = Mock()
        mock_result.fetchall.return_value = []
        mock_db_session.execute.return_value = mock_result
        
        # Act
        results = vector_store.similarity_search(query_vector, top_k)
        
        # Assert
        assert results == []
    
    def test_similarity_search_database_error(self, vector_store, mock_db_session):
        """Test similarity search with database error"""
        # Arrange
        query_vector = np.array([0.1, 0.2, 0.3])
        top_k = 5
        
        mock_db_session.execute.side_effect = Exception("Database error")
        
        # Act & Assert
        with pytest.raises(Exception, match="Database error"):
            vector_store.similarity_search(query_vector, top_k)
    
    def test_similarity_search_different_top_k(self, vector_store, mock_db_session):
        """Test similarity search with different top_k values"""
        query_vector = np.array([0.1, 0.2, 0.3])
        
        # Test with top_k = 1
        mock_result = Mock()
        mock_result.fetchall.return_value = [(uuid.uuid4(), 0.95)]
        mock_db_session.execute.return_value = mock_result
        
        results = vector_store.similarity_search(query_vector, top_k=1)
        assert len(results) == 1
        
        # Test with top_k = 10
        mock_result.fetchall.return_value = [(uuid.uuid4(), 0.95) for _ in range(10)]
        results = vector_store.similarity_search(query_vector, top_k=10)
        assert len(results) == 10
    
    def test_get_chunk_by_id_success(self, vector_store, mock_db_session):
        """Test successful chunk retrieval by ID"""
        # Arrange
        chunk_id = str(uuid.uuid4())
        mock_chunk = Mock()
        mock_chunk.id = chunk_id
        mock_chunk.text = "Test chunk"
        
        mock_query = Mock()
        mock_query.filter.return_value.first.return_value = mock_chunk
        mock_db_session.query.return_value = mock_query
        
        # Act
        result = vector_store.get_chunk_by_id(chunk_id)
        
        # Assert
        assert result == mock_chunk
        mock_db_session.query.assert_called_once_with(Chunk)
        mock_query.filter.assert_called_once()
        mock_query.filter.return_value.first.assert_called_once()
    
    def test_get_chunk_by_id_not_found(self, vector_store, mock_db_session):
        """Test chunk retrieval with non-existent ID"""
        # Arrange
        chunk_id = str(uuid.uuid4())
        
        mock_query = Mock()
        mock_query.filter.return_value.first.return_value = None
        mock_db_session.query.return_value = mock_query
        
        # Act
        result = vector_store.get_chunk_by_id(chunk_id)
        
        # Assert
        assert result is None
    
    def test_get_chunk_by_id_database_error(self, vector_store, mock_db_session):
        """Test chunk retrieval with database error"""
        # Arrange
        chunk_id = str(uuid.uuid4())
        mock_db_session.query.side_effect = Exception("Database error")
        
        # Act
        result = vector_store.get_chunk_by_id(chunk_id)
        
        # Assert
        assert result is None
    
    def test_delete_vector_success(self, vector_store, mock_db_session):
        """Test successful vector deletion"""
        # Arrange
        chunk_id = str(uuid.uuid4())
        
        mock_result = Mock()
        mock_db_session.execute.return_value = mock_result
        
        # Act
        vector_store.delete_vector(chunk_id)
        
        # Assert
        mock_db_session.execute.assert_called_once()
        call_args = mock_db_session.execute.call_args
        
        # Check SQL query
        sql_query = call_args[0][0]
        assert "UPDATE chunks" in str(sql_query)
        assert "SET vector = NULL, embedding = NULL" in str(sql_query)
        assert "WHERE id = :chunk_id" in str(sql_query)
        
        # Check parameters
        params = call_args[0][1]
        assert params['chunk_id'] == chunk_id
        
        mock_db_session.commit.assert_called_once()
    
    def test_delete_vector_database_error(self, vector_store, mock_db_session):
        """Test vector deletion with database error"""
        # Arrange
        chunk_id = str(uuid.uuid4())
        mock_db_session.execute.side_effect = Exception("Database error")
        
        # Act & Assert
        with pytest.raises(Exception, match="Database error"):
            vector_store.delete_vector(chunk_id)
        
        mock_db_session.rollback.assert_called_once()
    
    def test_get_vector_count_success(self, vector_store, mock_db_session):
        """Test successful vector count retrieval"""
        # Arrange
        mock_result = Mock()
        mock_result.fetchone.return_value = (42,)  # 42 vectors
        mock_db_session.execute.return_value = mock_result
        
        # Act
        count = vector_store.get_vector_count()
        
        # Assert
        assert count == 42
        
        # Verify SQL query
        call_args = mock_db_session.execute.call_args
        sql_query = call_args[0][0]
        assert "SELECT COUNT(*)" in str(sql_query)
        assert "FROM chunks" in str(sql_query)
        assert "WHERE vector IS NOT NULL" in str(sql_query)
    
    def test_get_vector_count_zero(self, vector_store, mock_db_session):
        """Test vector count with zero vectors"""
        # Arrange
        mock_result = Mock()
        mock_result.fetchone.return_value = (0,)  # 0 vectors
        mock_db_session.execute.return_value = mock_result
        
        # Act
        count = vector_store.get_vector_count()
        
        # Assert
        assert count == 0
    
    def test_get_vector_count_database_error(self, vector_store, mock_db_session):
        """Test vector count with database error"""
        # Arrange
        mock_db_session.execute.side_effect = Exception("Database error")
        
        # Act
        count = vector_store.get_vector_count()
        
        # Assert
        assert count == 0
    
    def test_get_vector_count_no_result(self, vector_store, mock_db_session):
        """Test vector count with no result"""
        # Arrange
        mock_result = Mock()
        mock_result.fetchone.return_value = None
        mock_db_session.execute.return_value = mock_result
        
        # Act
        count = vector_store.get_vector_count()
        
        # Assert
        assert count == 0
    
    def test_vector_operations_integration(self, vector_store, mock_db_session):
        """Test integration of multiple vector operations"""
        # Arrange
        chunk_id = str(uuid.uuid4())
        vector = np.array([0.1, 0.2, 0.3, 0.4])
        query_vector = np.array([0.15, 0.25, 0.35, 0.45])
        
        # Mock upsert
        mock_result = Mock()
        mock_db_session.execute.return_value = mock_result
        
        # Act - Upsert vector
        vector_store.upsert(chunk_id, vector)
        
        # Mock similarity search
        mock_result.fetchall.return_value = [(chunk_id, 0.95)]
        
        # Act - Search for similar vectors
        results = vector_store.similarity_search(query_vector, top_k=5)
        
        # Assert
        assert len(results) == 1
        assert results[0][0] == chunk_id
        assert results[0][1] == 0.95
        
        # Mock delete
        mock_db_session.execute.return_value = mock_result
        
        # Act - Delete vector
        vector_store.delete_vector(chunk_id)
        
        # Verify all operations were called
        assert mock_db_session.execute.call_count == 3
        assert mock_db_session.commit.call_count == 2  # upsert and delete
    
    def test_vector_dimensions_consistency(self, vector_store, mock_db_session):
        """Test that vector dimensions are handled consistently"""
        # Test with different vector dimensions
        dimensions = [128, 256, 512, 1024, 1536]
        
        for dim in dimensions:
            chunk_id = str(uuid.uuid4())
            vector = np.random.rand(dim)
            
            mock_result = Mock()
            mock_db_session.execute.return_value = mock_result
            
            # Should not raise an error
            vector_store.upsert(chunk_id, vector)
            
            # Verify the vector was passed correctly
            call_args = mock_db_session.execute.call_args
            params = call_args[0][1]
            assert len(params['vector']) == dim
    
    def test_similarity_search_ordering(self, vector_store, mock_db_session):
        """Test that similarity search returns results in correct order"""
        # Arrange
        query_vector = np.array([0.1, 0.2, 0.3])
        
        # Mock results with decreasing similarity
        mock_result = Mock()
        mock_result.fetchall.return_value = [
            (uuid.uuid4(), 0.95),
            (uuid.uuid4(), 0.87),
            (uuid.uuid4(), 0.82),
            (uuid.uuid4(), 0.78),
            (uuid.uuid4(), 0.75)
        ]
        mock_db_session.execute.return_value = mock_result
        
        # Act
        results = vector_store.similarity_search(query_vector, top_k=5)
        
        # Assert - Results should be in descending order of similarity
        similarities = [result[1] for result in results]
        assert similarities == sorted(similarities, reverse=True)
    
    def test_vector_store_with_realistic_embeddings(self, vector_store, mock_db_session):
        """Test vector store with realistic embedding vectors"""
        # Create realistic embedding vectors (1536 dimensions, normalized)
        chunk_ids = [str(uuid.uuid4()) for _ in range(3)]
        vectors = []
        
        for i in range(3):
            # Create random vector and normalize it
            vector = np.random.rand(1536)
            vector = vector / np.linalg.norm(vector)
            vectors.append(vector)
        
        # Mock upsert operations
        mock_result = Mock()
        mock_db_session.execute.return_value = mock_result
        
        # Upsert all vectors
        for chunk_id, vector in zip(chunk_ids, vectors):
            vector_store.upsert(chunk_id, vector)
        
        # Mock similarity search
        query_vector = np.random.rand(1536)
        query_vector = query_vector / np.linalg.norm(query_vector)
        
        mock_result.fetchall.return_value = [
            (chunk_ids[0], 0.95),
            (chunk_ids[1], 0.87),
            (chunk_ids[2], 0.82)
        ]
        
        # Act
        results = vector_store.similarity_search(query_vector, top_k=3)
        
        # Assert
        assert len(results) == 3
        assert all(isinstance(result[0], str) for result in results)
        assert all(isinstance(result[1], float) for result in results)
        assert all(0.0 <= result[1] <= 1.0 for result in results)  # Similarity should be between 0 and 1
