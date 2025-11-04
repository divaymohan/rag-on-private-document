"""
Unit tests for RAGService
"""
import pytest
from unittest.mock import Mock, AsyncMock, patch, MagicMock
import numpy as np
import os
from openai import AsyncOpenAI

from app.services.rag_service import RAGService
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import StorageService
from app.db.supabase_vector_store import VectorStore


class TestRAGService:
    """Test RAGService functionality"""
    
    @pytest.fixture
    def mock_db_session(self):
        """Mock database session"""
        return Mock()
    
    @pytest.fixture
    def mock_embedding_service(self):
        """Mock embedding service"""
        service = Mock(spec=EmbeddingService)
        service.embed = Mock(return_value=[[0.1] * 1536])
        return service
    
    @pytest.fixture
    def mock_storage_service(self):
        """Mock storage service"""
        service = Mock(spec=StorageService)
        service.get_chunks_by_ids = Mock()
        service.get_conversation_messages = AsyncMock()
        service.create_message = AsyncMock()
        return service
    
    @pytest.fixture
    def mock_vector_store(self):
        """Mock vector store"""
        store = Mock(spec=VectorStore)
        store.similarity_search = Mock()
        return store
    
    @pytest.fixture
    def rag_service(self, mock_db_session, mock_embedding_service, mock_storage_service, mock_vector_store):
        """Create RAGService instance with mocked dependencies"""
        with patch('app.services.rag_service.VectorStore', return_value=mock_vector_store), \
             patch('app.services.rag_service.StorageService', return_value=mock_storage_service), \
             patch('app.services.rag_service.AsyncOpenAI'):
            service = RAGService(
                db_session=mock_db_session,
                emb_service=mock_embedding_service,
                api_key="test-api-key"
            )
            service.vs = mock_vector_store
            service.storage = mock_storage_service
            return service
    
    def test_rag_service_initialization(self, mock_db_session, mock_embedding_service):
        """Test RAGService initialization"""
        with patch('app.services.rag_service.VectorStore'), \
             patch('app.services.rag_service.StorageService'), \
             patch('app.services.rag_service.AsyncOpenAI'):
            service = RAGService(
                db_session=mock_db_session,
                emb_service=mock_embedding_service,
                api_key="test-api-key"
            )
            
            assert service.db == mock_db_session
            assert service.emb == mock_embedding_service
            assert service.openai_client is not None
    
    @pytest.mark.asyncio
    async def test_retrieve_success(self, rag_service, mock_embedding_service, mock_vector_store, mock_storage_service):
        """Test successful retrieval of relevant chunks"""
        # Arrange
        query = "test query"
        top_k = 5
        
        # Mock embedding
        mock_embedding = [0.1] * 1536
        mock_embedding_service.embed.return_value = [mock_embedding]
        
        # Mock vector store results
        mock_similarity_results = [
            ("chunk1", 0.9),
            ("chunk2", 0.8),
            ("chunk3", 0.7)
        ]
        mock_vector_store.similarity_search.return_value = mock_similarity_results
        
        # Mock chunks
        mock_chunk1 = Mock()
        mock_chunk1.id = "chunk1"
        mock_chunk1.text = "Test chunk 1"
        
        mock_chunk2 = Mock()
        mock_chunk2.id = "chunk2"
        mock_chunk2.text = "Test chunk 2"
        
        mock_chunk3 = Mock()
        mock_chunk3.id = "chunk3"
        mock_chunk3.text = "Test chunk 3"
        
        mock_storage_service.get_chunks_by_ids.return_value = [mock_chunk1, mock_chunk2, mock_chunk3]
        
        # Act
        chunks, similarities = await rag_service.retrieve(query, top_k)
        
        # Assert
        assert len(chunks) == 3
        assert len(similarities) == 3
        assert chunks[0].id == "chunk1"
        assert chunks[1].id == "chunk2"
        assert chunks[2].id == "chunk3"
        
        mock_embedding_service.embed.assert_called_once_with([query])
        mock_vector_store.similarity_search.assert_called_once()
        mock_storage_service.get_chunks_by_ids.assert_called_once_with(["chunk1", "chunk2", "chunk3"])
    
    @pytest.mark.asyncio
    async def test_retrieve_no_results(self, rag_service, mock_embedding_service, mock_vector_store, mock_storage_service):
        """Test retrieval with no results"""
        # Arrange
        query = "nonexistent query"
        top_k = 5
        
        mock_embedding = [0.1] * 1536
        mock_embedding_service.embed.return_value = [mock_embedding]
        mock_vector_store.similarity_search.return_value = []
        mock_storage_service.get_chunks_by_ids.return_value = []
        
        # Act
        chunks, similarities = await rag_service.retrieve(query, top_k)
        
        # Assert
        assert len(chunks) == 0
        assert len(similarities) == 0
    
    @pytest.mark.asyncio
    async def test_retrieve_embedding_error(self, rag_service, mock_embedding_service):
        """Test retrieval with embedding service error"""
        # Arrange
        query = "test query"
        mock_embedding_service.embed.side_effect = Exception("Embedding error")
        
        # Act & Assert
        with pytest.raises(Exception, match="Embedding error"):
            await rag_service.retrieve(query)
    
    @pytest.mark.asyncio
    async def test_generate_answer_with_openai(self, rag_service):
        """Test answer generation with OpenAI API"""
        # Arrange
        query = "What is the main topic?"
        context_chunks = [
            Mock(id="chunk1", document_id="doc1", text="This is about machine learning"),
            Mock(id="chunk2", document_id="doc1", text="Machine learning is a subset of AI")
        ]
        conversation_messages = [
            Mock(role="user", text="Previous question"),
            Mock(role="assistant", text="Previous answer")
        ]
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Based on the documents, the main topic is machine learning."
        mock_response.usage = Mock()
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_response.usage.total_tokens = 150
        
        rag_service.openai_client.chat.completions.create = AsyncMock(return_value=mock_response)
        
        # Act
        answer, response = await rag_service.generate_answer(
            query, context_chunks, conversation_messages, temperature=0.7
        )
        
        # Assert
        assert "machine learning" in answer
        assert response == mock_response
        rag_service.openai_client.chat.completions.create.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_generate_answer_without_openai_key(self, rag_service):
        """Test answer generation without OpenAI API key"""
        # Arrange
        query = "What is the main topic?"
        context_chunks = [
            Mock(id="chunk1", document_id="doc1", text="This is about machine learning")
        ]
        
        # Mock no API key
        with patch('app.services.rag_service.openai.api_key', None), \
             patch.dict(os.environ, {}, clear=True):
            # Act
            answer, response = await rag_service.generate_answer(query, context_chunks)
        
        # Assert
        assert "Based on the retrieved documents" in answer
        assert "OPENAI_API_KEY" in answer
        assert hasattr(response, 'choices')
    
    @pytest.mark.asyncio
    async def test_generate_answer_openai_error(self, rag_service):
        """Test answer generation with OpenAI API error"""
        # Arrange
        query = "What is the main topic?"
        context_chunks = [
            Mock(id="chunk1", document_id="doc1", text="This is about machine learning")
        ]
        
        # Mock OpenAI error
        rag_service.openai_client.chat.completions.create = AsyncMock(
            side_effect=Exception("OpenAI API error")
        )
        
        # Act & Assert
        with pytest.raises(Exception, match="OpenAI API error"):
            await rag_service.generate_answer(query, context_chunks)
    
    @pytest.mark.asyncio
    async def test_ask_success(self, rag_service, mock_storage_service, mock_vector_store, mock_embedding_service):
        """Test complete ask workflow"""
        # Arrange
        conversation_id = "conv1"
        query = "What is machine learning?"
        
        # Mock conversation messages
        mock_messages = [
            Mock(role="user", text="Previous question"),
            Mock(role="assistant", text="Previous answer")
        ]
        mock_storage_service.get_conversation_messages.return_value = mock_messages
        
        # Mock retrieval
        mock_chunk = Mock()
        mock_chunk.id = "chunk1"
        mock_chunk.text = "Machine learning is a subset of AI"
        mock_chunk.document_id = "doc1"
        
        mock_embedding = [0.1] * 1536
        mock_embedding_service.embed.return_value = [mock_embedding]
        mock_vector_store.similarity_search.return_value = [("chunk1", 0.9)]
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
        
        # Act
        answer, similarities, response = await rag_service.ask(conversation_id, query, top_k=5)
        
        # Assert
        assert "Machine learning" in answer
        assert len(similarities) == 1
        assert similarities[0][0] == "chunk1"
        assert similarities[0][1] == 0.9
        
        # Verify storage calls
        mock_storage_service.get_conversation_messages.assert_called_once_with(conversation_id, 20)
        mock_storage_service.create_message.assert_any_call(conversation_id, "user", query, [])
        mock_storage_service.create_message.assert_any_call(conversation_id, "assistant", answer, ["chunk1"])
    
    @pytest.mark.asyncio
    async def test_ask_retrieval_error(self, rag_service, mock_storage_service):
        """Test ask with retrieval error"""
        # Arrange
        conversation_id = "conv1"
        query = "What is machine learning?"
        
        mock_storage_service.get_conversation_messages.return_value = []
        
        # Mock retrieval error
        with patch.object(rag_service, 'retrieve', side_effect=Exception("Retrieval error")):
            # Act & Assert
            with pytest.raises(Exception, match="Retrieval error"):
                await rag_service.ask(conversation_id, query)
    
    @pytest.mark.asyncio
    async def test_ask_generation_error(self, rag_service, mock_storage_service, mock_vector_store, mock_embedding_service):
        """Test ask with answer generation error"""
        # Arrange
        conversation_id = "conv1"
        query = "What is machine learning?"
        
        mock_storage_service.get_conversation_messages.return_value = []
        
        # Mock successful retrieval
        mock_chunk = Mock()
        mock_chunk.id = "chunk1"
        mock_chunk.text = "Machine learning is a subset of AI"
        mock_chunk.document_id = "doc1"
        
        mock_embedding = [0.1] * 1536
        mock_embedding_service.embed.return_value = [mock_embedding]
        mock_vector_store.similarity_search.return_value = [("chunk1", 0.9)]
        mock_storage_service.get_chunks_by_ids.return_value = [mock_chunk]
        
        # Mock generation error
        with patch.object(rag_service, 'generate_answer', side_effect=Exception("Generation error")):
            # Act & Assert
            with pytest.raises(Exception, match="Generation error"):
                await rag_service.ask(conversation_id, query)
    
    def test_context_building(self, rag_service):
        """Test context building from chunks"""
        # Arrange
        query = "What is the main topic?"
        context_chunks = [
            Mock(id="chunk1", document_id="doc1", text="This is about machine learning"),
            Mock(id="chunk2", document_id="doc1", text="Machine learning is a subset of AI")
        ]
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test answer"
        mock_response.usage = Mock()
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_response.usage.total_tokens = 150
        
        rag_service.openai_client.chat.completions.create = AsyncMock(return_value=mock_response)
        
        # Act
        import asyncio
        answer, response = asyncio.run(rag_service.generate_answer(query, context_chunks))
        
        # Assert
        call_args = rag_service.openai_client.chat.completions.create.call_args
        messages = call_args[1]['messages']
        
        # Check system prompt
        assert messages[0]['role'] == 'system'
        assert 'assistant' in messages[0]['content']
        
        # Check user prompt contains context
        user_prompt = messages[-1]['content']
        assert 'doc:doc1#chunk:chunk1' in user_prompt
        assert 'doc:doc1#chunk:chunk2' in user_prompt
        assert 'machine learning' in user_prompt
        assert query in user_prompt
    
    def test_conversation_history_integration(self, rag_service):
        """Test integration of conversation history in answer generation"""
        # Arrange
        query = "What is the main topic?"
        context_chunks = [
            Mock(id="chunk1", document_id="doc1", text="This is about machine learning")
        ]
        conversation_messages = [
            Mock(role="user", text="What is AI?"),
            Mock(role="assistant", text="AI is artificial intelligence"),
            Mock(role="user", text="What is machine learning?")
        ]
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test answer"
        mock_response.usage = Mock()
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_response.usage.total_tokens = 150
        
        rag_service.openai_client.chat.completions.create = AsyncMock(return_value=mock_response)
        
        # Act
        import asyncio
        answer, response = asyncio.run(rag_service.generate_answer(
            query, context_chunks, conversation_messages
        ))
        
        # Assert
        call_args = rag_service.openai_client.chat.completions.create.call_args
        messages = call_args[1]['messages']
        
        # Should have system + conversation history + current query
        assert len(messages) >= 4  # system + 3 conversation messages + current query
        assert messages[1]['role'] == 'user'
        assert messages[1]['content'] == 'What is AI?'
        assert messages[2]['role'] == 'assistant'
        assert messages[2]['content'] == 'AI is artificial intelligence'
