"""
Unit tests for Pydantic models
"""
import pytest
from datetime import datetime
from pydantic import ValidationError

from app.api.models import (
    ChatMessage, ChatRequest, ChatResponse,
    DocumentChunk, SearchRequest, SearchResponse
)


class TestChatMessage:
    """Test ChatMessage model"""
    
    def test_chat_message_valid_roles(self):
        """Test ChatMessage with valid roles"""
        # Test user role
        user_msg = ChatMessage(role="user", content="Hello")
        assert user_msg.role == "user"
        assert user_msg.content == "Hello"
        
        # Test assistant role
        assistant_msg = ChatMessage(role="assistant", content="Hi there!")
        assert assistant_msg.role == "assistant"
        assert assistant_msg.content == "Hi there!"
        
        # Test system role
        system_msg = ChatMessage(role="system", content="You are a helpful assistant")
        assert system_msg.role == "system"
        assert system_msg.content == "You are a helpful assistant"
    
    def test_chat_message_invalid_role(self):
        """Test ChatMessage with invalid role"""
        with pytest.raises(ValidationError) as exc_info:
            ChatMessage(role="invalid", content="Hello")
        
        assert "Role must be 'user', 'assistant', or 'system'" in str(exc_info.value)
    
    def test_chat_message_empty_content(self):
        """Test ChatMessage with empty content"""
        msg = ChatMessage(role="user", content="")
        assert msg.content == ""
    
    def test_chat_message_long_content(self):
        """Test ChatMessage with long content"""
        long_content = "This is a very long message. " * 1000
        msg = ChatMessage(role="user", content=long_content)
        assert msg.content == long_content
    
    def test_chat_message_special_characters(self):
        """Test ChatMessage with special characters"""
        content = "Hello! This has émojis 🚀 and unicode ñáéíóú"
        msg = ChatMessage(role="user", content=content)
        assert msg.content == content
    
    def test_chat_message_missing_fields(self):
        """Test ChatMessage with missing required fields"""
        with pytest.raises(ValidationError):
            ChatMessage(role="user")  # Missing content
        
        with pytest.raises(ValidationError):
            ChatMessage(content="Hello")  # Missing role


class TestChatRequest:
    """Test ChatRequest model"""
    
    def test_chat_request_minimal(self):
        """Test ChatRequest with minimal required fields"""
        messages = [ChatMessage(role="user", content="Hello")]
        request = ChatRequest(messages=messages)
        
        assert len(request.messages) == 1
        assert request.messages[0].role == "user"
        assert request.messages[0].content == "Hello"
        assert request.conversation_id is None
        assert request.knowledge_base_id is None
        assert request.use_knowledge_base is True
        assert request.stream is False
        assert request.max_tokens is None
        assert request.temperature == 0.7
    
    def test_chat_request_full(self):
        """Test ChatRequest with all fields"""
        messages = [
            ChatMessage(role="user", content="Hello"),
            ChatMessage(role="assistant", content="Hi there!")
        ]
        request = ChatRequest(
            messages=messages,
            conversation_id="conv123",
            knowledge_base_id="kb456",
            use_knowledge_base=False,
            stream=True,
            max_tokens=1000,
            temperature=0.5
        )
        
        assert len(request.messages) == 2
        assert request.conversation_id == "conv123"
        assert request.knowledge_base_id == "kb456"
        assert request.use_knowledge_base is False
        assert request.stream is True
        assert request.max_tokens == 1000
        assert request.temperature == 0.5
    
    def test_chat_request_empty_messages(self):
        """Test ChatRequest with empty messages list"""
        with pytest.raises(ValidationError):
            ChatRequest(messages=[])
    
    def test_chat_request_temperature_validation(self):
        """Test ChatRequest temperature validation"""
        messages = [ChatMessage(role="user", content="Hello")]
        
        # Valid temperature values
        request1 = ChatRequest(messages=messages, temperature=0.0)
        assert request1.temperature == 0.0
        
        request2 = ChatRequest(messages=messages, temperature=2.0)
        assert request2.temperature == 2.0
        
        # Invalid temperature values
        with pytest.raises(ValidationError):
            ChatRequest(messages=messages, temperature=-0.1)
        
        with pytest.raises(ValidationError):
            ChatRequest(messages=messages, temperature=2.1)
    
    def test_chat_request_max_tokens_validation(self):
        """Test ChatRequest max_tokens validation"""
        messages = [ChatMessage(role="user", content="Hello")]
        
        # Valid max_tokens values
        request1 = ChatRequest(messages=messages, max_tokens=1)
        assert request1.max_tokens == 1
        
        request2 = ChatRequest(messages=messages, max_tokens=10000)
        assert request2.max_tokens == 10000
        
        # Invalid max_tokens values
        with pytest.raises(ValidationError):
            ChatRequest(messages=messages, max_tokens=0)
        
        with pytest.raises(ValidationError):
            ChatRequest(messages=messages, max_tokens=-1)


class TestChatResponse:
    """Test ChatResponse model"""
    
    def test_chat_response_minimal(self):
        """Test ChatResponse with minimal required fields"""
        message = ChatMessage(role="assistant", content="Hello!")
        response = ChatResponse(
            message=message,
            conversation_id="conv123"
        )
        
        assert response.message == message
        assert response.conversation_id == "conv123"
        assert response.sources is None
        assert response.usage is None
        assert isinstance(response.created_at, datetime)
    
    def test_chat_response_full(self):
        """Test ChatResponse with all fields"""
        message = ChatMessage(role="assistant", content="Hello!")
        sources = [
            {"chunk_id": "chunk1", "score": 0.9},
            {"chunk_id": "chunk2", "score": 0.8}
        ]
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150
        }
        
        response = ChatResponse(
            message=message,
            conversation_id="conv123",
            sources=sources,
            usage=usage
        )
        
        assert response.message == message
        assert response.conversation_id == "conv123"
        assert response.sources == sources
        assert response.usage == usage
        assert isinstance(response.created_at, datetime)
    
    def test_chat_response_created_at_auto_generated(self):
        """Test that created_at is auto-generated"""
        message = ChatMessage(role="assistant", content="Hello!")
        
        before = datetime.now()
        response = ChatResponse(
            message=message,
            conversation_id="conv123"
        )
        after = datetime.now()
        
        assert before <= response.created_at <= after


class TestDocumentChunk:
    """Test DocumentChunk model"""
    
    def test_document_chunk_minimal(self):
        """Test DocumentChunk with minimal required fields"""
        chunk = DocumentChunk(
            chunk_id="chunk123",
            text="This is a test chunk."
        )
        
        assert chunk.chunk_id == "chunk123"
        assert chunk.text == "This is a test chunk."
        assert chunk.metadata is None
        assert chunk.similarity_score is None
    
    def test_document_chunk_full(self):
        """Test DocumentChunk with all fields"""
        metadata = {
            "document_id": "doc123",
            "start_pos": 0,
            "end_pos": 100,
            "token_count": 20
        }
        
        chunk = DocumentChunk(
            chunk_id="chunk123",
            text="This is a test chunk with metadata.",
            metadata=metadata,
            similarity_score=0.95
        )
        
        assert chunk.chunk_id == "chunk123"
        assert chunk.text == "This is a test chunk with metadata."
        assert chunk.metadata == metadata
        assert chunk.similarity_score == 0.95
    
    def test_document_chunk_empty_text(self):
        """Test DocumentChunk with empty text"""
        chunk = DocumentChunk(
            chunk_id="chunk123",
            text=""
        )
        
        assert chunk.text == ""
    
    def test_document_chunk_long_text(self):
        """Test DocumentChunk with long text"""
        long_text = "This is a very long chunk. " * 1000
        chunk = DocumentChunk(
            chunk_id="chunk123",
            text=long_text
        )
        
        assert chunk.text == long_text
    
    def test_document_chunk_complex_metadata(self):
        """Test DocumentChunk with complex metadata"""
        metadata = {
            "document_id": "doc123",
            "start_pos": 0,
            "end_pos": 100,
            "token_count": 20,
            "nested": {
                "key": "value",
                "list": [1, 2, 3]
            }
        }
        
        chunk = DocumentChunk(
            chunk_id="chunk123",
            text="Test chunk",
            metadata=metadata
        )
        
        assert chunk.metadata == metadata
        assert chunk.metadata["nested"]["key"] == "value"
        assert chunk.metadata["nested"]["list"] == [1, 2, 3]
    
    def test_document_chunk_similarity_score_validation(self):
        """Test DocumentChunk similarity score validation"""
        # Valid similarity scores
        chunk1 = DocumentChunk(
            chunk_id="chunk1",
            text="Test",
            similarity_score=0.0
        )
        assert chunk1.similarity_score == 0.0
        
        chunk2 = DocumentChunk(
            chunk_id="chunk2",
            text="Test",
            similarity_score=1.0
        )
        assert chunk2.similarity_score == 1.0
        
        chunk3 = DocumentChunk(
            chunk_id="chunk3",
            text="Test",
            similarity_score=0.5
        )
        assert chunk3.similarity_score == 0.5


class TestSearchRequest:
    """Test SearchRequest model"""
    
    def test_search_request_minimal(self):
        """Test SearchRequest with minimal required fields"""
        request = SearchRequest(query="test query")
        
        assert request.query == "test query"
        assert request.limit == 5
        assert request.filters is None
        assert request.min_score == 0.0
    
    def test_search_request_full(self):
        """Test SearchRequest with all fields"""
        filters = {
            "document_id": "doc123",
            "category": "legal"
        }
        
        request = SearchRequest(
            query="test query",
            limit=10,
            filters=filters,
            min_score=0.5
        )
        
        assert request.query == "test query"
        assert request.limit == 10
        assert request.filters == filters
        assert request.min_score == 0.5
    
    def test_search_request_empty_query(self):
        """Test SearchRequest with empty query"""
        request = SearchRequest(query="")
        assert request.query == ""
    
    def test_search_request_limit_validation(self):
        """Test SearchRequest limit validation"""
        # Valid limits
        request1 = SearchRequest(query="test", limit=1)
        assert request1.limit == 1
        
        request2 = SearchRequest(query="test", limit=100)
        assert request2.limit == 100
        
        # Invalid limits
        with pytest.raises(ValidationError):
            SearchRequest(query="test", limit=0)
        
        with pytest.raises(ValidationError):
            SearchRequest(query="test", limit=-1)
    
    def test_search_request_min_score_validation(self):
        """Test SearchRequest min_score validation"""
        # Valid min_score values
        request1 = SearchRequest(query="test", min_score=0.0)
        assert request1.min_score == 0.0
        
        request2 = SearchRequest(query="test", min_score=1.0)
        assert request2.min_score == 1.0
        
        request3 = SearchRequest(query="test", min_score=0.5)
        assert request3.min_score == 0.5
        
        # Invalid min_score values
        with pytest.raises(ValidationError):
            SearchRequest(query="test", min_score=-0.1)
        
        with pytest.raises(ValidationError):
            SearchRequest(query="test", min_score=1.1)
    
    def test_search_request_complex_filters(self):
        """Test SearchRequest with complex filters"""
        filters = {
            "document_id": "doc123",
            "category": "legal",
            "date_range": {
                "start": "2023-01-01",
                "end": "2023-12-31"
            },
            "tags": ["contract", "agreement"]
        }
        
        request = SearchRequest(
            query="test query",
            filters=filters
        )
        
        assert request.filters == filters
        assert request.filters["tags"] == ["contract", "agreement"]


class TestSearchResponse:
    """Test SearchResponse model"""
    
    def test_search_response_minimal(self):
        """Test SearchResponse with minimal required fields"""
        results = [
            DocumentChunk(
                chunk_id="chunk1",
                text="Test chunk 1"
            )
        ]
        
        response = SearchResponse(
            query="test query",
            results=results,
            total_found=1
        )
        
        assert response.query == "test query"
        assert len(response.results) == 1
        assert response.results[0].chunk_id == "chunk1"
        assert response.total_found == 1
    
    def test_search_response_empty_results(self):
        """Test SearchResponse with empty results"""
        response = SearchResponse(
            query="test query",
            results=[],
            total_found=0
        )
        
        assert response.query == "test query"
        assert len(response.results) == 0
        assert response.total_found == 0
    
    def test_search_response_multiple_results(self):
        """Test SearchResponse with multiple results"""
        results = [
            DocumentChunk(
                chunk_id="chunk1",
                text="Test chunk 1",
                similarity_score=0.9
            ),
            DocumentChunk(
                chunk_id="chunk2",
                text="Test chunk 2",
                similarity_score=0.8
            ),
            DocumentChunk(
                chunk_id="chunk3",
                text="Test chunk 3",
                similarity_score=0.7
            )
        ]
        
        response = SearchResponse(
            query="test query",
            results=results,
            total_found=3
        )
        
        assert response.query == "test query"
        assert len(response.results) == 3
        assert response.total_found == 3
        assert response.results[0].similarity_score == 0.9
        assert response.results[1].similarity_score == 0.8
        assert response.results[2].similarity_score == 0.7
    
    def test_search_response_total_found_mismatch(self):
        """Test SearchResponse where total_found doesn't match results length"""
        results = [
            DocumentChunk(chunk_id="chunk1", text="Test chunk 1"),
            DocumentChunk(chunk_id="chunk2", text="Test chunk 2")
        ]
        
        # This should still work - total_found might represent total available
        # while results represents the returned subset
        response = SearchResponse(
            query="test query",
            results=results,
            total_found=10
        )
        
        assert len(response.results) == 2
        assert response.total_found == 10


class TestModelSerialization:
    """Test model serialization and deserialization"""
    
    def test_chat_message_serialization(self):
        """Test ChatMessage serialization"""
        msg = ChatMessage(role="user", content="Hello")
        data = msg.dict()
        
        assert data["role"] == "user"
        assert data["content"] == "Hello"
        
        # Test deserialization
        msg2 = ChatMessage(**data)
        assert msg2.role == "user"
        assert msg2.content == "Hello"
    
    def test_chat_request_serialization(self):
        """Test ChatRequest serialization"""
        messages = [ChatMessage(role="user", content="Hello")]
        request = ChatRequest(
            messages=messages,
            conversation_id="conv123",
            temperature=0.5
        )
        
        data = request.dict()
        assert data["conversation_id"] == "conv123"
        assert data["temperature"] == 0.5
        assert len(data["messages"]) == 1
        
        # Test deserialization
        request2 = ChatRequest(**data)
        assert request2.conversation_id == "conv123"
        assert request2.temperature == 0.5
    
    def test_document_chunk_serialization(self):
        """Test DocumentChunk serialization"""
        metadata = {"doc_id": "doc123", "page": 1}
        chunk = DocumentChunk(
            chunk_id="chunk123",
            text="Test chunk",
            metadata=metadata,
            similarity_score=0.9
        )
        
        data = chunk.dict()
        assert data["chunk_id"] == "chunk123"
        assert data["text"] == "Test chunk"
        assert data["metadata"] == metadata
        assert data["similarity_score"] == 0.9
        
        # Test deserialization
        chunk2 = DocumentChunk(**data)
        assert chunk2.chunk_id == "chunk123"
        assert chunk2.metadata == metadata
        assert chunk2.similarity_score == 0.9
    
    def test_search_request_serialization(self):
        """Test SearchRequest serialization"""
        filters = {"category": "legal"}
        request = SearchRequest(
            query="test query",
            limit=10,
            filters=filters,
            min_score=0.5
        )
        
        data = request.dict()
        assert data["query"] == "test query"
        assert data["limit"] == 10
        assert data["filters"] == filters
        assert data["min_score"] == 0.5
        
        # Test deserialization
        request2 = SearchRequest(**data)
        assert request2.query == "test query"
        assert request2.filters == filters
